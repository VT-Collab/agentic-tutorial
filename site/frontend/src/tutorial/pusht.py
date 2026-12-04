"""Push-T for the browser: gym-pusht's PushTEnv (Apache-2.0, huggingface/gym-pusht 0.1.8) without
gymnasium, pygame or OpenCV. Same pymunk physics, start poses and coverage; render() returns the
pose for the page to draw instead of an image. PushTEnv(shape="A") swaps the T for an A, for the
tutorial's last section.
"""

import json
import sys

import numpy as np
import pymunk
import shapely.geometry as sg
from shapely.ops import unary_union
from pymunk.vec2d import Vec2d

import js

_segment_query = pymunk.Shape.segment_query


def _segment_query_v6(self, start, end, radius=0):
    """On a miss pymunk 6 (Colab) returns alpha 1.0 at the end point; pymunk 7 returns None. Keep 6's answer."""
    hit = _segment_query(self, start, end, radius)
    return hit if hit is not None else pymunk.SegmentQueryInfo(None, Vec2d(*end), Vec2d(0, 0), 1.0)


pymunk.Shape.segment_query = _segment_query_v6


def pymunk_to_shapely(body, shapes):
    # one merged shape: the A's pieces overlap, which an invalid MultiPolygon can't intersect (same area for the T)
    return unary_union([sg.Polygon([body.local_to_world(v) for v in s.get_vertices()]) for s in shapes])


# The A, in the block's frame like gym-pusht's T (px, y down): two slanted legs and a crossbar
A_SHAPES = [
    [(-60, 120), (-36, 120), (12, 0), (-12, 0)],
    [(36, 120), (60, 120), (12, 0), (-12, 0)],
    [(-22, 55), (22, 55), (22, 75), (-22, 75)],
]


class PushTEnv:
    def __init__(self, damping=None, shape="T"):
        self.shape = shape
        self.k_p, self.k_v = 100, 20       # PD control
        self.control_hz = 10
        self.dt = 0.01
        self.damping = damping
        self.success_threshold = 0.95
        self._np_random = None
        self._last_action = None
        self.keep_out = None               # (x, y, radius): drawn on the page, no physics
        self.unwrapped = self

    # --- gymnasium.Env.reset(seed) seeding, so seeds give the same start pose as gym-pusht ----
    @property
    def np_random(self):
        if self._np_random is None:
            self._np_random = np.random.Generator(np.random.PCG64(np.random.SeedSequence()))
        return self._np_random

    def _get_coverage(self):
        goal = pymunk_to_shapely(self.get_goal_pose_body(self.goal_pose), self.block.shapes)
        block = pymunk_to_shapely(self.block, self.block.shapes)
        return goal.intersection(block).area / goal.area

    def step(self, action):
        n_steps = int(1 / (self.dt * self.control_hz))
        self._last_action = action
        for _ in range(n_steps):
            acceleration = self.k_p * (action - self.agent.position) + self.k_v * (Vec2d(0, 0) - self.agent.velocity)
            self.agent.velocity += acceleration * self.dt
            self.space.step(self.dt)
        coverage = self._get_coverage()
        reward = np.clip(coverage / self.success_threshold, 0.0, 1.0)
        terminated = coverage > self.success_threshold
        return self.get_obs(), reward, terminated, False, {"is_success": terminated, "coverage": coverage}

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._np_random = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
        self._setup()
        if options is not None and options.get("reset_to_state") is not None:
            state = np.array(options.get("reset_to_state"))
        else:
            state = np.array([
                self.np_random.integers(50, 450),
                self.np_random.integers(50, 450),
                self.np_random.integers(100, 400),
                self.np_random.integers(100, 400),
                self.np_random.uniform(-np.pi, np.pi),
            ])
        self._set_state(state)
        return self.get_obs(), {"is_success": False}

    def render(self):
        """The current pose, drawn by the page (gym-pusht returns an image here)."""
        if js.checkStop():                 # the page's Stop button, between control steps
            raise KeyboardInterrupt("stopped")
        snap = {
            "polys": [[list(v) for v in s.get_vertices()] for s in self.block.shapes],
            "agent": [round(float(v), 2) for v in self.agent.position],
            "block": [round(float(self.block.position[0]), 2), round(float(self.block.position[1]), 2),
                      round(float(self.block.angle), 4)],
            "goal": [float(v) for v in self.goal_pose],
            "action": None if self._last_action is None else [round(float(v), 1) for v in self._last_action],
            "coverage": round(float(self._get_coverage()), 3),
            "keep_out": self._keep_out(),
        }
        js.postMessage(json.dumps({"type": "frame", **snap}))
        return snap

    def _keep_out(self):
        """The region to draw: sim.keep_out if set, else the paper's KEEP_OUT and RADIUS while observe reports
        the clearance from them (Section 5)."""
        if self.keep_out is not None:
            return [float(v) for v in self.keep_out]
        main = sys.modules["__main__"].__dict__
        code = getattr(main.get("observe"), "__code__", None)
        if "KEEP_OUT" in main and "RADIUS" in main and code is not None and "clearance" in code.co_names:
            return [float(main["KEEP_OUT"][0]), float(main["KEEP_OUT"][1]), float(main["RADIUS"])]
        return None

    def get_obs(self):
        return np.concatenate([np.array(self.agent.position), np.array(self.block.position),
                               [self.block.angle % (2 * np.pi)]], dtype=np.float64)

    @staticmethod
    def get_goal_pose_body(pose):
        body = pymunk.Body(1, pymunk.moment_for_box(1, (50, 100)))
        body.position = pose[:2].tolist()
        body.angle = pose[2]
        return body

    def _setup(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = self.damping if self.damping is not None else 0.0
        self.space.add(*[self.add_segment(self.space, a, b, 2) for a, b in
                         [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]])
        self.agent = self.add_circle(self.space, (256, 400), 15)
        if self.shape == "A":
            self.block, self._block_shapes = self.add_polys(self.space, (256, 300), 0, A_SHAPES)
        else:
            self.block, self._block_shapes = self.add_tee(self.space, (256, 300), 0)
        self.goal_pose = np.array([256, 256, np.pi / 4])
        self._last_action = None

    def _set_state(self, state):
        self.agent.position = list(state[:2])
        self.block.position = list(state[2:4])
        self.block.angle = state[4]
        self.space.step(self.dt)

    @staticmethod
    def add_segment(space, a, b, radius):
        return pymunk.Segment(space.static_body, a, b, radius)

    @staticmethod
    def add_circle(space, position, radius):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        shape = pymunk.Circle(body, radius)
        space.add(body, shape)
        return body

    @staticmethod
    def add_polys(space, position, angle, polys, mass=1.0):
        """A rigid block made of convex pieces; its center of mass is the area-weighted center of the pieces."""
        shapes = [pymunk.Poly(None, p) for p in polys]
        areas = [s.area for s in shapes]
        frac = [a / sum(areas) for a in areas]
        body = pymunk.Body(mass, sum(pymunk.moment_for_poly(mass * f, p) for f, p in zip(frac, polys)))
        for s in shapes:
            s.body = body
        cog = sum((s.center_of_gravity * f for s, f in zip(shapes, frac)), Vec2d(0, 0))
        body.center_of_gravity = cog
        body.angle = angle
        body.position = position
        space.add(body, *shapes)
        return body, shapes

    @staticmethod
    def add_tee(space, position, angle, scale=30):
        mass, length = 1, 4
        vertices1 = [(-length * scale / 2, scale), (length * scale / 2, scale), (length * scale / 2, 0), (-length * scale / 2, 0)]
        vertices2 = [(-scale / 2, scale), (-scale / 2, length * scale), (scale / 2, length * scale), (scale / 2, scale)]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)    # sic: gym-pusht uses vertices1 twice
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1, shape2 = pymunk.Poly(body, vertices1), pymunk.Poly(body, vertices2)
        body.center_of_gravity = (shape1.center_of_gravity + shape2.center_of_gravity) / 2
        body.angle = angle
        body.position = position
        space.add(body, shape1, shape2)
        return body, [shape1, shape2]
