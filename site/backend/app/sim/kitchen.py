"""A procedural kitchen: counter run with an oven, a drawer unit and a cabinet; a fridge; a microwave on
the counter; an island. Floor at z=0. Fronts face -x (toward the robot's start).

Every unit that opens is one multibody: a static carcass (fixed panel links) plus a moving link
(door or drawer) whose children are its panels and a handle. The world records, per unit, the joint,
the handle link and the closed-state front normal, which is what get_object() reports.
"""

from __future__ import annotations


FRONT = 1.4          # x of the counter fronts
DEPTH = 0.58
COUNTER_H = 0.9      # top of the counter slab
T = 0.02             # panel thickness

WHITE = [0.93, 0.92, 0.89, 1]
GRANITE = [0.24, 0.24, 0.26, 1]
STEEL = [0.72, 0.73, 0.75, 1]
DARK = [0.16, 0.16, 0.18, 1]
GLASS = [0.1, 0.12, 0.15, 1]
WOOD = [0.62, 0.52, 0.40, 1]


def box(p, half, rgba, offset=(0, 0, 0), collide=True):
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, visualFramePosition=offset)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, collisionFramePosition=offset) if collide else -1
    return col, vis


def assemble(p, base_pos, base_part, parts, base_orn=(0, 0, 0, 1)):
    """parts: dicts with name, parent (None = base), joint (fixed|revolute|prismatic), axis, pos (link frame
    relative to the parent's frame), half (box half extents), offset (box center in the link frame), rgba,
    mass. Returns (body, {name: link index})."""
    names = [q["name"] for q in parts]
    bc, bv = box(p, base_part["half"], base_part["rgba"], base_part.get("offset", (0, 0, 0)))
    cols, viss = zip(*[box(p, q["half"], q["rgba"], q.get("offset", (0, 0, 0)), q.get("collide", True)) for q in parts]) if parts else ((), ())
    jt = {"fixed": p.JOINT_FIXED, "revolute": p.JOINT_REVOLUTE, "prismatic": p.JOINT_PRISMATIC}
    body = p.createMultiBody(
        0, bc, bv, basePosition=base_pos, baseOrientation=base_orn,
        linkMasses=[q.get("mass", 0.2) for q in parts], linkCollisionShapeIndices=list(cols),
        linkVisualShapeIndices=list(viss), linkPositions=[q["pos"] for q in parts],
        linkOrientations=[[0, 0, 0, 1]] * len(parts), linkInertialFramePositions=[[0, 0, 0]] * len(parts),
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * len(parts),
        linkParentIndices=[0 if q.get("parent") is None else names.index(q["parent"]) + 1 for q in parts],
        linkJointTypes=[jt[q.get("joint", "fixed")] for q in parts],
        linkJointAxis=[q.get("axis", (0, 0, 1)) for q in parts])
    return body, {n: i for i, n in enumerate(names)}


def carcass(width, height, shelf=None, color=WHITE):
    """Static box open at the front, in the unit frame (x into the unit, origin front-bottom-center)."""
    w2 = width / 2
    parts = [
        {"name": "left", "pos": (DEPTH / 2, w2 - T / 2, height / 2), "half": (DEPTH / 2, T / 2, height / 2), "rgba": color},
        {"name": "right", "pos": (DEPTH / 2, -w2 + T / 2, height / 2), "half": (DEPTH / 2, T / 2, height / 2), "rgba": color},
        {"name": "bottom", "pos": (DEPTH / 2, 0, 0.09), "half": (DEPTH / 2, w2, T / 2), "rgba": color},
        {"name": "kick", "pos": (0.04, 0, 0.04), "half": (0.01, w2, 0.04), "rgba": DARK},
        {"name": "top", "pos": (DEPTH / 2, 0, height - T / 2), "half": (DEPTH / 2, w2, T / 2), "rgba": color},
    ]
    if shelf:
        parts.append({"name": "shelf", "pos": (DEPTH / 2, 0, shelf), "half": (DEPTH / 2 - 0.02, w2 - T, T / 2), "rgba": color})
    base = {"half": (T / 2, w2, height / 2), "offset": (DEPTH - T / 2, 0, height / 2), "rgba": color}   # back panel
    return base, parts


def side_door(width, z0, z1, hinge_left=True, color=WHITE, handle_z=None, parent=None, prefix="door"):
    """Door hinged on a vertical edge at the front plane. Opens outward (toward -x) with negative angles
    when hinged on the +y side, positive when hinged on the -y side."""
    s = 1 if hinge_left else -1
    h = z1 - z0
    hz = handle_z if handle_z is not None else h * 0.75
    return [
        {"name": prefix, "parent": parent, "joint": "revolute", "axis": (0, 0, 1), "pos": (-T / 2, s * width / 2, z0),
         "half": (T / 2, width / 2 - 0.005, h / 2), "offset": (0, -s * width / 2, h / 2), "rgba": color, "mass": 1.0},
        {"name": f"{prefix}_handle", "parent": prefix, "pos": (-0.045, -s * (width - 0.05), hz),
         "half": (0.01, 0.01, 0.1), "rgba": STEEL, "mass": 0.05},
        {"name": f"{prefix}_post", "parent": prefix, "pos": (-0.025, -s * (width - 0.05), hz),
         "half": (0.012, 0.008, 0.06), "rgba": STEEL, "mass": 0.02, "collide": False},
    ], ("revolute", -s, (-1.9, 0.0) if s > 0 else (0.0, 1.9))


FRIDGE = [0.85, 0.86, 0.87, 1]
FLOOR = [0.8, 0.78, 0.74, 1]


def build(w) -> None:
    """Create the kitchen in world w (registers furniture, units, objects)."""
    p = w.p
    for rgba, material in ((STEEL, "steel"), (FRIDGE, "steel"), (GLASS, "glass"), (GRANITE, "granite"),
                           (DARK, "plastic"), (WHITE, "paint"), (WOOD, "wood"), (FLOOR, "tile")):
        w.materials[tuple(round(c, 2) for c in rgba)] = material
    # room
    w.add_static("floor", *box(p, (2.6, 2.6, 0.01), FLOOR), pos=(0, 0, -0.01), kind="floor", obstacle=False)

    # counter run: oven [-1.3,-0.7], drawers [-0.7,-0.2], cabinet [-0.2,0.4], plain [0.4,1.05]
    carcass_h = COUNTER_H - 0.04
    w.add_static("counter", *box(p, (DEPTH / 2 + 0.02, 1.185, 0.02), GRANITE), pos=(FRONT + DEPTH / 2 - 0.02, -0.125, COUNTER_H - 0.02), kind="surface")
    w.add_static("plain cabinet", *box(p, (DEPTH / 2, 0.325, carcass_h / 2), WHITE), pos=(FRONT + DEPTH / 2, 0.725, carcass_h / 2), kind="furniture")

    # oven: door hinged at the bottom
    base, parts = carcass(0.6, carcass_h, color=DARK)
    parts += [
        {"name": "panel", "pos": (-T / 2, 0, 0.76), "half": (T / 2, 0.29, 0.06), "rgba": DARK},
        {"name": "door", "joint": "revolute", "axis": (0, 1, 0), "pos": (-T / 2, 0, 0.11),
         "half": (T / 2, 0.29, 0.29), "offset": (0, 0, 0.29), "rgba": STEEL, "mass": 2.0},
        {"name": "window", "parent": "door", "pos": (-0.012, 0, 0.3), "half": (0.002, 0.2, 0.14), "rgba": GLASS, "mass": 0.01, "collide": False},
        {"name": "door_handle", "parent": "door", "pos": (-0.05, 0, 0.52), "half": (0.01, 0.22, 0.01), "rgba": STEEL, "mass": 0.05},
        {"name": "door_post", "parent": "door", "pos": (-0.03, 0, 0.52), "half": (0.012, 0.2, 0.006), "rgba": STEEL, "mass": 0.02, "collide": False},
    ]
    body, links = assemble(p, (FRONT, -1.0, 0), base, parts)
    w.add_unit("oven", body, links["door"], links["door_handle"], "revolute", open_sign=-1, limits=(-1.5, 0.0), friction=3.0)

    # drawer unit: top drawer + closed lower front
    base, parts = carcass(0.5, carcass_h)
    dz = 0.62
    parts += [
        {"name": "lower", "pos": (-T / 2, 0, 0.35), "half": (T / 2, 0.245, 0.26), "rgba": WHITE},
        {"name": "drawer", "joint": "prismatic", "axis": (1, 0, 0), "pos": (0, 0, dz),
         "half": (0.23, 0.22, 0.008), "offset": (0.25, 0, 0.0), "rgba": WHITE, "mass": 1.0},
        {"name": "drawer_front", "parent": "drawer", "pos": (-T / 2, 0, 0.09), "half": (T / 2, 0.245, 0.1), "rgba": WHITE, "mass": 0.2},
        {"name": "drawer_left", "parent": "drawer", "pos": (0.25, 0.215, 0.05), "half": (0.23, 0.008, 0.05), "rgba": WHITE, "mass": 0.1},
        {"name": "drawer_right", "parent": "drawer", "pos": (0.25, -0.215, 0.05), "half": (0.23, 0.008, 0.05), "rgba": WHITE, "mass": 0.1},
        {"name": "drawer_back", "parent": "drawer", "pos": (0.47, 0, 0.05), "half": (0.008, 0.22, 0.05), "rgba": WHITE, "mass": 0.1},
        {"name": "drawer_handle", "parent": "drawer", "pos": (-0.055, 0, 0.12), "half": (0.01, 0.1, 0.01), "rgba": STEEL, "mass": 0.05},
        {"name": "drawer_post", "parent": "drawer", "pos": (-0.035, 0, 0.12), "half": (0.012, 0.08, 0.006), "rgba": STEEL, "mass": 0.02, "collide": False},
    ]
    body, links = assemble(p, (FRONT, -0.45, 0), base, parts)
    w.add_unit("top drawer", body, links["drawer"], links["drawer_handle"], "prismatic", open_sign=-1, limits=(-0.38, 0.0), friction=8.0)

    # cabinet with a shelf; door hinged on its left (+y) edge
    base, parts = carcass(0.6, carcass_h, shelf=0.45)
    door, (kind, sign, lim) = side_door(0.6, 0.1, carcass_h - 0.02, hinge_left=True, handle_z=0.55)
    body, links = assemble(p, (FRONT, 0.1, 0), base, parts + door)
    w.add_unit("cabinet", body, links["door"], links["door_handle"], kind, open_sign=sign, limits=lim, friction=2.0)

    # microwave on the counter, door hinged on the left
    mw_w, mw_h = 0.48, 0.3
    parts = [
        {"name": "left", "pos": (0.18, mw_w / 2 - T / 2, mw_h / 2), "half": (0.18, T / 2, mw_h / 2), "rgba": DARK},
        {"name": "right", "pos": (0.18, -mw_w / 2 + T / 2, mw_h / 2), "half": (0.18, T / 2, mw_h / 2), "rgba": DARK},
        {"name": "bottom", "pos": (0.18, 0, T / 2), "half": (0.18, mw_w / 2, T / 2), "rgba": DARK},
        {"name": "top", "pos": (0.18, 0, mw_h - T / 2), "half": (0.18, mw_w / 2, T / 2), "rgba": DARK},
    ]
    door, (kind, sign, lim) = side_door(mw_w, 0.0, mw_h, hinge_left=True, color=GLASS, handle_z=0.15)
    door[1]["half"] = (0.01, 0.01, 0.08)
    base = {"half": (T / 2, mw_w / 2, mw_h / 2), "offset": (0.36 - T / 2, 0, mw_h / 2), "rgba": DARK}
    body, links = assemble(p, (FRONT + 0.15, 0.75, COUNTER_H), base, parts + door)
    w.add_unit("microwave", body, links["door"], links["door_handle"], kind, open_sign=sign, limits=lim, friction=1.0)

    # fridge, door hinged on its left (+y) edge
    fr_w, fr_h = 0.65, 1.8
    base, parts = carcass(fr_w, fr_h, shelf=0.9, color=FRIDGE)
    door, (kind, sign, lim) = side_door(fr_w, 0.1, fr_h - 0.02, hinge_left=True, color=FRIDGE, handle_z=0.95)
    door[1]["half"] = (0.01, 0.01, 0.25)
    body, links = assemble(p, (FRONT, 1.45, 0), base, parts + door)
    w.add_unit("fridge", body, links["door"], links["door_handle"], kind, open_sign=sign, limits=lim, friction=2.0)

    # island
    w.add_static("island", *box(p, (0.3, 0.5, COUNTER_H / 2), WOOD), pos=(-0.05, 0, COUNTER_H / 2), kind="surface")

    def ycb(name, x, y, z, mass=0.15, yaw=0.0, kind="object"):
        return {"name": name, "shape": "ycb", "model": name.replace(" ", "_"), "pos": [x, y, z], "mass": mass,
                "yaw": yaw, "kind": kind}

    F = FRONT     # masses below: kg, approximately the YCB published values
    for spec in [
        # island
        ycb("bowl", -0.2, 0.17, COUNTER_H, 0.147, kind="container"),
        ycb("plate", -0.17, -0.22, COUNTER_H, 0.279, kind="container"),
        ycb("apple", -0.27, 0.38, COUNTER_H, 0.068),
        ycb("banana", -0.26, -0.01, COUNTER_H, 0.066, yaw=0.0),
        ycb("mug", -0.05, 0.35, COUNTER_H, 0.118),
        # counter
        ycb("coffee can", F + 0.18, -0.3, COUNTER_H, 0.414),
        ycb("cracker box", F + 0.4, -1.12, COUNTER_H, 0.411, yaw=1.57),
        ycb("sugar box", F + 0.4, -0.88, COUNTER_H, 0.514, yaw=1.57),
        ycb("sponge", F + 0.18, 0.15, COUNTER_H, 0.0062),
        ycb("pitcher", F + 0.35, 0.2, COUNTER_H, 0.178),
        # top drawer
        ycb("spoon", F + 0.25, -0.53, 0.632, 0.03),
        ycb("fork", F + 0.25, -0.45, 0.632, 0.034),
        ycb("knife", F + 0.25, -0.37, 0.632, 0.031),
        # cabinet: shelf and floor
        ycb("soup can", F + 0.2, 0.0, 0.465, 0.349),
        ycb("tuna can", F + 0.2, 0.2, 0.465, 0.171),
        ycb("gelatin box", F + 0.22, 0.0, 0.1, 0.097),
        ycb("pudding box", F + 0.22, 0.22, 0.1, 0.187),
        # fridge: shelf and floor
        ycb("mustard bottle", F + 0.22, 1.3, 0.91, 0.603),
        ycb("lemon", F + 0.2, 1.5, 0.91, 0.029),
        ycb("orange", F + 0.35, 1.58, 0.91, 0.047),
        ycb("pear", F + 0.4, 1.3, 0.91, 0.049),
        ycb("peach", F + 0.22, 1.35, 0.1, 0.033),
        ycb("strawberry", F + 0.25, 1.55, 0.1, 0.018),
    ]:
        w.add_object(spec)
