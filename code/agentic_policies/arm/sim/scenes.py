"""Scenes: a list of objects on a table. Positions are in the world frame, table top at z=0."""

SCENES = {
    "cubes": {
        "label": "Three cubes",
        "objects": [
            {"name": "red cube", "shape": "box", "size": [0.045] * 3, "rgba": [0.85, 0.2, 0.2, 1], "pos": [0.05, -0.15, 0]},
            {"name": "green cube", "shape": "box", "size": [0.045] * 3, "rgba": [0.2, 0.7, 0.3, 1], "pos": [0.12, 0.05, 0]},
            {"name": "blue cube", "shape": "box", "size": [0.045] * 3, "rgba": [0.2, 0.35, 0.85, 1], "pos": [-0.02, 0.18, 0]},
        ],
    },
    "sort": {
        "label": "Blocks and bowls",
        "objects": [
            {"name": "orange block", "shape": "box", "size": [0.04, 0.04, 0.04], "rgba": [1.0, 0.6, 0.0, 1], "pos": [0.0, -0.05, 0]},
            {"name": "purple block", "shape": "box", "size": [0.04, 0.04, 0.04], "rgba": [0.55, 0.3, 0.75, 1], "pos": [0.1, 0.08, 0]},
            {"name": "yellow cylinder", "shape": "cylinder", "radius": 0.022, "height": 0.06, "rgba": [0.95, 0.85, 0.2, 1], "pos": [-0.05, 0.1, 0]},
            {"name": "left bowl", "shape": "bowl", "radius": 0.07, "height": 0.04, "rgba": [0.8, 0.8, 0.8, 1], "pos": [0.05, 0.27, 0], "static": True},
            {"name": "right bowl", "shape": "bowl", "radius": 0.07, "height": 0.04, "rgba": [0.55, 0.55, 0.6, 1], "pos": [0.05, -0.27, 0], "static": True},
        ],
    },
    "kitchen": {
        "label": "Kitchen",
        "kind": "kitchen",
        "robot_start": (-1.25, 0.0, 0.0),
        "embodiments": ["mobile_panda", "g1"],
        "objects": [],   # built in kitchen.py
    },
}


def embodiments_for(scene: str) -> list[str]:
    from .embodiments import EMBODIMENTS
    spec = SCENES[scene]
    return spec.get("embodiments") or [n for n, e in EMBODIMENTS.items() if e.tabletop]
