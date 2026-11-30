"""A kitchen in MJCF: a wall oven in a tall unit, a counter run over a drawer unit and a cabinet; a fridge; a
microwave on the counter; an island. Floor at z=0. Fronts face -x (toward the robot's start).

Each unit that opens is a static carcass body with one moving child (door or drawer) on a hinge or slide joint;
the handle is a geom of the moving body. Ported from the PyBullet showcase, with the oven raised and the cabinet
narrowed so a humanoid and a wide mobile base can both open everything.
"""

from __future__ import annotations

FRONT = 1.4          # x of the counter fronts
DEPTH = 0.58
COUNTER_H = 0.9      # top of the counter slab
T = 0.02             # panel thickness
ISLAND_X = -0.3      # island center; its far edge leaves a 1.3 m aisle to the counter

WHITE = [0.93, 0.92, 0.89, 1]
GRANITE = [0.24, 0.24, 0.26, 1]
STEEL = [0.72, 0.73, 0.75, 1]
DARK = [0.16, 0.16, 0.18, 1]
GLASS = [0.1, 0.12, 0.15, 1]
WOOD = [0.62, 0.52, 0.40, 1]
FRIDGE = [0.85, 0.86, 0.87, 1]
FLOOR = [0.8, 0.78, 0.74, 1]


def _v(x) -> str:
    return " ".join(f"{float(a):.4g}" for a in x)


def _geom(q, name=None, at=(0, 0, 0)) -> str:
    pos = [a + b + c for a, b, c in zip(at, q.get("pos", (0, 0, 0)), q.get("offset", (0, 0, 0)))]
    collide = "" if q.get("collide", True) else ' contype="0" conaffinity="0"'
    mass = f' mass="{q["mass"]}"' if "mass" in q else ""
    label = f' name="{name}"' if name else ""
    return (f'<geom{label} type="box" size="{_v(q["half"])}" pos="{_v(pos)}" rgba="{_v(q["rgba"])}"{mass}{collide}/>')


def carcass(width, height, shelf=None, color=WHITE):
    """Box open at the front, in the unit frame (x into the unit, origin front-bottom-center)."""
    w2 = width / 2
    parts = [
        {"pos": (DEPTH / 2, w2 - T / 2, height / 2), "half": (DEPTH / 2, T / 2, height / 2), "rgba": color},
        {"pos": (DEPTH / 2, -w2 + T / 2, height / 2), "half": (DEPTH / 2, T / 2, height / 2), "rgba": color},
        {"pos": (DEPTH / 2, 0, 0.09), "half": (DEPTH / 2, w2, T / 2), "rgba": color},
        {"pos": (0.04, 0, 0.04), "half": (0.01, w2, 0.04), "rgba": DARK},
        {"pos": (DEPTH / 2, 0, height - T / 2), "half": (DEPTH / 2, w2, T / 2), "rgba": color},
        {"pos": (DEPTH - T / 2, 0, height / 2), "half": (T / 2, w2, height / 2), "rgba": color},     # back
    ]
    if shelf:
        parts.append({"pos": (DEPTH / 2, 0, shelf), "half": (DEPTH / 2 - 0.02, w2 - T, T / 2), "rgba": color})
    return parts


def side_door(width, z0, z1, hinge_left=True, color=WHITE, handle_z=None, handle_half=0.1):
    """A door hinged on a vertical edge at the front plane: (moving part, its children, joint).
    Hinged on the +y side it opens outward (toward -x) with negative angles."""
    s = 1 if hinge_left else -1
    h = z1 - z0
    hz = handle_z if handle_z is not None else h * 0.75     # above the door's bottom edge
    door = {"pos": (-T / 2, s * width / 2, z0), "half": (T / 2, width / 2 - 0.005, h / 2),
            "offset": (0, -s * width / 2, h / 2), "rgba": color, "mass": 1.0}
    kids = [{"handle": True, "pos": (-0.045, -s * (width - 0.05), hz), "half": (0.01, 0.01, handle_half), "rgba": STEEL},
            {"pos": (-0.025, -s * (width - 0.05), hz), "half": (0.012, 0.008, 0.6 * handle_half), "rgba": STEEL,
             "collide": False}]
    lim = (-1.9, 0.0) if s > 0 else (0.0, 1.9)
    return door, kids, {"type": "revolute", "axis": (0, 0, 1), "limits": lim, "sign": -s, "width": width}


def _unit(name, pos, fixed, moving, kids, joint, friction):
    """MJCF for one unit, and what the world needs to know about it."""
    jt = "hinge" if joint["type"] == "revolute" else "slide"
    lo, hi = joint["limits"]
    inner = "".join(_geom({**q, "mass": q.get("mass", 0.05)}, f"{name}/handle" if q.get("handle") else None)
                    for q in kids)
    xml = (f'<body name="{name}" pos="{_v(pos)}">' + "".join(_geom(q) for q in fixed) +
           f'<body name="{name}/front" pos="{_v(moving["pos"])}">'
           f'<joint name="{name}/joint" type="{jt}" axis="{_v(joint["axis"])}" range="{lo} {hi}" damping="2" '
           f'frictionloss="{friction}" armature="0.05"/>'
           + _geom({**moving, "pos": (0, 0, 0)}) + inner + "</body></body>")
    return xml, {"type": joint["type"], "axis": list(joint["axis"]), "limits": (lo, hi), "sign": joint["sign"],
                 "width": joint.get("width")}


def build() -> tuple[str, dict]:
    """(worldbody MJCF, {"units": name -> joint info, "furniture": name -> kind, "objects": [specs], "walls": [bodies]})."""
    xml, units = [], {}
    xml.append(f'<geom name="floor" type="plane" size="2.6 2.6 0.1" rgba="{_v(FLOOR)}"/>')
    # the wall behind the counter run, deep enough that nothing plans a path behind it
    xml.append(f'<body name="wall" pos="{FRONT + DEPTH + 0.32} 0 1.1"><geom type="box" size="0.3 2.6 1.1" rgba="0.9 0.89 0.86 1"/></body>')
    carcass_h = COUNTER_H - 0.04
    xml.append(f'<body name="counter" pos="{_v((FRONT + DEPTH / 2 - 0.02, 0.18, COUNTER_H - 0.02))}">'
               f'<geom type="box" size="{_v((DEPTH / 2 + 0.02, 0.88, 0.02))}" rgba="{_v(GRANITE)}"/></body>')
    xml.append(f'<body name="plain cabinet" pos="{_v((FRONT + DEPTH / 2, 0.725, carcass_h / 2))}">'
               f'<geom type="box" size="{_v((DEPTH / 2, 0.325, carcass_h / 2))}" rgba="{_v(WHITE)}"/></body>')
    xml.append(f'<body name="island" pos="{_v((ISLAND_X, 0, COUNTER_H / 2))}">'
               f'<geom type="box" size="{_v((0.3, 0.5, COUNTER_H / 2))}" rgba="{_v(WOOD)}"/></body>')

    def add(name, pos, fixed, moving, kids, joint, friction):
        x, info = _unit(name, pos, fixed, moving, kids, joint, friction)
        xml.append(x)
        units[name] = info

    # wall oven in a tall unit: door hinged at the bottom (0.72 m), handle at 1.16 m
    fixed = carcass(0.6, 2.0) + [
        {"pos": (DEPTH / 2, 0, 0.71), "half": (DEPTH / 2 - 0.02, 0.28, T / 2), "rgba": DARK},     # oven floor
        {"pos": (DEPTH / 2, 0, 1.25), "half": (DEPTH / 2 - 0.02, 0.28, T / 2), "rgba": DARK},     # oven top
        {"pos": (DEPTH - 0.03, 0, 0.98), "half": (0.01, 0.28, 0.26), "rgba": DARK},                # oven back
        {"pos": (-T / 2, 0, 0.4), "half": (T / 2, 0.29, 0.3), "rgba": WHITE},                     # fronts
        {"pos": (-T / 2, 0, 1.31), "half": (T / 2, 0.29, 0.05), "rgba": DARK},
        {"pos": (-T / 2, 0, 1.68), "half": (T / 2, 0.29, 0.3), "rgba": WHITE}]
    door = {"pos": (-T / 2, 0, 0.72), "half": (T / 2, 0.29, 0.26), "offset": (0, 0, 0.26), "rgba": STEEL, "mass": 2.0}
    kids = [{"pos": (-0.012, 0, 0.28), "half": (0.002, 0.2, 0.12), "rgba": GLASS, "collide": False},
            {"handle": True, "pos": (-0.05, 0, 0.44), "half": (0.01, 0.22, 0.01), "rgba": STEEL},
            {"pos": (-0.03, 0, 0.44), "half": (0.012, 0.2, 0.006), "rgba": STEEL, "collide": False}]
    add("oven", (FRONT, -1.0, 0), fixed, door, kids, {"type": "revolute", "axis": (0, 1, 0), "limits": (-1.5, 0.0), "sign": -1}, 6.0)

    # drawer unit: a wide top drawer over a closed lower front
    dz, w2 = 0.62, 0.35
    fixed = carcass(2 * w2, carcass_h) + [{"pos": (-T / 2, 0, 0.35), "half": (T / 2, w2 - 0.005, 0.26), "rgba": WHITE}]
    drawer = {"pos": (0, 0, dz), "half": (0.23, w2 - 0.03, 0.008), "offset": (0.25, 0, 0.0), "rgba": WHITE, "mass": 1.0}
    kids = [{"pos": (-T / 2, 0, 0.09), "half": (T / 2, w2 - 0.005, 0.1), "rgba": WHITE},
            {"pos": (0.25, w2 - 0.035, 0.05), "half": (0.23, 0.008, 0.05), "rgba": WHITE},
            {"pos": (0.25, -w2 + 0.035, 0.05), "half": (0.23, 0.008, 0.05), "rgba": WHITE},
            {"pos": (0.47, 0, 0.05), "half": (0.008, w2 - 0.03, 0.05), "rgba": WHITE},
            {"handle": True, "pos": (-0.055, 0, 0.12), "half": (0.01, 0.1, 0.01), "rgba": STEEL},
            {"pos": (-0.035, 0, 0.12), "half": (0.012, 0.08, 0.006), "rgba": STEEL, "collide": False}]
    add("top drawer", (FRONT, -0.35, 0), fixed, drawer, kids, {"type": "prismatic", "axis": (1, 0, 0), "limits": (-0.38, 0.0), "sign": -1}, 8.0)

    # cabinet with a shelf; one narrow door hinged on its left (+y) edge
    door, kids, joint = side_door(0.4, 0.1, carcass_h - 0.02, handle_z=0.66)
    add("cabinet", (FRONT, 0.2, 0), carcass(0.4, carcass_h, shelf=0.45), door, kids, joint, 2.0)

    # microwave on the counter, door hinged on the left
    mw_w, mw_h = 0.48, 0.3
    fixed = [{"pos": (0.18, mw_w / 2 - T / 2, mw_h / 2), "half": (0.18, T / 2, mw_h / 2), "rgba": DARK},
             {"pos": (0.18, -mw_w / 2 + T / 2, mw_h / 2), "half": (0.18, T / 2, mw_h / 2), "rgba": DARK},
             {"pos": (0.18, 0, T / 2), "half": (0.18, mw_w / 2, T / 2), "rgba": DARK},
             {"pos": (0.18, 0, mw_h - T / 2), "half": (0.18, mw_w / 2, T / 2), "rgba": DARK},
             {"pos": (0.36 - T / 2, 0, mw_h / 2), "half": (T / 2, mw_w / 2, mw_h / 2), "rgba": DARK}]
    door, kids, joint = side_door(mw_w, 0.0, mw_h, color=GLASS, handle_z=0.15, handle_half=0.08)
    add("microwave", (FRONT + 0.15, 0.75, COUNTER_H), fixed, door, kids, joint, 1.0)

    # fridge, door hinged on its left (+y) edge
    fr_w, fr_h = 0.65, 1.8
    door, kids, joint = side_door(fr_w, 0.1, fr_h - 0.02, color=FRIDGE, handle_z=0.95, handle_half=0.25)
    add("fridge", (FRONT, 1.45, 0), carcass(fr_w, fr_h, shelf=0.9, color=FRIDGE), door, kids, joint, 2.0)

    def box(name, x, y, z, size, rgba, mass=0.15, yaw=0.0):
        return {"name": name, "shape": "box", "size": size, "rgba": rgba, "pos": [x, y, z], "mass": mass, "yaw": yaw}

    def cyl(name, x, y, z, r, h, rgba, mass=0.15):
        return {"name": name, "shape": "cylinder", "radius": r, "height": h, "rgba": rgba, "pos": [x, y, z], "mass": mass}

    def ball(name, x, y, z, r, rgba, mass=0.05):
        return {"name": name, "shape": "sphere", "radius": r, "rgba": rgba, "pos": [x, y, z], "mass": mass}

    F, C, I = FRONT, COUNTER_H, ISLAND_X + 0.05     # I: island positions as in the PyBullet kitchen (island at -0.05)
    objects = [
        # island
        {"name": "bowl", "shape": "bowl", "radius": 0.07, "height": 0.05, "rgba": [0.9, 0.9, 0.87, 1], "pos": [I - 0.2, 0.17, C]},
        {"name": "plate", "shape": "bowl", "radius": 0.1, "height": 0.015, "rgba": [0.96, 0.96, 0.95, 1], "pos": [I - 0.15, -0.25, C]},
        ball("apple", I - 0.27, 0.38, C, 0.036, [0.8, 0.1, 0.1, 1]),
        box("banana", I - 0.26, -0.01, C, [0.035, 0.17, 0.035], [0.95, 0.85, 0.25, 1], 0.07),
        cyl("mug", I - 0.05, 0.35, C, 0.04, 0.09, [0.2, 0.4, 0.8, 1], 0.12),
        # counter
        cyl("coffee can", F + 0.12, -0.3, C, 0.035, 0.13, [0.55, 0.15, 0.1, 1], 0.4),
        box("cracker box", F + 0.4, -0.55, C, [0.06, 0.16, 0.21], [0.85, 0.2, 0.15, 1], 0.41),
        box("sugar box", F + 0.4, 0.3, C, [0.04, 0.09, 0.175], [0.95, 0.9, 0.55, 1], 0.5),
        box("sponge", F + 0.12, 0.15, C, [0.07, 0.11, 0.03], [0.55, 0.8, 0.25, 1], 0.01),
        # top drawer (its floor is at z=0.628)
        box("spoon", F + 0.25, -0.55, dz + 0.008, [0.15, 0.025, 0.012], [0.78, 0.79, 0.81, 1], 0.03),
        box("fork", F + 0.25, -0.35, dz + 0.008, [0.15, 0.025, 0.012], [0.7, 0.71, 0.74, 1], 0.03),
        box("knife", F + 0.25, -0.15, dz + 0.008, [0.17, 0.02, 0.012], [0.6, 0.61, 0.64, 1], 0.03),
        # cabinet: shelf and floor
        cyl("soup can", F + 0.2, 0.1, 0.46, 0.033, 0.1, [0.8, 0.15, 0.15, 1], 0.35),
        cyl("tuna can", F + 0.2, 0.28, 0.46, 0.042, 0.033, [0.3, 0.4, 0.7, 1], 0.17),
        box("gelatin box", F + 0.22, 0.1, 0.1, [0.028, 0.085, 0.073], [0.85, 0.3, 0.5, 1], 0.1),
        box("pudding box", F + 0.22, 0.28, 0.1, [0.035, 0.11, 0.089], [0.5, 0.3, 0.2, 1], 0.19),
        # fridge: shelf and floor
        box("mustard bottle", F + 0.22, 1.3, 0.91, [0.05, 0.09, 0.19], [0.95, 0.8, 0.1, 1], 0.6),
        ball("lemon", F + 0.2, 1.5, 0.91, 0.027, [0.95, 0.9, 0.2, 1], 0.03),
        ball("orange", F + 0.35, 1.58, 0.91, 0.037, [1.0, 0.55, 0.05, 1], 0.05),
        ball("peach", F + 0.22, 1.35, 0.1, 0.03, [1.0, 0.7, 0.45, 1], 0.03),
    ]
    furniture = {"counter": "surface", "island": "surface", "plain cabinet": "furniture"}
    return "".join(xml), {"units": units, "furniture": furniture, "objects": objects, "walls": ["wall"]}
