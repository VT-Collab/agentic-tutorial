from app.sim.world import World
from app.sim.robot_api import RobotAPI, pick_and_place
w = World("panda", "sort")
r = RobotAPI(w)
print("start:", sorted(w.relations()))
print("left bowl:", r.get_object("left bowl"))
for obj, target in [("orange block", "left bowl"), ("yellow cylinder", "right bowl")]:
    print(obj, "->", target, pick_and_place(r, obj, target))
print("end:", sorted(w.relations()))
import math
c = w.h.body(w.objects["yellow cylinder"]); q = c.quat.to_py()
print("cylinder", [round(v, 3) for v in c.pos.to_py()], "tilt", round(math.degrees(math.acos(max(-1, min(1, 1 - 2 * (q[0] ** 2 + q[1] ** 2))))), 1), "| right bowl", r.get_object("right bowl")["position"])
h = w.h
for g1, g2, nx, ny, nz, d in h.contacts().to_py():
    b1, b2 = h.name("body", h.bodyOfGeom(int(g1))), h.name("body", h.bodyOfGeom(int(g2)))
    if "cylinder" in (b1 or "") + (b2 or ""):
        print("  contact", b1, "->", b2, h.name("geom", int(g2)) or "", "nz", round(nz, 2))
