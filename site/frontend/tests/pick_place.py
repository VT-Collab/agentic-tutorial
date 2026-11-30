import time
from app.sim.world import World
from app.sim.robot_api import RobotAPI, pick_and_place

frames = []
t0 = time.time()
w = World("panda", "cubes", publish=lambda m: frames.append(m["type"]))
print(f"built in {time.time() - t0:.1f}s; objects {list(w.objects)}")
print("start relations:", sorted(w.relations()))
r = RobotAPI(w)
print("red cube:", r.get_object("red cube"))
t0 = time.time()
ok = pick_and_place(r, "red cube", "blue cube")
print(f"pick_and_place -> {ok} in {time.time() - t0:.1f}s wall, {w.steps / w.hz:.1f}s sim, {frames.count('frame')} frames")
print("relations:", sorted(w.relations()))
ck = w.checkpoint()
pick_and_place(r, "green cube", "red cube")
print("tower:", sorted(w.relations()))
w.restore(ck)
print("restored:", sorted(w.relations()))
