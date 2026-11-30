import asyncio, collections, time
from app.session import Session
counts = collections.Counter()
errors = []
def emit(m):
    counts[m["type"]] += 1
    if m["type"] == "log" and m["role"] == "error":
        errors.append(m["text"][:300])
s = Session(emit)
print("config:", {k: [x["name"] if isinstance(x, dict) else x for x in v] for k, v in s.config().items()})
for policy in ["scripted", "trajgen", "memo", "droc"]:
    s.build("panda", "cubes")
    counts.clear(); errors.clear()
    t0 = time.time()
    s.receive({"type": "start", "policy": policy, "model": "mock", "task": "put the red cube on the blue cube", "review_s": 0.3})
    await s.task
    rel = sorted(s.world.relations())
    print(f"{policy:9} ok={'on(red cube, blue cube)' in rel} {time.time() - t0:4.1f}s  logs={counts['log']} frames={counts['frame']} errors={errors[:2]}")
