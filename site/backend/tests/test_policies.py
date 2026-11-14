import queue

import pytest

from app.human import Human
from app.llm.client import MockLLM
from app.policies import POLICIES
from app.policies.base import Context
from app.sim.robot_api import RobotAPI
from app.sim.world import World


def make_ctx(emb="panda", scene="cubes", said=()):
    w = World(emb, scene, realtime=False)
    inbox, events = queue.Queue(), []
    for text in said:
        inbox.put({"type": "say", "text": text})
    ctx = Context(world=w, robot=RobotAPI(w), human=Human(w, inbox, events.append),
                  llm=MockLLM(delay=0), emit=events.append, review_s=0.05)
    return ctx, events


def on_top(ctx, a, b):
    oa, ob = ctx.robot.get_object(a), ctx.robot.get_object(b)
    dx = abs(oa["position"][0] - ob["position"][0])
    dy = abs(oa["position"][1] - ob["position"][1])
    return dx < 0.02 and dy < 0.02 and oa["position"][2] > ob["top_z"]


@pytest.mark.parametrize("emb", ["panda", "xarm6", "iiwa", "yam", "piper", "g1"])
@pytest.mark.parametrize("policy", ["scripted", "trajgen", "memo", "droc"])
def test_stack(policy, emb):
    ctx, events = make_ctx(emb)
    POLICIES[policy]().run("put the red cube on the blue cube", ctx)
    assert on_top(ctx, "red cube", "blue cube"), [e for e in events if e["type"] == "log"]


def test_memo_correction_rolls_back_and_learns():
    ctx, events = make_ctx(said=["no, put it on the green cube"])
    POLICIES["memo"]().run("put the red cube on the blue cube", ctx)
    assert on_top(ctx, "red cube", "green cube")
    assert ctx.memory["skillbook"] and "green" in ctx.memory["skillbook"][0]["value"]
    # the lesson is retrieved the next time this subtask comes up
    assert "green" in POLICIES["memo"]().retrieve(ctx, "PLACE(red cube, blue cube)")


def test_bowl_scene_trajgen():
    ctx, _ = make_ctx(scene="sort")
    POLICIES["trajgen"]().run("put the orange block in the left bowl", ctx)
    o, b = ctx.robot.get_object("orange block"), ctx.robot.get_object("left bowl")
    assert abs(o["position"][0] - b["position"][0]) < 0.05 and abs(o["position"][1] - b["position"][1]) < 0.05


def test_scene_message_has_meshes():
    w = World("panda", "cubes", realtime=False)
    msg = w.scene_msg()
    assert len(msg["nodes"]) == len(msg["frame"])
    assert any(v.get("mesh", "").endswith(".obj") for n in msg["nodes"] for v in n["visuals"])


def test_vision_model_gets_scene_image():
    ctx, events = make_ctx()
    ctx.llm.vision = True
    sent = []
    chat = ctx.llm.chat
    ctx.llm.chat = lambda messages, **kw: sent.append(messages) or chat(messages, **kw)
    POLICIES["trajgen"]().run("put the red cube on the blue cube", ctx)
    assert on_top(ctx, "red cube", "blue cube")
    parts = sent[0][-1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert any(e.get("role") == "image" for e in events)


@pytest.mark.skipif(not __import__("shutil").which("opencode"), reason="opencode not installed")
def test_memo_agentic_with_correction():
    ctx, events = make_ctx("yam")
    fixes = ["no, put it on the green cube"]
    emit = ctx.emit

    def answer_review(m):          # a visitor correcting the first review
        emit(m)
        if m["type"] == "review" and fixes:
            ctx.human.inbox.put({"type": "say", "text": fixes.pop()})
    ctx.emit = ctx.human.emit = answer_review
    POLICIES["memo_agentic"]().run("put the red cube on the blue cube", ctx)
    assert on_top(ctx, "red cube", "green cube")
    kinds = {e["kind"] for e in ctx.memory["skillbook"]}
    assert {"skill", "feedback"} <= kinds


def test_trajgen_takes_feedback_in_next_prompt():
    ctx, _ = make_ctx(said=["no, put it on the green cube"])
    POLICIES["trajgen"]().run("put the red cube on the blue cube", ctx)
    assert on_top(ctx, "red cube", "green cube")


def test_droc_plan_level_correction_replans_and_is_remembered():
    ctx, events = make_ctx(said=["no, put it on the green cube"])
    POLICIES["droc"]().run("put the red cube on the blue cube", ctx)
    assert on_top(ctx, "red cube", "green cube")
    assert any(e.get("text", "").startswith("high-level") for e in events)
    kb = ctx.memory["droc"]["tasks"]["put the red cube on the blue cube"]
    assert any("green" in c for c in kb["constraints"])
    # a later task of the same kind gets the constraint in its plan prompt
    seen = []
    chat = ctx.llm.chat
    ctx.llm.chat = lambda m, **kw: seen.append(m[-1]["content"]) or chat(m, **kw)
    POLICIES["droc"]().run("put the blue cube on the red cube", ctx)
    assert any("green" in s for s in seen if "MODE: droc_plan" in s)


def in_bowl(ctx, obj):
    o, b = ctx.robot.get_object(obj), ctx.robot.get_object("bowl")
    return abs(o["position"][0] - b["position"][0]) < 0.05 and abs(o["position"][1] - b["position"][1]) < 0.05 \
        and o["position"][2] < b["top_z"] + 0.05


@pytest.mark.parametrize("emb", ["mobile_panda", "g1"])
def test_kitchen_drive_and_place(emb):
    ctx, _ = make_ctx(emb, "kitchen")
    POLICIES["scripted"]().run("put the apple in the bowl", ctx)
    assert in_bowl(ctx, "apple")


@pytest.mark.parametrize("unit", ["top drawer", "cabinet"])
def test_kitchen_open(unit):
    ctx, _ = make_ctx("mobile_panda", "kitchen")
    POLICIES["scripted"]().run(f"open the {unit}", ctx)
    assert ctx.robot.get_object(unit)["open_fraction"] >= 0.45


@pytest.mark.skipif(not __import__("shutil").which("opencode"), reason="opencode not installed")
def test_kitchen_memo_agentic():
    ctx, _ = make_ctx("mobile_panda", "kitchen")
    POLICIES["memo_agentic"]().run("put the banana in the bowl", ctx)
    assert in_bowl(ctx, "banana")


def test_kitchen_api_doc_and_render():
    ctx, _ = make_ctx("g1", "kitchen")
    doc = ctx.robot.doc()
    assert "go_to" in doc and "side_grasp" in doc and "floor at z=0" in doc
    assert ctx.world.render_png()[:4] == b"\x89PNG"


def test_agentic_cap_refuses_when_busy(monkeypatch):
    import multiprocessing as mp
    from app import worker
    slots = mp.get_context("spawn").BoundedSemaphore(1)
    slots.acquire()                       # another visitor holds the only slot
    monkeypatch.setattr(worker, "AGENT_SLOTS", slots)
    w, events = World("panda", "cubes", realtime=False), []
    human = Human(w, queue.Queue(), events.append)
    worker.run_episode({"policy": "memo_agentic", "task": "put the red cube on the blue cube"}, w, human, {}, events.append)
    assert any("busy" in e.get("text", "") for e in events)
    assert events[-1]["state"] == "idle"
    slots.release()
    assert slots.acquire(timeout=0)       # nothing leaked
