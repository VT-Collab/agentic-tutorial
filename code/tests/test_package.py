"""Offline checks with the mock models (no downloads): pip install -e .[pusht,arm,test] && pytest"""

import json

import pytest

from agentic_policies import AgenticPolicy, make_model, tool_schema


def test_done_reads_like_the_paper():
    from agentic_policies.pusht import PushT
    done = next(t for t in PushT().tools() if t.__name__ == "done")
    assert tool_schema(done) == {"type": "function", "function": {
        "name": "done", "parameters": {"type": "object", "properties": {}},
        "description": "Declare the task complete. Call this only when position and angle are\nboth within tolerance."}}


def test_context_after_one_decision_matches_the_paper():
    from agentic_policies.pusht import PushT
    env = PushT(seed=0)
    h0 = json.loads(env.observe())
    assert (h0["position"]["error_px"], h0["angle"]["rotate_block_by_deg"]) == (69, -150)
    rotate = next(t for t in env.tools() if t.__name__ == "rotate_block")
    h2 = json.loads(rotate(-150))
    assert (h2["position"]["error_px"], h2["angle"]["error_deg"]) == (114, 102)
    assert len(env.frames) == 1 + 48       # six gotos of 8 control steps


@pytest.mark.parametrize("variant", ["base", "structured", "rotate-below", "memory", "keep-out", "stop"])
def test_every_variant_runs(variant, tmp_path):
    from agentic_policies.pusht import PushT
    r = PushT(seed=0, variant=variant, memory_file=tmp_path / "memory.json").run(make_model("mock"), log=lambda s: None)
    assert r.episode.ended
    if variant == "stop":
        assert r.episode.stopped and "-27 px" in r.report
    else:
        assert r.coverage > 0.9


def test_bad_tool_call_is_an_observation():
    policy = AgenticPolicy(make_model("mock"), "", tools=[], log=None)
    assert policy.execute("not json").startswith("Error: ")


def test_arm_episode_with_the_mock():
    pytest.importorskip("mujoco")
    from agentic_policies.arm import run_arm
    out = run_arm("put the red cube on the green cube", method="memo", model="mock", log=lambda s: None)
    assert "on(red cube, green cube)" in out["relations"]
