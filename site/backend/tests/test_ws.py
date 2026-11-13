from fastapi.testclient import TestClient

from app.main import app


def test_session_runs_scripted_episode():
    c = TestClient(app)
    assert c.get("/api/config").json()["embodiments"]
    with c.websocket_connect("/ws?embodiment=iiwa") as ws:
        first = ws.receive_json()
        assert first["type"] == "scene" and first["embodiment"] == "iiwa"
        ws.send_json({"type": "start", "policy": "scripted", "task": "put the red cube on the green cube"})
        kinds = set()
        for _ in range(5000):
            m = ws.receive_json()
            kinds.add(m["type"])
            if m["type"] == "status" and m["state"] == "done":
                break
        assert {"frame", "status"} <= kinds
