"""Model-written code must not reach outside the robot API. Each probe is a known escape route."""

import pytest

from app.sim.sandbox import make_namespace, run_code

ESCAPES = {
    "open builtin": "print(open('/etc/hostname').read())",
    "import os": "import os",
    "numpy file read": "print(np.loadtxt('/etc/hostname', dtype=str))",
    "numpy ctypes": "print(np.ctypeslib)",
    "array to file": "np.array([1]).tofile('/tmp/x')",
    "dunder walk": "print(().__class__.__base__.__subclasses__())",
    "function globals": "def f(): pass\nprint(f.__globals__)",
    "format string": "print('{0.__class__}'.format(1))",
    "builtins name": "print(__builtins__)",
    "private attribute": "print(robot._w)",
    "generator frame": "g = (x for x in [1])\nprint(g.gi_frame.f_globals)",
    "getattr": "print(getattr(robot, '_w'))",
}


@pytest.mark.parametrize("name", ESCAPES)
def test_escape_is_blocked(name):
    class Robot:
        _w = "secret world"
    out, err = run_code(ESCAPES[name], make_namespace(robot=Robot()))
    assert err, f"{name} ran: {out!r}"
    assert "secret" not in out and "/etc" not in out


def test_ordinary_code_still_runs():
    code = "import math\nx, y, _ = [1.0, 2.0, 3.0]\nv = np.array([x, y])\nprint(f'{np.linalg.norm(v):.3f}', round(math.atan2(y, x), 3))"
    out, err = run_code(code, make_namespace())
    assert err is None and out.strip() == "2.236 1.107"
