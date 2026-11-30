"""A MuJoCo Panda at a table with MEMO, DROC, TrajGen and a scripted baseline: the site's showcase.
The same code runs in the browser (Pyodide, site/frontend/src/mj) and here (sim/host.py on mujoco)."""


def run_arm(*args, **kwargs):
    """See run.run_arm."""
    from .run import run_arm
    return run_arm(*args, **kwargs)
