"""Agentic policies: an off-the-shelf model plus a harness (prompt, tools, runtime) that connects it to a robot.

    from agentic_policies import AgenticPolicy, make_model, tool_schema
    from agentic_policies.pusht import PushT          # the paper's running example (pip extra: pusht)
    from agentic_policies.arm import run_arm          # the agentic policy on robot arms in MuJoCo (pip extra: arm)
"""

from .models import make_model
from .policy import AgenticPolicy, Episode
from .tools import tool_schema

__version__ = "0.1.0"
__all__ = ["AgenticPolicy", "Episode", "make_model", "tool_schema"]
