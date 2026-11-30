"""agentic-policies pusht | arm: the paper's Push-T example and the site's MuJoCo showcase, on this machine."""

from __future__ import annotations

import argparse

MODELS = "mock, hf:<repo> (transformers), ollama:<name>, openrouter:<id> (OPENROUTER_API_KEY), openai:<model> (OPENAI_BASE_URL)"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="agentic-policies", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("pusht", help="the paper's Push-T example (gym-pusht)")
    t.add_argument("--model", default="hf:MultiverseComputingCAI/LittleLamb-ToolCalling", help=MODELS)
    t.add_argument("--variant", default="base",
                   help="base, structured, rotate-below, memory, keep-out or stop (see agentic_policies/pusht.py)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--budget", type=int, default=25, help="model decisions per episode")
    t.add_argument("--gif", help="save the episode as a GIF")

    a = sub.add_parser("arm", help="the site's showcase: an agentic policy on robots in MuJoCo")
    a.add_argument("tasks", nargs="*", default=["put the red cube on the green cube"],
                   help="one or more tasks, run in one session (skills saved in one are tools in the next)")
    a.add_argument("--model", default="mock", help=MODELS)
    a.add_argument("--robot", default="panda", help="panda, piper, yam, aloha or g1; in the kitchen tidybot or g1")
    a.add_argument("--scene", default="cubes", help="cubes, sort or kitchen")
    a.add_argument("--skills", action="store_true", help="let the model save skills")
    a.add_argument("--viewer", action="store_true", help="watch in MuJoCo's viewer")
    a.add_argument("--interactive", action="store_true", help="type corrections and answers")

    args = p.parse_args(argv)
    if args.cmd == "pusht":
        from .models import make_model
        from .pusht import PushT
        PushT(seed=args.seed, variant=args.variant).run(make_model(args.model), budget=args.budget, gif=args.gif)
    else:
        from .arm import run_arm
        run_arm(args.tasks, model=args.model, robot=args.robot, scene=args.scene, skills=args.skills, viewer=args.viewer,
                interactive=args.interactive)


if __name__ == "__main__":
    main()
