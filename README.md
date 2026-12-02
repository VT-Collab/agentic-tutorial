# Agentic policies

Code for [Agentic Policies: A Tutorial](https://collab.me.vt.edu/agentic-tutorial/).

**`agentic_policy.py`**: Steps 1 to 6 on Push-T, the paper's code in one script. Start here.

```bash
pip install gym-pusht==0.1.8 imageio==2.38.2 torch==2.15.0 transformers==5.23.0    # Python 3.12
python agentic_policy.py
```

The top of the script says how to use another model.

**`code/`**: the `agentic-policies` package: the same loop for your own tasks, every variant in the paper, and the
agentic policy on robots in MuJoCo (the site's showcase). See `code/README.md`.

Also here: `site/frontend/` (the website), `docs/` (the built site, served at https://collab.me.vt.edu/agentic-tutorial/),
`robots/` (code that runs next to the real robots). Plan and status: `ROADMAP.md`.
