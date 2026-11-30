"""The agentic loop of the paper:  a_k ~ pi(. | tau, rho, h_k),  o_{k+1} = Exec_T(a_k),  h_{k+1} = (h_k, a_k, o_{k+1}).

    policy = AgenticPolicy(model, prompt=rho, tools=[push_block, rotate_block, done])
    episode = policy.run(task, first_observation)

Hooks for the runtime choices of the paper's challenges: `retrieve(o)` returns long-term memory to read with
the latest observation (Section 4), `warn()` returns a warning to read with it (Section 5), and a tool whose
result starts with "Stopped: " ends the episode like an accepted done.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

DONE = "Task complete."
STOPPED = "Stopped: "


@dataclass
class Episode:
    context: list[str] = field(default_factory=list)   # h = [o_0, a_0, o_1, a_1, ...]
    ended: bool = False          # the model ended it (done accepted, or stop)
    stopped: bool = False

    @property
    def decisions(self) -> int:
        return len(self.context) // 2


class AgenticPolicy:
    def __init__(self, model, prompt: str, tools: list[Callable], budget: int = 25, window: str = "latest",
                 sampling: dict | None = None, retrieve: Callable[[str], str] | None = None,
                 warn: Callable[[], str] | None = None, log: Callable[[str], None] | None = print):
        """window: "latest" gives the model only the latest observation (the paper's small model), "all" the
        whole context."""
        self.model, self.prompt, self.tools, self.budget, self.window = model, prompt, list(tools), budget, window
        self.sampling = sampling or {}
        self.retrieve, self.warn, self.log = retrieve, warn, log or (lambda s: None)

    def pi(self, task: str, h: list[str]) -> str:
        """Sample an action. The task and the prompt form the system message; the context follows as
        messages, observations in the role "user" and actions "assistant"."""
        messages = [{"role": "system", "content": f"{task}\n{self.prompt}"}]
        for i, text in enumerate(h):
            messages.append({"role": "assistant" if i % 2 else "user", "content": text})
        return self.model.chat(messages, tools=self.tools, **self.sampling)

    def execute(self, a: str, observe: Callable[[], str] = lambda: "") -> str:
        """Execute an action: one tool call, written as JSON. If it can't be executed, the observation is an
        error message."""
        try:
            call = json.loads(a[a.find("{"):a.rfind("}") + 1])
            tool = {f.__name__: f for f in self.tools}[call["name"]]
            return tool(**call["arguments"])
        except Exception as error:
            return f"Error: {error!r}. Reply with exactly one tool call. {observe()}"

    def run(self, task: str, first_observation: str, observe: Callable[[], str] = lambda: "") -> Episode:
        """One episode. `observe` is what error messages append (the paper's observe())."""
        ep = Episode([first_observation])
        h = ep.context
        self.log(f"     o: {h[0]}")
        for k in range(self.budget):
            latest = h[-1:] if self.window == "latest" else h
            prefix = "\n".join(p for p in ((self.retrieve(h[-1]) if self.retrieve else ""),
                                           (self.warn() if self.warn else "")) if p)
            if prefix:
                latest = latest[:-1] + [f"{prefix}\n{latest[-1]}"]
                self.log(f"[{k:02d}] read: {prefix}")
            a = self.pi(task, latest)
            o = self.execute(a, observe)
            h += [a, o]
            self.log(f"[{k:02d}] a: {' '.join(a.split())}\n     o: {o}")
            if o == DONE or o.startswith(STOPPED):
                ep.ended, ep.stopped = True, o.startswith(STOPPED)
                break
        self.log("Ended by the model." if ep.ended else "The budget ran out.")
        return ep
