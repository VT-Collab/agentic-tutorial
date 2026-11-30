"""Models: the decision maker pi of an agentic policy. Every model answers chat(messages, tools) with text;
tool calls come back inside it as <tool_call>{"name": ..., "arguments": ...}</tool_call>, the format the
paper's runtime reads, whatever the model's own API returns.

    make_model("hf:MultiverseComputingCAI/LittleLamb-ToolCalling")   transformers on this machine (the paper's)
    make_model("ollama:qwen3:8b")          Ollama (OLLAMA_HOST, default localhost:11434); cloud models after `ollama signin`
    make_model("openrouter:openai/gpt-oss-120b")   OpenRouter, with OPENROUTER_API_KEY
    make_model("openai:<model>")           any OpenAI-compatible server: OPENAI_BASE_URL, OPENAI_API_KEY
    make_model("mock")                     no model: a few if-statements that answer Push-T like a model would
"""

from __future__ import annotations

import json
import os
import re

from .tools import tool_schema

PAPER_MODEL = "MultiverseComputingCAI/LittleLamb-ToolCalling"


def tool_call_text(name: str, arguments: dict) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


class Model:
    name = "model"

    def chat(self, messages: list[dict], tools=None, on_delta=None, **sampling) -> str:
        raise NotImplementedError

    def seed(self, n: int) -> None:
        """Fix the sampling, where the model allows it."""


class Transformers(Model):
    """A Hugging Face model on this machine, run like the paper's pi (transformers' chat template)."""

    def __init__(self, repo: str = PAPER_MODEL, device: str | None = None, dtype: str = "float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.name = torch, f"hf:{repo}"
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=getattr(torch, dtype))
        self.model = model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def seed(self, n: int) -> None:
        self.torch.manual_seed(n)

    def chat(self, messages, tools=None, on_delta=None, max_tokens=64, temperature=0.7, top_p=0.8, top_k=None,
             enable_thinking=False, **_):
        x = self.tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True,
            enable_thinking=enable_thinking, return_dict=True, return_tensors="pt")
        x = x.to(self.model.device)
        kw = {"max_new_tokens": max_tokens, "do_sample": temperature > 0}
        if temperature > 0:
            kw.update(temperature=temperature, top_p=top_p, **({"top_k": top_k} if top_k else {}))
        y = self.model.generate(**x, **kw)
        reply = y[0, x["input_ids"].shape[1]:]    # drop the echoed input
        return self.tokenizer.decode(reply, skip_special_tokens=True).strip()


class OpenAICompatible(Model):
    """Any OpenAI-compatible chat endpoint: Ollama, OpenRouter, vLLM, llama-server, OpenAI."""

    def __init__(self, model: str, base_url: str, api_key: str = "none", name: str | None = None, headers=None):
        from openai import OpenAI
        self.model, self.name, self._seed = model, name or model, None
        self.client = OpenAI(base_url=base_url, api_key=api_key, default_headers=headers, max_retries=4)

    def seed(self, n: int) -> None:
        self._seed = n

    def chat(self, messages, tools=None, on_delta=None, max_tokens=None, temperature=None, top_p=None,
             enable_thinking=None, **_):
        kw = {k: v for k, v in dict(max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=self._seed).items()
              if v is not None}
        if tools:
            kw["tools"] = [tool_schema(t) if callable(t) else t for t in tools]
        r = self.client.chat.completions.create(model=self.model, messages=messages, **kw)
        msg = r.choices[0].message
        extra = msg.model_extra or {}
        reasoning = getattr(msg, "reasoning", None) or extra.get("reasoning") or extra.get("reasoning_content")
        if reasoning and on_delta:
            on_delta("thinking", reasoning)
        text = msg.content or ""
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except ValueError:
                args = tc.function.arguments
            text += "\n" + tool_call_text(tc.function.name, args)
        if on_delta and text:
            on_delta("text", text)
        return text.strip()


class Mock(Model):
    """Not a model: a few if-statements that answer Push-T the way a model might, so everything runs offline."""

    name = "mock"

    def chat(self, messages, tools=None, on_delta=None, **_):
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        names = [t.__name__ if callable(t) else t["function"]["name"] for t in tools or []]
        if not names:                       # a report: repeat the facts, the last line of the message
            return user.strip().split("\n")[-1]
        i = user.rfind('{"position"')
        try:
            o = json.loads(user[i:]) if i >= 0 else {}
            if "stop" in names and "Call stop" in user:
                return tool_call_text("stop", {"reason": "The block is inside the keep-out region."})
            if o["angle"]["within_tolerance"] and o["position"]["within_tolerance"]:
                return tool_call_text("done", {})
            if "move_block_to_goal" in names:
                return tool_call_text("move_block_to_goal", {})
            if not o["angle"]["within_tolerance"]:
                return tool_call_text("rotate_block", {"deg": o["angle"]["rotate_block_by_deg"]})
            return tool_call_text("push_block", o["position"]["move_block_by"])
        except (KeyError, TypeError, ValueError):
            return tool_call_text("done", {})


def make_model(spec: str = "mock", **kw) -> Model:
    """spec: mock | hf:<repo> | ollama:<name> | openrouter:<id> | openai:<model>"""
    kind, _, rest = spec.partition(":")
    if spec == "mock":
        return Mock()
    if kind == "hf":
        return Transformers(rest or PAPER_MODEL, **kw)
    if kind == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        host = host if re.match(r"https?://", host) else f"http://{host}"
        return OpenAICompatible(rest, f"{host.rstrip('/')}/v1", name=spec)
    if kind == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("Set OPENROUTER_API_KEY (openrouter.ai/settings/keys) to use OpenRouter models.")
        return OpenAICompatible(rest, "https://openrouter.ai/api/v1", key, name=spec,
                                headers={"X-Title": "Agentic Policies"})
    if kind == "openai":
        return OpenAICompatible(rest, os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                                os.environ.get("OPENAI_API_KEY", "none"), name=spec)
    raise ValueError(f"unknown model {spec!r}: use mock, hf:<repo>, ollama:<name>, openrouter:<id> or openai:<model>")
