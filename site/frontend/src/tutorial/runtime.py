"""Browser plumbing for the tutorial: what the paper's code gets from pip, so its code runs here unchanged.

- torch and transformers: stand-ins for the calls the paper makes (the tokenizer's chat template, the model's
  generate and decode, torch.manual_seed). They send the conversation to the model picked in the page's menu.
- generate(): one call to that model; it waits for the reply, like model.generate does.
- tool_schema(): what the tokenizer does with a tool, turning its signature and docstring into JSON.
- show_episode(): the page's stand-in for writing a GIF.
- STAND_IN: a few if-statements that answer like a model, for browsers that can't run one.
- gymnasium, gym_pusht and imageio: as much of them as the paper's code uses.
"""

import builtins
import inspect
import json
import pathlib
import re
import sys
import time
import types
import typing

import js
from pusht import PushTEnv

__all__ = ["generate", "manual_seed", "tool_schema", "show_episode", "STAND_IN"]
STAND_IN = "stand-in"
_seed = None
_TYPES = {float: "number", int: "integer", str: "string", bool: "boolean"}


def tool_schema(fn) -> dict:
    """A tool's description as the model reads it, built like transformers' get_json_schema: the docstring
    before "Args:" is the description, each documented argument gets its type and description."""
    doc = inspect.getdoc(fn) or ""
    m = re.search(r"\n\s*Args:\s*\n", doc)
    description = (doc[:m.start()] if m else doc).strip()
    args = {}
    if m:
        for name, text in re.findall(r"^\s*(\w+)\s*:\s*(.*?)(?=^\s*\w+\s*:|\Z)", doc[m.end():], re.M | re.S):
            args[name] = re.sub(r"\s*\n+\s*", " ", text.strip())
    hints = typing.get_type_hints(fn)
    properties, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        properties[name] = {"type": _TYPES.get(hints.get(name), "string")}
        if name in args:
            properties[name]["description"] = args[name]
        if p.default is inspect.Parameter.empty:
            required.append(name)
    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {"type": "function", "function": {"name": fn.__name__, "description": description, "parameters": parameters}}


def render_tools(system, schemas) -> str:
    """The system message with tool descriptions, exactly as Qwen3's chat template (and LittleLamb's) writes it."""
    head = system + "\n\n" if system else ""
    sigs = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in schemas)
    return (head + "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>" + sigs +
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
            "<args-json-object>}\n</tool_call>")


def manual_seed(n):
    """Restart the model's sampling from seed n at its next reply. Seeded runs repeat on this page, but the
    browser's random numbers are not torch's, so they differ from the paper's runs."""
    global _seed
    _seed = int(n)


class ModelError(Exception):
    """The page's model did not answer (it could not load, or failed). The cell shows the message alone."""


class PageError(Exception):
    """Something the page can't do (read from a keyboard). The cell shows the message alone."""


def _no_input(prompt=""):
    raise PageError("input() can't be used here: this page has no keyboard input. Set the value in the code instead.")


builtins.input = _no_input


# Pyodide's time.sleep blocks the worker in one call, where the Stop button's interrupt can't reach it: it sleeps
# in short slices instead, and Stop ends it.
def _sleep(seconds, _sleep=time.sleep):
    if seconds < 0:
        raise ValueError("sleep length must be non-negative")
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        if js.checkStop():
            raise KeyboardInterrupt("stopped")
        _sleep(min(left, 0.05))


time.sleep = _sleep


def start_again():
    """Run by the page before a "Start again" cell: Section 5's memory (memory.json) starts empty, as in a new
    script, so an entry removed from the feedback is gone."""
    pathlib.Path("memory.json").unlink(missing_ok=True)


def generate(model, messages, tools=None, enable_thinking=False, max_new_tokens=64, temperature=0.7,
             top_p=0.8, top_k=20):
    """One model call. Tools are Python functions; their descriptions join the system message."""
    global _seed
    if js.checkStop():
        raise KeyboardInterrupt("stopped")
    if tools:
        messages = [dict(m) for m in messages]
        schemas = [tool_schema(t) for t in tools]
        if messages[0]["role"] == "system":
            messages[0]["content"] = render_tools(messages[0]["content"], schemas)
        else:
            messages.insert(0, {"role": "system", "content": render_tools("", schemas)})
    last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    if model == STAND_IN:
        reply = _stand_in(last, [t.__name__ for t in tools or []])
    else:
        seed, _seed = _seed, None
        try:
            reply = str(js.llmSync(json.dumps({
                "model": model, "messages": messages, "enable_thinking": enable_thinking,
                "max_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p, "top_k": top_k,
                "seed": seed})))
        except Exception as error:
            if js.checkStop():              # Stop while the model loaded or answered
                raise KeyboardInterrupt("stopped") from None
            raise ModelError(str(error).removeprefix("Error: ")) from None
    if js.checkStop():                      # a reply that arrives after Stop is not acted on
        raise KeyboardInterrupt("stopped")
    js.postMessage(json.dumps({"type": "decision", "observation": last, "reply": reply}))
    return reply


def show_episode(name, frames):
    """Keep an episode on the page under name, to replay it next to the others."""
    js.postMessage(json.dumps({"type": "episode", "name": name, "frames": frames}))


# torch and transformers, as far as the paper's code uses them. The tokenizer keeps the conversation instead of
# token ids, and the model's output is the reply text; the paper's slicing and decode() give that text back.
class _Prompt:
    def __init__(self, messages, tools, enable_thinking):
        self.messages, self.tools, self.enable_thinking = messages, tools, enable_thinking
        self.shape = (1, 0)


class _Encoding(dict):
    def to(self, device):
        return self


class _Reply:
    def __init__(self, text):
        self.text = text

    def __getitem__(self, index):          # y[0, n:]: the new tokens, here the whole reply
        return self


class _Tokenizer:
    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, enable_thinking=True, **kwargs):
        return _Encoding(input_ids=_Prompt(messages, tools, enable_thinking))

    def decode(self, tokens, skip_special_tokens=False):
        return tokens.text


class _Model:
    device = "cpu"

    def to(self, device):
        self.device = device
        return self

    def generate(self, input_ids, max_new_tokens=64, do_sample=True, temperature=0.7, top_p=0.8, top_k=20, **kwargs):
        p = input_ids
        return _Reply(generate(str(js.currentModel), p.messages, tools=p.tools, enable_thinking=p.enable_thinking,
                               max_new_tokens=max_new_tokens, temperature=temperature if do_sample else 0.0,
                               top_p=top_p, top_k=top_k))


torch = types.ModuleType("torch")
torch.float32, torch.float16, torch.bfloat16 = "float32", "float16", "bfloat16"
torch.manual_seed = manual_seed
torch.cuda = types.SimpleNamespace(is_available=lambda: False)
transformers = types.ModuleType("transformers")
transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name, **kwargs: _Tokenizer())
transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda name, **kwargs: _Model())
transformers.utils = types.ModuleType("transformers.utils")
transformers.utils.get_json_schema = tool_schema
sys.modules.update({"torch": torch, "transformers": transformers, "transformers.utils": transformers.utils})

# gym.make("gym_pusht/PushT-v0") and imageio.mimsave(name, frames, ...), as the paper calls them
gymnasium = types.ModuleType("gymnasium")
gymnasium.make = lambda name, **kwargs: PushTEnv(**kwargs)
imageio = types.ModuleType("imageio")
imageio.mimsave = lambda name, frames, **kwargs: show_episode(name, frames)
sys.modules.update(gymnasium=gymnasium, gym_pusht=types.ModuleType("gym_pusht"), imageio=imageio)


def _last_json(text):
    i = text.find("{")
    try:
        return json.JSONDecoder().raw_decode(text[i:])[0] if i >= 0 else {}
    except ValueError:
        return {}


def _stand_in(user, tools):
    """Not a model: a few if-statements that answer the way a model might, so the page runs without one."""
    if not tools:                       # the report: repeat the facts, the last line of the message
        return user.strip().split("\n")[-1]
    obs = _last_json(user)
    try:
        if "stop" in tools and "Call stop" in user:
            call = {"name": "stop", "arguments": {"reason": "The block is inside the keep-out region."}}
        elif obs["angle"]["within_tolerance"] and obs["position"]["within_tolerance"]:
            call = {"name": "done", "arguments": {}}
        elif "move_block_to_goal" in tools:
            call = {"name": "move_block_to_goal", "arguments": {}}
        elif not obs["angle"]["within_tolerance"]:
            call = {"name": "rotate_block", "arguments": {"deg": obs["angle"]["rotate_block_by_deg"]}}
        else:
            call = {"name": "push_block", "arguments": obs["position"]["move_block_by"]}
    except (KeyError, TypeError):
        call = {"name": "done", "arguments": {}}
    return "<tool_call>\n" + json.dumps(call) + "\n</tool_call>"
