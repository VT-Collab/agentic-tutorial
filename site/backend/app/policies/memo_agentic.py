"""MEMO-agentic: MEMO run by opencode. opencode is the actor; it drives the robot through the
MCP tools in agentic/tools.py and keeps its own files (skills, notes) in a per-session workspace.
Checkpoints, review, rollback and the skillbook stay in the harness.

Per visitor session:
  <session>/workspace   opencode's project dir; read/write/edit/list/glob/grep allowed only here
  <session>/home        HOME + opencode config/data; outside the workspace, so the model can't read it
opencode's model calls go through agentic/proxy.py to the visitor's browser, which runs the model they picked.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time

from ..agentic.mcp import MCPServer
from ..agentic.mock_openai import MockOpenAI
from ..agentic.proxy import LLMProxy
from ..agentic.tools import RobotTools
from ..errors import Interrupted, Stopped
from .base import Context, Policy

OPENCODE = os.environ.get("OPENCODE_BIN", "opencode")
AGENT_PROMPT = """You control a robot through the `robot_*` tools. The user's message is the task.
Call `robot_start_task` with it first and follow the workflow it returns. Use the todo list for your subtask plan.

Your working directory persists across this visitor's tasks. Build up your own toolbox there:
- `skills/<name>.py`: reusable robot skills as Python functions using `robot` (plus `math`, `np`), each with a
  one-line docstring. They are loaded into the `execute` namespace automatically, so you can call them directly.
- `notes.md`: short lessons worth keeping.
Read what is already there before writing new code. Only files inside the working directory are accessible.

When `robot_task_done` closes the episode, reply with one line and stop."""
FILE_TOOLS = ["read", "write", "edit", "list", "glob", "grep", "todowrite", "todoread", "apply_patch", "patch", "multiedit"]
OFF_TOOLS = ["bash", "webfetch", "websearch", "codesearch", "task", "skill", "lsp",
             "batch"]


def session_dirs(memory: dict) -> tuple[str, str]:
    """(workspace, home) for this visitor, created on first use, removed by cleanup_session."""
    if "agent_root" not in memory:
        root = tempfile.mkdtemp(prefix="agent-")
        os.makedirs(f"{root}/workspace/skills")
        os.makedirs(f"{root}/home")
        memory["agent_root"] = root
    root = memory["agent_root"]
    return f"{root}/workspace", f"{root}/home"


def cleanup_session(memory: dict) -> None:
    root = memory.pop("agent_root", None)
    if root:
        shutil.rmtree(root, ignore_errors=True)


class MemoAgentic(Policy):
    name = "memo_agentic"
    label = "MEMO-agentic"
    differs = (
        "New method from the tutorial: MEMO's loop, with opencode as the actor.",
        "The model can write its own skill files in a per-session folder.",
    )
    blurb = ("MEMO run by opencode: the model uses robot tools to plan, rehearse, act, verify and ask for "
             "review, and keeps its own skill files. Corrections roll back the subtask and are remembered.")
    max_minutes = 20
    heavy = True

    def run(self, task, ctx: Context):
        if not shutil.which(OPENCODE):
            ctx.log("error", "opencode is not installed in this image.")
            return
        workspace, home = session_dirs(ctx.memory)
        # config the model may have written into its workspace would be loaded as opencode config / plugins
        for name in ("opencode.json", "opencode.jsonc", ".opencode"):
            p = os.path.join(workspace, name)
            shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else (os.path.exists(p) and os.remove(p))
        mocked = ctx.llm.name.startswith("mock")
        if not mocked and not ctx.llm.tools:
            ctx.log("error", f"MEMO-agentic needs a model that can call tools, and {ctx.llm.name} can't here. "
                             "Sign in with OpenRouter or use your local Ollama.")
            return
        tools = RobotTools(ctx, None, workspace=workspace)
        server = MCPServer(tools.schemas())
        llm_server = MockOpenAI() if mocked else LLMProxy(ctx.llm.bridge, ctx.llm.name, ctx.emit, ctx.stream_start)
        config = self._write_config(home, ctx, server.url, llm_server.url)
        proc = None
        try:
            debug = ["--print-logs", "--log-level", "DEBUG"] if os.environ.get("OPENCODE_DEBUG") else []
            proc = subprocess.Popen(
                [OPENCODE, "run", "--dir", workspace, "--format", "json", "--pure", *debug, "--title", "robot",
                 "--agent", "robot", "--model", f"llm/{_alias(ctx)}", task],
                cwd=workspace, env=self._env(workspace, home, config), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, preexec_fn=_lift_memory_limit)
            events: queue.Queue = queue.Queue()
            threading.Thread(target=lambda: [events.put(l) for l in proc.stdout], daemon=True).start()
            errors: list[str] = []
            threading.Thread(target=lambda: [errors.append(l) for l in proc.stderr], daemon=True).start()
            self._loop(ctx, tools, server, proc, events, show_text=mocked)
            if proc.returncode not in (0, None) and not tools.done:
                ctx.log("error", f"opencode exited with {proc.returncode}: {''.join(errors[-20:])[-1500:]}")
                if debug:
                    print("".join(errors[-80:]), flush=True)
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            server.close()
            llm_server.close()

    def _loop(self, ctx: Context, tools: RobotTools, server: MCPServer, proc, events: queue.Queue, show_text: bool):
        deadline = time.monotonic() + self.max_minutes * 60
        ctx.status("thinking")
        while True:
            try:
                ctx.world.on_step()      # surfaces stop / interrupt while the model is thinking
            except Interrupted:
                ctx.world.hold()
                ctx.human.notes.append(ctx.human.ask("Paused. What should the agent do differently?"))
            while not events.empty():
                self._show(ctx, events.get(), show_text)
            try:
                call = server.calls.get(timeout=0.05)
            except queue.Empty:
                if proc.poll() is not None and events.empty():
                    return
                if time.monotonic() > deadline:
                    ctx.log("error", f"Stopped after {self.max_minutes} minutes.")
                    return
                continue
            try:
                text, images = tools.call(call.name, call.args)
            except Stopped:
                call.reply("ERROR: the episode was cancelled.")
                raise
            except Exception as e:  # keep serving; the model sees the error
                text, images = f"ERROR: {type(e).__name__}: {e}", []
            call.reply(text, images)
            ctx.status("thinking")

    @staticmethod
    def _show(ctx: Context, line: str, show_text: bool):
        """opencode's own events: the plan (todo list), file edits, errors. Model text arrives live via the proxy."""
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return
        part = ev.get("part") or {}
        kind = ev.get("type")
        if kind == "tool_use":
            tool, state = part.get("tool", ""), part.get("state") or {}
            args = state.get("input") or {}
            if tool == "todowrite":
                ctx.emit({"type": "plan", "items": [{"text": t.get("content", ""), "status": t.get("status", "pending")}
                                                    for t in args.get("todos") or []]})
            elif tool in ("write", "edit") and state.get("status") == "completed":
                path = os.path.basename(os.path.dirname(args.get("filePath", ""))) + "/" + os.path.basename(args.get("filePath", ""))
                body = args.get("content") or args.get("newString") or ""
                ctx.emit({"type": "log", "role": "file", "text": f"{'wrote' if tool == 'write' else 'edited'} {path.lstrip('/')}\n{body[:1500]}"})
            elif tool in ("read", "list", "glob", "grep"):
                target = args.get("filePath") or args.get("path") or args.get("pattern") or ""
                ctx.log("tool", f"{tool} {os.path.basename(str(target)) or '.'}")
            if state.get("status") == "error":
                ctx.log("error", f"{tool}: {str(state.get('error', ''))[:300]}")
        elif kind == "text" and show_text and part.get("text", "").strip():
            ctx.log("llm", part["text"].strip())
        elif kind == "error":
            ctx.log("error", json.dumps(ev.get("error", ev))[:800])

    @staticmethod
    def _write_config(home: str, ctx: Context, mcp_url: str, llm_url: str) -> str:
        model = _alias(ctx)
        caps = {"attachment": True, "modalities": {"input": ["text", "image"], "output": ["text"]}} if ctx.llm.vision else {}
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "autoupdate": False,
            "share": "disabled",
            "provider": {"llm": {
                "npm": "@ai-sdk/openai-compatible", "name": "LLM",
                "options": {"baseURL": llm_url, "apiKey": "local-proxy", "timeout": 1_800_000},
                "models": {model: {"name": model, "tool_call": True, "limit": {"context": 131072, "output": 16384}, **caps}},
            }},
            "model": f"llm/{model}",
            "mcp": {"robot": {"type": "remote", "url": mcp_url, "enabled": True, "oauth": False, "timeout": 900_000}},
            "agent": {"robot": {"mode": "primary", "prompt": AGENT_PROMPT,
                                "tools": {**{t: True for t in FILE_TOOLS}, **{t: False for t in OFF_TOOLS}}}},
            "permission": {"edit": "allow", "bash": "deny", "webfetch": "deny", "external_directory": "deny"},
        }
        path = os.path.join(home, "opencode.json")
        with open(path, "w") as f:
            json.dump(cfg, f, indent=1)
        return path

    @staticmethod
    def _env(workspace: str, home: str, config: str) -> dict:
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
        # opencode takes its project directory from $PWD, not the process cwd
        env.update(PWD=workspace, HOME=home, OPENCODE_CONFIG=config,
                   XDG_DATA_HOME=f"{home}/.data", XDG_CONFIG_HOME=f"{home}/.config",
                   XDG_CACHE_HOME=f"{home}/.cache", XDG_STATE_HOME=f"{home}/.state",
                   OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_DISABLE_LSP_DOWNLOAD="1", OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
                   OPENCODE_DISABLE_MODELS_FETCH="1")
        return env


def _alias(ctx: Context) -> str:
    """opencode's name for the model: page model names have '/' and ':', which opencode would misread."""
    return ctx.llm.name if ctx.llm.name.startswith("mock") else "browser"


def _lift_memory_limit():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
