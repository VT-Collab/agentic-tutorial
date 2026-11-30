"""Skillbook retrieval without embeddings.

MEMO scores memories with a "double similarity": lambda_action * sim(actions) + lambda_context * sim(context).
Here both parts come from word lists instead of MiniLM, so lookup is instant on a CPU:
- actions: verbs mapped to a canonical action ("grab" -> pick, "stack" -> place)
- context: the remaining content words (object names, colors, shapes, places)
"""

from __future__ import annotations

import glob
import os
import re

ACTIONS = {
    "pick": ["pick", "grab", "grasp", "take", "lift", "get", "hold", "fetch"],
    "place": ["place", "put", "stack", "set", "drop", "move", "transfer", "bring", "insert", "sort"],
    "push": ["push", "slide", "nudge", "shove"],
    "open": ["open"],
    "close": ["close", "shut"],
    "pour": ["pour", "fill", "empty"],
    "rotate": ["rotate", "turn", "spin", "flip"],
    "handover": ["hand", "handover", "pass", "relay"],
}
VERB = {w: a for a, words in ACTIONS.items() for w in words}
STOP = {"the", "a", "an", "of", "to", "and", "on", "in", "into", "onto", "with", "it", "its", "then", "at", "from",
        "up", "down", "is", "be", "that", "this", "please", "robot", "subtask", "task", "top", "for", "so", "do"}
LAMBDA_ACTION, LAMBDA_CONTEXT = 0.75, 0.25


FUNCTIONAL = re.compile(r"^(?:TEMPLATE\s+)?(\w+)\(([^)]*)\)\s*(.*)$", re.S)


def parse(text: str) -> tuple[set[str], set[str]]:
    """(actions, context words). MEMO keys look like 'PLACE(red cube, blue cube) cube bowl': the
    function name is the action, the arguments plus scene info are the context."""
    m = FUNCTIONAL.match(text.strip())
    if m:
        name = m.group(1).lower()
        actions = {VERB.get(name, name)}
        context = {w.rstrip("s") for w in re.findall(r"[a-z]+", f"{m.group(2)} {m.group(3)}".lower())
                   if w not in STOP and len(w) > 1}
        return actions, context
    words = re.findall(r"[a-z]+", text.lower())
    if words[:1] == ["general"]:      # MEMO's GENERAL entries match each other like an action
        return {"general"}, {w.rstrip("s") for w in words[1:] if w not in STOP and len(w) > 1}
    actions = {VERB[w] for w in words if w in VERB}
    context = {w.rstrip("s") for w in words if w not in VERB and w not in STOP and len(w) > 1}
    return actions, context


def similarity(query: str, key: str) -> float:
    qa, qc = parse(query)
    ka, kc = parse(key)
    action = len(qa & ka) / len(qa | ka) if qa | ka else 0.0
    context = len(qc & kc) / len(qc | kc) if qc | kc else 0.0
    if not kc and ka == {"general"}:      # a GENERAL entry with no scene words applies in any scene
        context = 1.0
    return LAMBDA_ACTION * action + LAMBDA_CONTEXT * context


def retrieve(book: list[dict], query: str, k: int = 3, min_score: float = 0.5, kinds: tuple[str, ...] | None = None):
    """Best-matching entries, human feedback first on ties (MEMO: corrections take priority)."""
    rank = {"feedback": 0, "lesson": 1, "skill": 2}
    scored = [(similarity(query, e["key"]), e) for e in book if kinds is None or e.get("kind", "feedback") in kinds]
    scored = [(s, e) for s, e in scored if s >= min_score]
    scored.sort(key=lambda t: (-t[0], rank.get(t[1].get("kind", "feedback"), 3)))
    return [e for _, e in scored[:k]]


# --- what the showcase's memory panel shows and edits ----------------------------------------
# kinds: note (a person wrote it), feedback (distilled from a correction), lesson (self-reflection),
# skill (saved code), constraint (DROC knowledge)

def notes(memory: dict) -> list[dict]:
    return [e for e in memory.get("skillbook", []) if e.get("kind") == "note"]


def view(memory: dict) -> list[dict]:
    out = [{"id": f"sb:{i}", "kind": e.get("kind", "feedback"), "key": _label(e.get("key", "")), "value": e.get("value", ""),
            "code": e.get("code")} for i, e in enumerate(memory.get("skillbook", []))]
    droc = memory.get("droc", {})
    for t, (task, entry) in enumerate(droc.get("tasks", {}).items()):
        out += [{"id": f"droc:{task}:{j}", "kind": "constraint", "key": task, "value": c}
                for j, c in enumerate(entry.get("constraints", []))]
        for k, (skill, rec) in enumerate(entry.get("skills", {}).items()):
            params = f" with {rec['variables']}" if rec.get("variables") else ""
            out.append({"id": f"drocskill:{t}:{k}", "kind": "skill", "key": skill, "value": f"DROC skill from '{task}'{params}",
                        "code": rec.get("code")})
    # skill files MEMO-agentic wrote in its workspace
    root = memory.get("agent_root")
    for path in sorted(glob.glob(f"{root}/workspace/skills/*.py")) if root else []:
        code = open(path).read()
        doc = re.search(r'"""(.+?)(?:"""|\n)', code)
        out.append({"id": f"file:{os.path.basename(path)}", "kind": "skill", "key": f"skills/{os.path.basename(path)}",
                    "value": doc.group(1).strip() if doc else "skill file written by the agent", "code": code})
    return out


def _label(key: str) -> str:
    """'TEMPLATE PLACE(a, b) cube cube' -> 'PLACE(a, b)': MEMO keys carry scene words for retrieval only."""
    m = FUNCTIONAL.match(key.strip())
    return f"{m.group(1)}({m.group(2)})" if m else key


def ids_of(memory: dict, entries: list[dict]) -> list[str]:
    book = memory.get("skillbook", [])
    return [f"sb:{i}" for i, e in enumerate(book) if any(e is x for x in entries)]


def add_note(memory: dict, text: str) -> None:
    text = text.strip()[:500]
    if text:
        memory.setdefault("skillbook", []).append({"kind": "note", "key": "GENERAL", "value": text})


def edit(memory: dict, entry_id: str, text: str | None) -> None:
    """text=None deletes the entry."""
    if entry_id.startswith("sb:"):
        book = memory.get("skillbook", [])
        i = int(entry_id[3:])
        if 0 <= i < len(book):
            if text is None:
                book.pop(i)
            else:
                book[i]["value"] = text.strip()[:500]
    elif entry_id.startswith("file:") and text is None:
        root = memory.get("agent_root")
        name = os.path.basename(entry_id[5:])
        if root and os.path.isfile(f"{root}/workspace/skills/{name}"):
            os.remove(f"{root}/workspace/skills/{name}")
    elif entry_id.startswith("drocskill:") and text is None:
        t, k = (int(v) for v in entry_id[10:].split(":"))
        tasks = list(memory.get("droc", {}).get("tasks", {}).values())
        if 0 <= t < len(tasks):
            skills = tasks[t].get("skills", {})
            if 0 <= k < len(skills):
                skills.pop(list(skills)[k])
    elif entry_id.startswith("droc:"):
        task, j = entry_id[5:].rsplit(":", 1)
        constraints = memory.get("droc", {}).get("tasks", {}).get(task, {}).get("constraints", [])
        if 0 <= int(j) < len(constraints):
            if text is None:
                constraints.pop(int(j))
            else:
                constraints[int(j)] = text.strip()[:500]
