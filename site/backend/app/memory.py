"""Skillbook retrieval without embeddings.

MEMO scores memories with a "double similarity": lambda_action * sim(actions) + lambda_context * sim(context).
Here both parts come from word lists instead of MiniLM, so lookup is instant on a CPU:
- actions: verbs mapped to a canonical action ("grab" -> pick, "stack" -> place)
- context: the remaining content words (object names, colors, shapes, places)
"""

from __future__ import annotations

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
    return LAMBDA_ACTION * action + LAMBDA_CONTEXT * context


def retrieve(book: list[dict], query: str, k: int = 3, min_score: float = 0.5, kinds: tuple[str, ...] | None = None):
    """Best-matching entries, human feedback first on ties (MEMO: corrections take priority)."""
    rank = {"feedback": 0, "lesson": 1, "skill": 2}
    scored = [(similarity(query, e["key"]), e) for e in book if kinds is None or e.get("kind", "feedback") in kinds]
    scored = [(s, e) for s, e in scored if s >= min_score]
    scored.sort(key=lambda t: (-t[0], rank.get(t[1].get("kind", "feedback"), 3)))
    return [e for _, e in scored[:k]]
