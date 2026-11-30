"""Tiny task parser shared by the scripted policy and the mock LLM."""

import re


def mentions(text: str, objects: list[str]) -> list[str]:
    """Objects mentioned in text, in order. Accepts a distinctive word ("red") for "red cube"."""
    t = text.lower()
    hits = []
    for name in objects:
        i = t.find(name)
        if i < 0:
            for word in name.split():
                if sum(word in o.split() for o in objects) == 1:
                    m = re.search(rf"\b{re.escape(word)}\b", t)
                    if m:
                        i = m.start()
                        break
        if i >= 0:
            hits.append((i, name))
    return [n for _, n in sorted(hits)]


def pick_place_pairs(text: str, objects: list[str]) -> list[tuple[str, str]]:
    """'put the red cube on the blue cube' -> [(red cube, blue cube)]. Chains pair consecutively."""
    names = mentions(text, objects)
    if len(names) < 2:
        return []
    if re.search(r"\bstack\b", text.lower()) and len(names) > 2:
        # "stack red, green, blue": first goes on top
        return [(names[i], names[i + 1]) for i in range(len(names) - 2, -1, -1)]
    pairs = []
    for i in range(0, len(names) - 1, 2):
        pairs.append((names[i], names[i + 1]))
    return pairs
