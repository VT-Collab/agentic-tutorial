from .agentic import Agentic
from .scripted import Scripted

POLICIES = {p.name: p for p in (Agentic, Scripted)}     # scripted: a fixed pick-and-place, for tests
