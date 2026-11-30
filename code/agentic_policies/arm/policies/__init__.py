from .droc import Droc
from .memo import Memo
from .scripted import Scripted
from .trajgen import TrajGen

POLICIES = {p.name: p for p in (Memo, Droc, TrajGen, Scripted)}

# listed in the UI as "coming soon" until implemented
PLANNED: dict[str, tuple[str, str]] = {}
