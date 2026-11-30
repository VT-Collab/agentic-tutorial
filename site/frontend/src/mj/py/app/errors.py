class Interrupted(Exception):
    """The visitor pressed stop-and-correct."""


class Stopped(Exception):
    """The episode was cancelled (reset, new task, or disconnect)."""
