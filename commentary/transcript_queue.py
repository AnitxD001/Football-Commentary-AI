"""
Module 12 - Transcript Queue
Generated commentary lines wait here briefly. A higher-priority line that
arrives while one is queued replaces it, so the system never lags behind
play with a stale reaction.
"""

import time
from dataclasses import dataclass


@dataclass
class QueuedLine:
    text: str
    priority: int
    created_at: float
    ttl: float = 4.0  # seconds before a queued (unspoken) line expires


class TranscriptQueue:
    def __init__(self):
        self._current: QueuedLine | None = None

    def offer(self, text, priority):
        now = time.time()
        if self._current is None or priority >= self._current.priority or \
           now - self._current.created_at > self._current.ttl:
            self._current = QueuedLine(text, priority, now)
            return True
        return False

    def pop(self):
        """Return and clear the current line (it's been 'spoken')."""
        line = self._current
        self._current = None
        return line
