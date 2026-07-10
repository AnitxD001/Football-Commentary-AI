"""
Module 11 - Commentary Memory
Keeps the last N lines + recently used phrases/players so the generator
can be told explicitly what to avoid repeating.
"""

from collections import deque


class CommentaryMemory:
    def __init__(self, size=20):
        self.lines = deque(maxlen=size)
        self.recent_players = deque(maxlen=8)

    def add(self, line, player_track_id=None):
        self.lines.append(line)
        if player_track_id is not None:
            self.recent_players.append(player_track_id)

    def recent_text(self, n=5):
        return list(self.lines)[-n:]

    def already_said_recently(self, candidate_line, threshold=0.8):
        """Crude repetition guard: reject near-duplicate lines."""
        cand_words = set(candidate_line.lower().split())
        for line in self.lines:
            words = set(line.lower().split())
            if not words:
                continue
            overlap = len(cand_words & words) / max(1, len(cand_words | words))
            if overlap >= threshold:
                return True
        return False
