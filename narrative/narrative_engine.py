"""
Modules 7 & 8 - Tactical Intelligence + Narrative Engine (combined for v1)

Looks at a rolling window of recent events + match state to produce
higher-level narrative context that gets fed into the commentary prompt,
e.g. "Team A are dominating possession and building momentum" instead of
narrating every single pass in isolation.
"""

from collections import deque, defaultdict


class NarrativeEngine:
    def __init__(self, window_size=25):
        self.window = deque(maxlen=window_size)

    def observe(self, event):
        self.window.append(event)

    def context(self, match_state):
        """Return a short natural-language narrative context string."""
        if not self.window:
            return "Early in the passage of play, nothing established yet."

        team_counts = defaultdict(int)
        shot_counts = defaultdict(int)
        for e in self.window:
            if e.team:
                team_counts[e.team] += 1
            if e.event_type in ("Shot", "Shot on Target") and e.team:
                shot_counts[e.team] += 1

        dominant = max(team_counts, key=team_counts.get) if team_counts else None
        poss = match_state.possession_pct()

        bits = []
        if dominant and team_counts[dominant] >= 6:
            bits.append(f"{dominant} are dominating the recent passages of play "
                        f"({poss.get(dominant, 50)}% possession).")
        if sum(shot_counts.values()) >= 2:
            leader = max(shot_counts, key=shot_counts.get)
            bits.append(f"{leader} have been the more direct side, testing the box repeatedly.")

        recent_types = [e.event_type for e in list(self.window)[-6:]]
        if recent_types.count("Dangerous Attack") >= 2:
            bits.append("There's a real sense of momentum building right now.")
        if not bits:
            bits.append("Play is fairly even, both sides probing for an opening.")

        return " ".join(bits)
