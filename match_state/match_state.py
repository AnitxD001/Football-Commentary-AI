"""
Module 6 - Match State Engine
Maintains the entire match memory. Every other module reads from this state.
"""

from dataclasses import dataclass, field
from collections import deque


class MatchState:
    def __init__(self, team_names=None):
        self.team_names = team_names or ["Team A", "Team B"]
        self.score = {t: 0 for t in self.team_names}
        self.possession_frames = {t: 0 for t in self.team_names}
        self.current_possession = None
        self.cards = {t: [] for t in self.team_names}
        self.substitutions = {t: 0 for t in self.team_names}
        self.corners = {t: 0 for t in self.team_names}
        self.shots = {t: 0 for t in self.team_names}
        self.shots_on_target = {t: 0 for t in self.team_names}
        self.dangerous_attacks = {t: 0 for t in self.team_names}
        self.timeline = []
        self.recent_commentary = deque(maxlen=20)

    def possession_pct(self):
        total = sum(self.possession_frames.values())
        if total == 0:
            n = len(self.team_names) or 1
            return {t: round(100.0 / n, 1) for t in self.team_names}
        return {k: round(100.0 * v / total, 1) for k, v in self.possession_frames.items()}

    def register_possession(self, team: str):
        if team in self.possession_frames:
            self.possession_frames[team] += 1
        self.current_possession = team

    def register_event(self, event):
        self.timeline.append(event)
        team = event.team
        if event.event_type == "Goal" and team in self.score:
            self.score[team] += 1
        elif event.event_type == "Corner" and team in self.corners:
            self.corners[team] += 1
        elif event.event_type in ("Shot", "Shot on Target") and team in self.shots:
            self.shots[team] += 1
            if event.event_type == "Shot on Target":
                self.shots_on_target[team] += 1
        elif event.event_type == "Dangerous Attack" and team in self.dangerous_attacks:
            self.dangerous_attacks[team] += 1
        elif event.event_type in ("Yellow Card", "Red Card") and team in self.cards:
            self.cards[team].append(event.event_type)

    def snapshot(self, minute: int):
        return {
            "minute": minute,
            "score": dict(self.score),
            "possession": self.possession_pct(),
            "corners": dict(self.corners),
            "shots": dict(self.shots),
            "shots_on_target": dict(self.shots_on_target),
            "dangerous_attacks": dict(self.dangerous_attacks),
        }
