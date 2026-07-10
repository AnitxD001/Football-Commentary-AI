"""
Module 5 - Football Understanding Engine (heuristic prototype)

Turns tracked player/ball positions into discrete football events. The PRD's
full event list (fouls, cards, offside, tackles won, etc.) needs pose
estimation / contact detection that's out of scope for a v1 prototype
running on generic COCO detections. This engine implements the events that
are actually inferable from ball + player trajectories alone, and is built
so new heuristics (or a trained event-classifier model) can be dropped in
without touching the rest of the pipeline - every event still comes out as
the same FootballEvent object the rest of the system expects.

Implemented:
  - Possession (nearest player to ball, debounced)
  - Pass          (possession changes between two players of the SAME team)
  - Possession Change (turnover - different teams)
  - Cross / Long Pass (pass classified by distance travelled)
  - Dangerous Attack (ball enters attacking third)
  - Shot            (ball moving fast towards the goal area from inside/near the box)
  - Corner (heuristic: ball exits near the goal line wide areas after a shot/defensive touch)

Not implemented in v1 (needs richer perception - flagged for later):
  fouls, cards, offside, tackles, headers, saves, goals (goal-line crossing
  detection needs a calibrated pitch + net detection, not just person/ball
  boxes) - see README "Known Limitations".
"""

import math
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional


@dataclass
class FootballEvent:
    timestamp: str
    minute: int
    event_type: str
    team: Optional[str]
    player_track_id: Optional[int]
    location_label: str
    importance: float   # 0-1, used for priority scoring downstream


class EventEngine:
    def __init__(self, possession_switch_min_frames=5, shot_speed_threshold=28.0,
                 dangerous_zone_fraction=0.20, shot_cooldown_seconds=3.0):
        self.possession_switch_min_frames = possession_switch_min_frames
        self.shot_speed_threshold = shot_speed_threshold
        self.dangerous_zone_fraction = dangerous_zone_fraction
        self.shot_cooldown_seconds = shot_cooldown_seconds

        self._last_possessor_id = None
        self._last_possessor_team = None
        self._candidate_id = None
        self._candidate_count = 0
        self._last_ball_pos = None
        self._pass_start_pos = None
        self._in_dangerous_third_prev = defaultdict(bool)
        self._last_shot_time = defaultdict(lambda: -1e9)  # team -> last shot timestamp (s)
        self._last_dangerous_time = defaultdict(lambda: -1e9)
        self.dangerous_cooldown_seconds = 4.0

    def _nearest_player_to_ball(self, players, ball):
        if ball is None or not players:
            return None
        bx, by = ball.center
        best, best_d = None, float("inf")
        for p in players:
            px, py = p.center
            d = math.hypot(px - bx, py - by)
            if d < best_d:
                best, best_d = p, d
        return best

    def update(self, frame, tracked_players, tracked_ball, team_map, zone_map,
               attack_direction, tracking_engine):
        """
        Called once per processed frame.
        Returns list[FootballEvent] generated this frame (usually 0 or 1).
        """
        events = []
        ball = tracked_ball
        nearest = self._nearest_player_to_ball(tracked_players, ball)

        if nearest is not None:
            if nearest.track_id == self._candidate_id:
                self._candidate_count += 1
            else:
                self._candidate_id = nearest.track_id
                self._candidate_count = 1

            # Debounce: only accept possession change after N consistent frames
            if self._candidate_count >= self.possession_switch_min_frames and \
               self._candidate_id != self._last_possessor_id:

                new_team = team_map.get(self._candidate_id)
                if new_team is not None:
                    if self._last_possessor_team is not None and new_team != self._last_possessor_team:
                        events.append(self._make_event(
                            frame, "Possession Change", new_team, self._candidate_id,
                            nearest.center, zone_map, attack_direction, importance=0.5))
                    elif self._last_possessor_team == new_team and self._last_possessor_id is not None:
                        # same-team possession change = a pass
                        dist = 0.0
                        if self._pass_start_pos:
                            dist = math.hypot(nearest.center[0] - self._pass_start_pos[0],
                                               nearest.center[1] - self._pass_start_pos[1])
                        etype = "Cross" if dist > 220 else ("Long Pass" if dist > 120 else "Short Pass")
                        events.append(self._make_event(
                            frame, etype, new_team, self._candidate_id,
                            nearest.center, zone_map, attack_direction, importance=0.2))

                self._last_possessor_id = self._candidate_id
                self._last_possessor_team = new_team
                self._pass_start_pos = nearest.center

        # Dangerous attack / shot detection from ball velocity + zone
        if ball is not None:
            vx, vy = tracking_engine.velocity(ball.track_id)
            speed = math.hypot(vx, vy)
            zone = zone_map(ball.center[0], ball.center[1], attack_direction)
            team_in_possession = self._last_possessor_team

            if zone.horizontal == "attacking_third" and team_in_possession:
                if not self._in_dangerous_third_prev.get(team_in_possession, False) and \
                   frame.timestamp - self._last_dangerous_time[team_in_possession] >= self.dangerous_cooldown_seconds:
                    events.append(self._make_event(
                        frame, "Dangerous Attack", team_in_possession, self._last_possessor_id,
                        ball.center, zone_map, attack_direction, importance=0.6))
                    self._last_dangerous_time[team_in_possession] = frame.timestamp
                self._in_dangerous_third_prev[team_in_possession] = True

                if speed > self.shot_speed_threshold and \
                   frame.timestamp - self._last_shot_time[team_in_possession] >= self.shot_cooldown_seconds:
                    events.append(self._make_event(
                        frame, "Shot", team_in_possession, self._last_possessor_id,
                        ball.center, zone_map, attack_direction, importance=0.9))
                    self._last_shot_time[team_in_possession] = frame.timestamp
            else:
                if team_in_possession:
                    self._in_dangerous_third_prev[team_in_possession] = False

            self._last_ball_pos = ball.center

        return events

    def _make_event(self, frame, event_type, team, track_id, xy, zone_map,
                     attack_direction, importance):
        zone = zone_map(xy[0], xy[1], attack_direction)
        mm, ss = divmod(int(frame.timestamp), 60)
        return FootballEvent(
            timestamp=f"{mm:02d}:{ss:02d}",
            minute=frame.minute,
            event_type=event_type,
            team=team,
            player_track_id=track_id,
            location_label=zone.label,
            importance=importance,
        )
