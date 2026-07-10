"""
Assigns each tracked player to a real team name (e.g. "Barcelona" /
"Real Madrid") instead of arbitrary "A"/"B" labels, by:
  1. KMeans (k=2) clustering jersey colors as before, to separate the two
     kits.
  2. Anchoring each cluster to a team name using its kit_signature from
     match_context.yaml ("white" = bright & desaturated, "colored" =
     everything else). This keeps team identity STABLE and meaningful
     across the whole match instead of flipping arbitrarily whenever the
     model re-fits (which is what plain unlabeled A/B clustering does).

Referee/goalkeeper misclassification is still possible (different kit,
often not one of the two clusters) - flagged as a known limitation.
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    def __init__(self, team_names=None, kit_signatures=None):
        """
        team_names: [name_a, name_b] in any order - order doesn't matter,
            resolved by kit_signatures instead.
        kit_signatures: {name: "white"|"colored"} from match_context.yaml.
            If not provided, falls back to generic "Team A"/"Team B".
        """
        self.team_names = team_names or ["Team A", "Team B"]
        self.kit_signatures = kit_signatures or {}
        self.team_colors = None       # (2,3) BGR cluster centers
        self.cluster_to_name = {0: self.team_names[0], 1: self.team_names[1]}
        self.track_team = {}            # track_id -> team name (sticky once assigned)

    def _dominant_color(self, image, xyxy):
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
        h = crop.shape[0]
        torso = crop[int(h * 0.15):int(h * 0.55), :]
        if torso.size == 0:
            return None
        return torso.reshape(-1, 3).mean(axis=0)

    def _is_white_like(self, bgr):
        """High brightness, low saturation -> a white/light kit."""
        patch = np.uint8([[bgr]])
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
        return v > 140 and s < 70

    def fit(self, image, tracked_players):
        """Fit the 2-team color model from current frame's player boxes and
        (re)anchor cluster -> team-name mapping using kit signatures."""
        colors = []
        for p in tracked_players:
            c = self._dominant_color(image, p.xyxy)
            if c is not None:
                colors.append(c)
        if len(colors) < 4:
            return False
        km = KMeans(n_clusters=2, n_init=5, random_state=0)
        km.fit(np.array(colors))
        self.team_colors = km.cluster_centers_

        if self.kit_signatures:
            white_idx = 0 if self._is_white_like(self.team_colors[0]) else \
                        (1 if self._is_white_like(self.team_colors[1]) else None)
            white_team = next((n for n, sig in self.kit_signatures.items() if sig == "white"), None)
            colored_team = next((n for n, sig in self.kit_signatures.items() if sig != "white"), None)
            if white_idx is not None and white_team and colored_team:
                other_idx = 1 - white_idx
                self.cluster_to_name = {white_idx: white_team, other_idx: colored_team}
            # if neither/both clusters look "white", keep previous mapping
            # rather than guessing - avoids flip-flopping team names.
        return True

    def assign(self, image, tracked_players):
        """Return {track_id: team_name} for this frame's players."""
        out = {}
        if self.team_colors is None:
            return out
        for p in tracked_players:
            if p.track_id in self.track_team:
                out[p.track_id] = self.track_team[p.track_id]
                continue
            c = self._dominant_color(image, p.xyxy)
            if c is None:
                continue
            d0 = np.linalg.norm(c - self.team_colors[0])
            d1 = np.linalg.norm(c - self.team_colors[1])
            cluster_idx = 0 if d0 < d1 else 1
            team = self.cluster_to_name.get(cluster_idx, self.team_names[cluster_idx])
            self.track_team[p.track_id] = team
            out[p.track_id] = team
        return out
