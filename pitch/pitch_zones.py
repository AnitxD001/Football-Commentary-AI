"""
Module 4 - Pitch Calibration (simplified)

The PRD calls for full homography-based pitch calibration (image px ->
real-world pitch metres). That requires either manually clicked calibration
points per camera angle, or a pitch-line segmentation model - too heavy for
a first prototype and it breaks the moment the camera cuts.

Instead this module gives every detection a *relative* pitch zone using
frame geometry alone:
  - horizontal thirds: "defensive third" / "middle third" / "attacking third"
    (direction-aware: which side each team is attacking is inferred from
    where the majority of a team's players sit relative to the ball, updated
    每 possession)
  - vertical thirds: "left wing" / "centre" / "right wing"

This is intentionally swappable: replace `PitchZones.locate()` with a real
homography lookup later without touching any other module (see README).
"""

from dataclasses import dataclass


@dataclass
class Zone:
    horizontal: str  # defensive_third | middle_third | attacking_third
    vertical: str     # left_wing | centre | right_wing
    label: str          # human-readable e.g. "attacking third, right wing"


class PitchZones:
    def __init__(self, frame_width: int, frame_height: int):
        self.w = frame_width
        self.h = frame_height

    def locate(self, x: float, y: float, attack_direction: int = 1) -> Zone:
        """
        attack_direction: 1 if attacking left->right, -1 if right->left.
        Determines which horizontal third counts as "attacking".
        """
        frac_x = min(max(x / self.w, 0.0), 1.0)
        if attack_direction == -1:
            frac_x = 1.0 - frac_x

        if frac_x < 0.33:
            horizontal = "defensive_third"
        elif frac_x < 0.66:
            horizontal = "middle_third"
        else:
            horizontal = "attacking_third"

        frac_y = min(max(y / self.h, 0.0), 1.0)
        if frac_y < 0.33:
            vertical = "left_wing"
        elif frac_y < 0.66:
            vertical = "centre"
        else:
            vertical = "right_wing"

        label = f"{horizontal.replace('_', ' ')}, {vertical.replace('_', ' ')}"
        return Zone(horizontal, vertical, label)
