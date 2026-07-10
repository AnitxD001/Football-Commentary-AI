"""
Module 9 - Commentary Planner
Every event gets a priority score. Higher priority interrupts / replaces
lower priority. Repeated low-priority events are suppressed so the LLM
isn't spammed with "Short Pass" a hundred times a minute.
"""

PRIORITY_TABLE = {
    "Short Pass": 2,
    "Long Pass": 3,
    "Cross": 4,
    "Possession Change": 3,
    "Dangerous Attack": 6,
    "Corner": 7,
    "Shot": 9,
    "Shot on Target": 9,
    "Goal": 10,
    "Yellow Card": 8,
    "Red Card": 10,
    "Foul": 5,
    "Save": 8,
}


class CommentaryPlanner:
    def __init__(self, min_priority_to_speak=4):
        self.min_priority_to_speak = min_priority_to_speak
        self._last_spoken_type = None
        self._repeat_count = 0

    def priority(self, event):
        return PRIORITY_TABLE.get(event.event_type, 1)

    def should_speak(self, event):
        p = self.priority(event)
        if p < self.min_priority_to_speak:
            return False
        # suppress runs of the exact same low/mid priority event back to back
        if event.event_type == self._last_spoken_type and p < 7:
            self._repeat_count += 1
            if self._repeat_count >= 2:
                return False
        else:
            self._repeat_count = 0
        self._last_spoken_type = event.event_type
        return True

    def select(self, events):
        """From a batch of events this frame, pick the single highest-priority
        one worth commentating (planner enforces: only commentary-worthy
        situations reach the LLM)."""
        speakable = [e for e in events if self.should_speak(e)]
        if not speakable:
            return None
        return max(speakable, key=self.priority)
