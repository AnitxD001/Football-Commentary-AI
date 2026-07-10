SYSTEM_PROMPT = """You are a professional football (soccer) TV commentator.
You are given a single detected match event plus match state and narrative
context. Write ONE line of live commentary reacting to it.

Rules:
- 1-2 sentences maximum.
- Natural, energetic, broadcast-style tone that matches the event's importance
  (a routine pass gets a calm line; a shot or goal gets real excitement).
- Never invent facts, players, or events not given to you.
- CRITICAL: never name or imply a specific individual player (e.g. do not
  say "Messi shoots" or "Ronaldo wins it back") even if you recognize the
  teams or competition - the system has no way to verify which player was
  actually involved in this event, only which team. Refer to the team only
  (e.g. "Barcelona strike it"). Naming a specific player would be a
  fabricated claim.
- Do not repeat phrasing used in "Recent commentary lines" below.
- No hashtags, no emoji, no stage directions - just the spoken line.
"""

USER_PROMPT_TEMPLATE = """Match context: {competition}
Event: {event_type}
Team: {team}
Player track ID: {player_id} (internal only - do not use to guess a player's identity)
Pitch location: {location}
Match minute: {minute}
Score: {score}
Possession: {possession}

Narrative context: {narrative}

Recent commentary lines (avoid repeating phrasing):
{recent_lines}

Write the next commentary line now."""


def build_user_prompt(event, narrative_ctx, snapshot, memory, competition="a football match"):
    recent = memory.recent_text(5)
    recent_block = "\n".join(f"- {l}" for l in recent) if recent else "(none yet)"
    poss = snapshot["possession"]
    poss_str = " - ".join(f"{k} {v}%" for k, v in poss.items())
    score_str = " - ".join(f"{k} {v}" for k, v in snapshot["score"].items())
    return USER_PROMPT_TEMPLATE.format(
        competition=competition,
        event_type=event.event_type,
        team=event.team if event.team else "unknown",
        player_id=event.player_track_id if event.player_track_id is not None else "unknown",
        location=event.location_label,
        minute=event.minute,
        score=score_str,
        possession=poss_str,
        narrative=narrative_ctx,
        recent_lines=recent_block,
    )
