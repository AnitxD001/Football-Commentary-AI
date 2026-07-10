"""
Module 10 - Commentary Generation Engine
Calls an LLM to turn a planned event + context into a natural commentary
line. Falls back to hand-written templates (still varied, non-repeating)
if no API key is configured, so the pipeline is always runnable end to end
without external dependencies.
"""

import os
import random
from prompts.commentary_prompt import SYSTEM_PROMPT, build_user_prompt

TEMPLATES = {
    "Short Pass": [
        "Neat exchange there, keeping it ticking over in {location}.",
        "Simple, tidy pass to retain possession.",
        "Composed play from {team}, moving the ball with intent.",
    ],
    "Long Pass": [
        "A raking ball forward, switching the play into {location}.",
        "{team} look to go long, stretching the game out.",
    ],
    "Cross": [
        "Whipped in from wide - dangerous ball into the box!",
        "{team} deliver into {location}, real intent there.",
    ],
    "Possession Change": [
        "Turnover! {team} win the ball back.",
        "Possession changes hands in {location}.",
    ],
    "Dangerous Attack": [
        "{team} are pushing forward now, into {location} - this is promising.",
        "Real purpose from {team} as they break into the final third.",
    ],
    "Shot": [
        "He goes for it! A shot from {location}!",
        "{team} strike it - the keeper will need to be alert!",
        "That's a real effort from {team}, straight at goal!",
    ],
    "Corner": [
        "Corner kick for {team} - a chance to load the box.",
    ],
}

FALLBACK_LINE = "Play continues in {location} for {team}."


class CommentaryGenerator:
    """
    provider:
      "groq"      -> Groq-hosted Meta models (OpenAI-compatible chat API).
                     Default model is "llama-3.3-70b-versatile" - the
                     strongest Meta model currently on Groq's *production*
                     tier. Llama 4 Maverick was deprecated by Groq; Llama 4
                     Scout ("meta-llama/llama-4-scout-17b-16e-instruct") is
                     available but only as a preview model that can be
                     pulled at short notice - pass it explicitly if you want
                     to try it.
      "anthropic" -> Claude via the Anthropic API.
      "none"      -> always use templates.
    """
    def __init__(self, provider="groq", model="llama-3.3-70b-versatile",
                 max_tokens=80, competition="a football match"):
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.competition = competition
        self.client = None

        if provider == "groq":
            if os.environ.get("GROQ_API_KEY"):
                try:
                    import groq
                    self.client = groq.Groq()
                except Exception as e:
                    print(f"[commentary_generator] Groq client unavailable ({e}); "
                          f"falling back to templates.")
                    self.client = None
            else:
                print("[commentary_generator] No GROQ_API_KEY set - using template "
                      "commentary. export GROQ_API_KEY=... to enable LLM prose.")
        elif provider == "anthropic":
            if os.environ.get("ANTHROPIC_API_KEY"):
                try:
                    import anthropic
                    self.client = anthropic.Anthropic()
                except Exception as e:
                    print(f"[commentary_generator] Anthropic client unavailable ({e}); "
                          f"falling back to templates.")
                    self.client = None
            else:
                print("[commentary_generator] No ANTHROPIC_API_KEY set - using template "
                      "commentary. export ANTHROPIC_API_KEY=... to enable LLM prose.")

    def generate(self, event, narrative_ctx, snapshot, memory):
        if self.client is not None:
            if self.provider == "groq":
                line = self._generate_groq(event, narrative_ctx, snapshot, memory)
            else:
                line = self._generate_anthropic(event, narrative_ctx, snapshot, memory)
            if line:
                return line
        return self._generate_template(event, memory)

    def _generate_groq(self, event, narrative_ctx, snapshot, memory):
        try:
            user_prompt = build_user_prompt(event, narrative_ctx, snapshot, memory,
                                             competition=self.competition)
            resp = self.client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            return text or None
        except Exception as e:
            print(f"[commentary_generator] Groq call failed ({e}); using template fallback.")
            return None

    def _generate_anthropic(self, event, narrative_ctx, snapshot, memory):
        try:
            user_prompt = build_user_prompt(event, narrative_ctx, snapshot, memory,
                                             competition=self.competition)
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            return text or None
        except Exception as e:
            print(f"[commentary_generator] LLM call failed ({e}); using template fallback.")
            return None

    def _generate_template(self, event, memory):
        pool = TEMPLATES.get(event.event_type, [FALLBACK_LINE])
        random.shuffle(pool)
        for tmpl in pool:
            line = tmpl.format(team=event.team or "?", location=event.location_label)
            if not memory.already_said_recently(line):
                return line
        # everything looked repetitive - still return something
        return pool[0].format(team=event.team or "?", location=event.location_label)
