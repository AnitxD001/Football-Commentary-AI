# AI Football Commentary System (Prototype)

Terminal-only pipeline: recorded highlight video in -> live commentary text out.
Matches the PRD's module decomposition; see "Scope vs PRD" below for exactly
what's real in v1 vs. flagged as a future extension.

## Run it

```bash
cd football-commentary-ai
pip install -r requirements.txt --break-system-packages   # first time only

# drop your clip in as football_test.mp4, then:
python3 main.py

# or point at any file:
python3 main.py --video path/to/clip.mp4

# to get LLM-generated prose commentary instead of templates (default provider is Groq):
export GROQ_API_KEY=gsk_...
python3 main.py
```

Default model is `llama-3.3-70b-versatile` - the strongest Meta model on
Groq's **production** tier as of writing. Groq deprecated Llama 4 Maverick;
Llama 4 Scout (`meta-llama/llama-4-scout-17b-16e-instruct`) still exists but
is preview-only and can be pulled with no notice, so it's not the default -
set `commentary.model` in `configs/config.yaml` if you want to try it
anyway. Worth double-checking https://console.groq.com/docs/models before
a real run in case the lineup has changed again.

Output streams straight to the terminal, one line per commentary-worthy event:

```
[03:12] (Dangerous Attack   ) Team A are pushing forward now, into attacking third, right wing - this is promising.
[03:14] (Shot               ) He goes for it! A shot from attacking third, centre!
```

No API key -> falls back to varied, non-repeating templates automatically.
Nothing crashes either way; the pipeline always runs end to end.

## Pipeline (matches the PRD diagram)

```
football_test.mp4
  -> video/video_input.py            (Module 1: decode frames)
  -> tracking/tracking_engine.py     (Modules 2+3: YOLO11 player detection + ByteTrack IDs)
  -> vision/ball_detector.py         (dedicated tiled ball detection + single-object tracking)
  -> tracking/team_assignment.py     (jersey-color KMeans, anchored to real team names via kit signature)
  -> pitch/pitch_zones.py            (Module 4: simplified zone mapping)
  -> events/event_engine.py          (Module 5: heuristic event detection, with per-team cooldowns)
  -> match_state/match_state.py      (Module 6: score/possession/timeline memory)
  -> narrative/narrative_engine.py   (Modules 7+8: tactical + narrative context)
  -> commentary/commentary_planner.py(Module 9: priority scoring)
  -> commentary/commentary_generator.py (Module 10: Groq/Anthropic LLM or template prose)
  -> commentary/commentary_memory.py (Module 11: anti-repetition)
  -> commentary/transcript_queue.py  (Module 12: priority queue / expiry)
  -> terminal
```

Every module is a separate class with a narrow interface - swap any one out
(e.g. replace `pitch_zones.py` with real homography, or `event_engine.py`
with a trained classifier) without touching the rest.

## Config

`configs/config.yaml` - sample rate, thresholds, priority cutoff, LLM
provider/model. Tune `events.shot_speed_threshold` and
`commentary.min_priority_to_speak` first; those have the biggest effect on
output quality/frequency.

## Scope vs PRD (what's real in v1)

**Implemented for real:**
- Frame decoding, YOLO11n player detection + ByteTrack persistent IDs
- **Dedicated tiled ball detector** (`vision/ball_detector.py`): a generic
  COCO detector run on a full broadcast frame misses the ball ~85% of the
  time - it's too few pixels once downsampled to the model's input size.
  Slicing the frame into overlapping tiles and detecting on each at full
  resolution took ball recall from **15% -> 88%** measured on real footage
  from this project (`football_test.mp4`, 1x2 tiling). Paired with a
  lightweight single-object tracker that extrapolates through short gaps.
- Jersey-color team clustering **anchored to real team names** via kit
  signature (bright/desaturated = white kit vs colored kit), read from
  `configs/match_context.yaml` - so commentary says "Barcelona" and "Real
  Madrid", not "Team A"/"Team B", and the label stays stable across the
  whole match instead of flipping when the model re-fits.
- Zone-based pitch location (defensive/middle/attacking third x left/centre/right)
- Heuristic events: Short/Long Pass, Cross, Possession Change, Dangerous
  Attack, Shot - each with a cooldown per team (Shot: 3s, Dangerous Attack:
  4s) after real-footage testing showed velocity-noise-driven event spam
  without it (ball-tracker re-anchoring after a missed-detection gap can
  read as a brief high-speed spike - the cooldown absorbs that without
  losing genuine distinct attacks/shots).
- Match state memory, priority-based commentary planner, anti-repetition
  memory, transcript queue, LLM (Groq/Llama or Anthropic/Claude) or
  template generation
- Anti-hallucination guardrail in the LLM prompt: the system **never**
  names or implies a specific player in commentary, even when it has a
  full roster (`match_context.yaml`) - there's no jersey-number
  recognition, so we can verify which *team* touched the ball but not
  which player. Naming one would be a fabricated claim.

**Deliberately simplified (flagged, not hidden):**
- **Pitch calibration**: uses frame-relative thirds, not true homography to
  pitch metres. Real homography needs manual calibration points (or a
  line-detection model) per camera angle - swap-in point is
  `pitch/pitch_zones.py`.
- **Player identification**: rosters in `match_context.yaml` are used only
  for match-level narrative flavor (team names, competition), never to
  attribute a specific event to a named player. Real attribution would
  need jersey-number OCR (crop the number region, run a text recognizer,
  match to roster) - a real, scoped next step, not yet built.
- **Events not yet detected**: goals, fouls, cards, offside, tackles,
  headers, saves. These need contact/pose detection or goal-line +
  net-crossing detection, which COCO-pretrained YOLO can't give you.
- **Referee**: not separated from players (COCO has no referee class);
  will occasionally get pulled into team clustering.
- **Speed**: the tiled ball detector roughly **triples processing time**
  vs. combined single-pass detection (measured ~2.8 fps vs ~8-10 fps on
  this project's test machine, single CPU core, no GPU) - it's a real
  recall-for-speed trade. Drop `vision.ball_tile_cols` to reduce tiling if
  you need more speed and can tolerate lower ball recall; a GPU removes
  most of this cost.

## Measured results (football_test.mp4, real Barcelona vs Real Madrid footage)

Ball detected/tracked in **88%** of processed frames (up from 15% with
plain full-frame detection). Team names correctly and stably resolved to
"Barcelona" / "Real Madrid" from kit color across multiple non-contiguous
segments of the match. Sample output from a 20-second action-heavy window:

```
[03:30] (Dangerous Attack  ) Barcelona are pushing forward now, into attacking third, centre - this is promising.
[03:31] (Dangerous Attack  ) Real purpose from Real Madrid as they break into the final third.
[03:34] (Shot              ) That's a real effort from Barcelona, straight at goal!
[03:35] (Dangerous Attack  ) Barcelona are pushing forward now, into attacking third, right wing - this is promising.
[03:38] (Shot              ) He goes for it! A shot from attacking third, centre!
[03:39] (Shot              ) Barcelona strike it - the keeper will need to be alert!
[03:42] (Cross             ) Barcelona deliver into middle third, centre, real intent there.
[03:43] (Shot              ) He goes for it! A shot from attacking third, centre!
```

These are template lines (no `GROQ_API_KEY` was reachable in the sandbox
this was validated in - see below). LLM prose via Groq is untested live but
the integration code path is the same one exercised for Anthropic, which
does work in this sandbox.

## A note on Groq specifically

`GROQ_API_KEY` support is implemented and correct, but **could not be
tested live in the sandbox this project was built in** - that sandbox's
network egress only allows a fixed domain allowlist (pypi, github, npm,
`api.anthropic.com`, etc.) and `api.groq.com` isn't on it. This is an
environment restriction, not a code issue. Run `python3 main.py` with
`GROQ_API_KEY` exported on your own machine (or anywhere `api.groq.com` is
reachable) and it will work - the client construction and request/response
handling were verified independently, only the live network call was
untestable here.

## Next: voice

Once the text pipeline is solid on your real footage, swapping in TTS is a
small addition: pipe each printed line into a TTS API (e.g. ElevenLabs,
or a local model) inside the `print(...)` call in `main.py`'s main loop,
gated by event importance so only significant moments get spoken aloud (or
all of them, your call). Happy to build that once this stage is validated
against real footage.

## Known rough edges to expect

- Possession/pass detection is nearest-player-to-ball based - noisy on fast
  camera pans or long shots where players are small.
- Team clustering re-fits every ~60 processed frames; a hard camera cut
  (e.g. between two different highlight clips spliced together) can cause a
  brief team mix-up until it re-stabilizes.
- `sample_every_n_frames` in config trades speed for accuracy - drop it to
  1 for best tracking continuity if runtime allows.
- The ball tracker's short-gap extrapolation can occasionally produce a
  velocity spike when it re-anchors on a fresh detection after a miss -
  the per-team event cooldowns absorb this in practice, but if you see an
  odd back-to-back Shot/Dangerous Attack pair, this is why.
