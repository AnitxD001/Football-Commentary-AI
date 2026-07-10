#!/usr/bin/env python3
"""
AI Football Commentary System - main entry point.

Usage:
    python3 main.py                          # uses configs/config.yaml defaults
    python3 main.py --video football_test.mp4
    GROQ_API_KEY=gsk_... python3 main.py      # enables LLM prose (else templates)

Reads a recorded football highlight video and prints live commentary to the
terminal as it processes, matching Video -> Vision -> Tracking -> Pitch ->
Events -> Match State -> Narrative -> Planner -> Generator -> Transcript.

Ball detection is handled by a dedicated tiled detector + single-object
tracker (vision/ball_detector.py) rather than the combined player+ball
YOLO/ByteTrack pass - a generic COCO 'sports ball' detector run on a full
broadcast frame misses the ball ~85% of the time; tiling roughly
quadruples recall. See README for the measured numbers.
"""

import sys
import argparse
import time
import yaml

from video.video_input import VideoInputEngine
from tracking.tracking_engine import TrackingEngine, TrackedObject
from tracking.team_assignment import TeamAssigner
from vision.ball_detector import TiledBallDetector, BallTracker
from pitch.pitch_zones import PitchZones
from events.event_engine import EventEngine
from match_state.match_state import MatchState
from narrative.narrative_engine import NarrativeEngine
from commentary.commentary_planner import CommentaryPlanner, PRIORITY_TABLE
from commentary.commentary_generator import CommentaryGenerator
from commentary.commentary_memory import CommentaryMemory
from commentary.transcript_queue import TranscriptQueue


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_match_context(path="configs/match_context.yaml"):
    try:
        with open(path) as f:
            ctx = yaml.safe_load(f)
        team_names = [t["name"] for t in ctx["teams"]]
        kit_signatures = {t["name"]: t["kit_signature"] for t in ctx["teams"]}
        competition = ctx.get("competition", "a football match")
        return team_names, kit_signatures, competition
    except (FileNotFoundError, KeyError, TypeError):
        return ["Team A", "Team B"], {}, "a football match"


def estimate_attack_direction(team_map, tracked_players, team_names):
    """Rough heuristic: whichever team's players sit further left on
    average is currently attacking right (direction=1); the other team
    attacks left (-1). Recomputed cheaply each frame."""
    t0, t1 = team_names[0], team_names[1]
    xs = {t0: [], t1: []}
    for p in tracked_players:
        team = team_map.get(p.track_id)
        if team in xs:
            xs[team].append(p.center[0])
    if not xs[t0] or not xs[t1]:
        return {t0: 1, t1: -1}
    avg0 = sum(xs[t0]) / len(xs[t0])
    avg1 = sum(xs[t1]) / len(xs[t1])
    return {t0: 1, t1: -1} if avg0 < avg1 else {t0: -1, t1: 1}


def run(video_path=None, config_path="configs/config.yaml", start_frame=0, end_frame=None,
        match_context_path="configs/match_context.yaml"):
    cfg = load_config(config_path)
    video_path = video_path or cfg["video"]["path"]
    team_names, kit_signatures, competition = load_match_context(match_context_path)

    print("=" * 70)
    print("AI FOOTBALL COMMENTARY SYSTEM - starting pipeline")
    print(f"Match: {competition} | {team_names[0]} vs {team_names[1]}")
    print("=" * 70)

    video = VideoInputEngine(
        video_path,
        sample_every_n_frames=cfg["video"]["sample_every_n_frames"],
        max_frames=cfg["video"]["max_frames"],
        start_frame=start_frame,
        end_frame=end_frame,
    )
    print(f"Loaded video: {video_path} | {video.width}x{video.height} @ {video.fps:.1f}fps "
          f"| {video.total_frames} frames")

    # Players: normal YOLO+ByteTrack. ball_class_id=None disables combined
    # ball tracking - the dedicated tiled detector below does that instead.
    tracker = TrackingEngine(
        weights_path=cfg["vision"]["weights"],
        tracker_cfg=cfg["tracking"]["tracker"],
        conf_threshold=cfg["vision"]["conf_threshold"],
        person_class_id=cfg["vision"]["person_class_id"],
        ball_class_id=None,
        imgsz=cfg["vision"].get("imgsz", 640),
    )
    ball_detector = TiledBallDetector(
        model=tracker.model,  # reuse the same loaded weights, no double memory
        ball_class_id=cfg["vision"]["ball_class_id"],
        rows=cfg["vision"].get("ball_tile_rows", 1),
        cols=cfg["vision"].get("ball_tile_cols", 2),
        conf_threshold=cfg["vision"].get("ball_conf_threshold", 0.15),
    )
    ball_tracker = BallTracker(
        max_miss_frames=cfg["vision"].get("ball_max_miss_frames", 4),
    )

    team_assigner = TeamAssigner(team_names=team_names, kit_signatures=kit_signatures)
    zones = PitchZones(video.width, video.height)
    event_engine = EventEngine(
        possession_switch_min_frames=cfg["events"]["possession_switch_min_frames"],
        shot_speed_threshold=cfg["events"]["shot_speed_threshold"],
        dangerous_zone_fraction=cfg["events"]["dangerous_zone_fraction"],
    )
    match_state = MatchState(team_names=team_names)
    narrative = NarrativeEngine()
    planner = CommentaryPlanner(min_priority_to_speak=cfg["commentary"]["min_priority_to_speak"])
    memory = CommentaryMemory(size=cfg["commentary"]["memory_size"])
    generator = CommentaryGenerator(
        provider=cfg["commentary"]["provider"],
        model=cfg["commentary"]["model"],
        max_tokens=cfg["commentary"]["max_tokens"],
        competition=competition,
    )
    queue = TranscriptQueue()

    team_fit_interval = 60  # re-fit jersey colors periodically
    frame_count = 0
    events_detected = 0
    lines_spoken = 0
    ball_seen_frames = 0
    t0 = time.time()

    for frame in video.frames():
        frame_count += 1
        players = tracker.update(frame.image)  # players only now

        if frame_count % team_fit_interval == 1:
            team_assigner.fit(frame.image, players)
        team_map = team_assigner.assign(frame.image, players)

        # Dedicated tiled ball detection + single-object tracking
        raw_ball_dets = ball_detector.detect_raw(frame.image)
        ball_pos = ball_tracker.update(raw_ball_dets)
        ball = None
        if ball_pos is not None:
            bx, by, btid = ball_pos
            half = 8.0
            ball = TrackedObject(btid, cfg["vision"]["ball_class_id"], "ball", 1.0,
                                  (bx - half, by - half, bx + half, by + half))
            tracker.record_position(btid, (bx, by))
            ball_seen_frames += 1

        attack_dir_map = estimate_attack_direction(team_map, players, team_names)
        current_team = event_engine._last_possessor_team or team_names[0]
        attack_direction = attack_dir_map.get(current_team, 1)

        new_events = event_engine.update(
            frame, players, ball, team_map,
            lambda x, y, d: zones.locate(x, y, d),
            attack_direction, tracker,
        )

        for ev in new_events:
            events_detected += 1
            match_state.register_event(ev)
            narrative.observe(ev)

        chosen = planner.select(new_events)
        if chosen is not None:
            snapshot = match_state.snapshot(frame.minute)
            ctx = narrative.context(match_state)
            line = generator.generate(chosen, ctx, snapshot, memory)
            priority = planner.priority(chosen)
            if queue.offer(line, priority):
                spoken = queue.pop()
                memory.add(spoken.text, chosen.player_track_id)
                lines_spoken += 1
                mm, ss = divmod(int(frame.timestamp), 60)
                print(f"[{mm:02d}:{ss:02d}] ({chosen.event_type:<18}) {spoken.text}")

        if ball is not None:
            match_state.register_possession(current_team)

    elapsed = time.time() - t0
    print("=" * 70)
    print(f"Done. {frame_count} frames processed in {elapsed:.1f}s "
          f"({frame_count/max(elapsed,0.01):.1f} fps)")
    print(f"Ball detected/tracked in {ball_seen_frames}/{frame_count} frames "
          f"({100*ball_seen_frames/max(frame_count,1):.1f}%)")
    print(f"Events detected: {events_detected} | Commentary lines: {lines_spoken}")
    snap = match_state.snapshot(frame.minute if frame_count else 0)
    print(f"Final state: {snap}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None, help="path to highlight mp4")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--match-context", default="configs/match_context.yaml")
    parser.add_argument("--start-frame", type=int, default=0,
                         help="resume processing from this raw frame index (for chunked runs)")
    parser.add_argument("--end-frame", type=int, default=None,
                         help="stop processing before this raw frame index (for chunked runs)")
    args = parser.parse_args()
    try:
        run(video_path=args.video, config_path=args.config,
            start_frame=args.start_frame, end_frame=args.end_frame,
            match_context_path=args.match_context)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
