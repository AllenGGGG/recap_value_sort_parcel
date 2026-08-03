#!/usr/bin/env python3
"""Create clean sidecar labels for the six directly annotated recap episodes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
LABELS = ROOT / "labels"


def event_semantics(episode_index: int, event: dict) -> dict:
    recovery = bool(event.get("is_recovery", False))
    failure_type = int(event.get("failure_type_id", 0))
    right_redescent = int(episode_index == 2 and recovery)
    if right_redescent:
        hand, phase = "right", "right_redescent_push_recovery"
    elif recovery:
        hand, phase = "bimanual", "retry_recovery"
    elif failure_type == 4:
        hand, phase = "left", "left_edge_grasp_unstable"
    elif failure_type == 1:
        hand, phase = "left", "left_grasp_drop_or_premature_release"
    elif failure_type == 2:
        hand, phase = "right", "right_press_push_missing"
    elif failure_type == 3:
        hand, phase = "right", "right_first_push_incomplete"
    else:
        hand, phase = "none", "normal"
    return {
        "hand": hand,
        "phase": phase,
        "attempt": 2 if recovery else 1,
        "recovery": int(recovery),
        "right_redescent": right_redescent,
    }


def main() -> None:
    LABELS.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "label_manifest.json").read_text(encoding="utf-8"))

    flat_events = []
    intervals: dict[int, list[dict]] = {}
    for episode_key, episode in manifest["episodes"].items():
        episode_index = int(episode_key)
        intervals[episode_index] = []
        for event in episode.get("events", []):
            semantics = event_semantics(episode_index, event)
            row = {
                "episode_index": episode_index,
                "source_episode_id": episode["source_episode_id"],
                "event_id": event["id"],
                "start_sec": float(event["start_sec"]),
                "end_sec": float(event["end_sec"]),
                "advantage": float(event["score"]),
                "valid": int(bool(event.get("valid", True))),
                "failure_type_id": int(event.get("failure_type_id", 0)),
                "confidence": float(event.get("confidence", 1.0)),
                "evidence": event.get("evidence", ""),
                **semantics,
            }
            flat_events.append(row)
            intervals[episode_index].append(row)

    with (LABELS / "events.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_events[0]))
        writer.writeheader()
        writer.writerows(flat_events)

    sidecar_rows = []
    data_files = sorted((ROOT / "data/chunk-000").glob("file-*.parquet"))
    for data_file in data_files:
        table = pq.read_table(data_file)
        columns = {
            name: table[name].to_pylist()
            for name in (
                "episode_index",
                "frame_index",
                "timestamp",
                "advantage",
                "advantage_valid",
                "event_score",
                "event_valid",
                "is_recovery",
                "failure_type_id",
                "label_confidence",
            )
        }
        for i in range(len(table)):
            ep = int(columns["episode_index"][i])
            timestamp = float(columns["timestamp"][i])
            matched = next(
                (
                    event
                    for event in intervals.get(ep, [])
                    if event["start_sec"] <= timestamp < event["end_sec"]
                ),
                None,
            )
            recovery = int(columns["is_recovery"][i])
            right_redescent = int(bool(matched and matched["right_redescent"]))
            if matched:
                hand = matched["hand"]
                phase = matched["phase"]
                event_id = matched["event_id"]
                attempt = int(matched["attempt"])
            else:
                hand, phase, event_id, attempt = "none", "normal", "", 1
            sidecar_rows.append(
                {
                    "episode_index": ep,
                    "frame_index": int(columns["frame_index"][i]),
                    "timestamp": timestamp,
                    "advantage": float(columns["advantage"][i]),
                    "advantage_valid": int(columns["advantage_valid"][i]),
                    "event_score": float(columns["event_score"][i]),
                    "event_valid": int(columns["event_valid"][i]),
                    "is_recovery": recovery,
                    "failure_type_id": int(columns["failure_type_id"][i]),
                    "label_confidence": float(columns["label_confidence"][i]),
                    "event_id": event_id,
                    "hand": hand,
                    "phase": phase,
                    "attempt": attempt,
                    "right_redescent": right_redescent,
                }
            )

    schema = pa.schema(
        [
            ("episode_index", pa.int64()),
            ("frame_index", pa.int64()),
            ("timestamp", pa.float32()),
            ("advantage", pa.float32()),
            ("advantage_valid", pa.int64()),
            ("event_score", pa.float32()),
            ("event_valid", pa.int64()),
            ("is_recovery", pa.int64()),
            ("failure_type_id", pa.int64()),
            ("label_confidence", pa.float32()),
            ("event_id", pa.string()),
            ("hand", pa.string()),
            ("phase", pa.string()),
            ("attempt", pa.int8()),
            ("right_redescent", pa.int8()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(sidecar_rows, schema=schema), LABELS / "frame_labels.parquet")

    direct_manifest = {
        "schema_version": 3,
        "annotation_mode": "direct_manual_event_windows",
        "source_root": "/home/fiveages/data/recap",
        "excluded_source": "/home/fiveages/data/recap/lerobot_data",
        "episodes": len(manifest["episodes"]),
        "frames": len(sidecar_rows),
        "score_bins": [-1.0, -0.5, 0.0, 0.5, 1.0],
        "prompt_column": "advantage",
        "join_key": ["episode_index", "frame_index"],
        "right_redescent_rule": {
            "description": "Right hand descends/pushes again after an incomplete first push.",
            "score": 0.5,
            "attempt": 2,
            "is_recovery": 1,
            "right_redescent": 1,
            "episodes": [2],
            "windows_sec": [[15.6, 17.3], [21.7, 23.3]],
        },
        "files": {
            "training_data": "data/chunk-000/file-*.parquet (advantage already embedded)",
            "frame_sidecar": "labels/frame_labels.parquet",
            "events": "labels/events.csv",
            "videos": "review/annotated_videos/episode-*_annotated.mp4",
            "problem_clips": "review/problem_clips/*.mp4",
        },
    }
    (LABELS / "direct_annotation_manifest.json").write_text(
        json.dumps(direct_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"episodes": 6, "frames": len(sidecar_rows), "events": len(flat_events)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
