#!/usr/bin/env python3
"""Split Episode 0's edge grasp from its subsequent premature release/drop."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data/chunk-000"
LABEL_COLUMNS = [
    "advantage",
    "advantage_score",
    "advantage_valid",
    "event_score",
    "event_valid",
    "is_recovery",
    "failure_type_id",
    "label_confidence",
]
STAT_NAMES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def stats(values: np.ndarray) -> dict[str, list[float | int]]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": [float(np.min(values))],
        "max": [float(np.max(values))],
        "mean": [float(np.mean(values))],
        "std": [float(np.std(values))],
        "count": [int(len(values))],
        "q01": [float(np.quantile(values, 0.01))],
        "q10": [float(np.quantile(values, 0.10))],
        "q50": [float(np.quantile(values, 0.50))],
        "q90": [float(np.quantile(values, 0.90))],
        "q99": [float(np.quantile(values, 0.99))],
    }


def replace_column(table: pa.Table, name: str, values) -> pa.Table:
    index = table.schema.get_field_index(name)
    return table.set_column(index, name, pa.array(values, type=table.schema.field(index).type))


def main() -> None:
    manifest_path = ROOT / "label_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["failure_types"]["4"] = "edge_grasp_unstable_or_off_center"
    manifest["description"] = (
        "Directly audited fault events. Edge/unstable grasp is -0.5; subsequent drop or premature "
        "release is -1; successful recovery is +0.5; first-attempt success is +1."
    )
    episode0 = manifest["episodes"]["0"]
    episode0["events"] = [
        {
            "id": "ep0_edge_grasp_1",
            "start_sec": 10.9,
            "end_sec": 11.9,
            "score": -0.5,
            "valid": True,
            "is_recovery": False,
            "failure_type_id": 4,
            "confidence": 0.94,
            "evidence": "Left fingers hold only the parcel edge/seam; grasp is visibly unstable and not centered.",
        },
        {
            "id": "ep0_premature_release_drop_1",
            "start_sec": 11.9,
            "end_sec": 13.3,
            "score": -1.0,
            "valid": True,
            "is_recovery": False,
            "failure_type_id": 1,
            "confidence": 0.97,
            "evidence": "The edge grasp is lost and the parcel is put down/released before transfer.",
        },
        episode0["events"][1],
    ]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    ep0_path = DATA_DIR / "file-000.parquet"
    table = pq.read_table(ep0_path)
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    event_score = np.asarray(table["event_score"].to_pylist(), dtype=np.float32)
    failure_type = np.asarray(table["failure_type_id"].to_pylist(), dtype=np.int64)
    confidence = np.asarray(table["label_confidence"].to_pylist(), dtype=np.float32)

    edge = (timestamps >= 10.9) & (timestamps < 11.9)
    drop = (timestamps >= 11.9) & (timestamps < 13.3)
    event_score[edge] = -0.5
    failure_type[edge] = 4
    confidence[edge] = 0.94
    event_score[drop] = -1.0
    failure_type[drop] = 1
    confidence[drop] = 0.97

    horizon = 50
    advantage = np.empty_like(event_score)
    for i in range(len(event_score)):
        advantage[i] = np.min(event_score[i : min(i + horizon, len(event_score))])

    for name, values in (
        ("event_score", event_score),
        ("failure_type_id", failure_type),
        ("label_confidence", confidence),
        ("advantage", advantage),
        ("advantage_score", advantage),
    ):
        table = replace_column(table, name, values)
    pq.write_table(table, ep0_path)

    tables = [pq.read_table(path) for path in sorted(DATA_DIR.glob("file-*.parquet"))]
    all_values = {
        name: np.concatenate([np.asarray(table[name].to_pylist()) for table in tables])
        for name in LABEL_COLUMNS
    }

    stats_path = ROOT / "meta/stats.json"
    dataset_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for name in LABEL_COLUMNS:
        dataset_stats[name] = stats(all_values[name])
    stats_path.write_text(json.dumps(dataset_stats, ensure_ascii=False, indent=4), encoding="utf-8")

    episodes_path = ROOT / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pq.read_table(episodes_path)
    for feature in LABEL_COLUMNS:
        episode_feature_values = [np.asarray(table[feature].to_pylist()) for table in tables]
        feature_stats = [stats(values) for values in episode_feature_values]
        for stat_name in STAT_NAMES:
            column = f"stats/{feature}/{stat_name}"
            column_index = episodes.schema.get_field_index(column)
            values = [feature_stats[i][stat_name] for i in range(len(tables))]
            episodes = episodes.set_column(
                column_index,
                column,
                pa.array(values, type=episodes.schema.field(column_index).type),
            )
    pq.write_table(episodes, episodes_path)

    with (ROOT / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["episode_index", "frame_index", "timestamp"] + LABEL_COLUMNS
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for table in tables:
            selected = table.select(fields).to_pylist()
            writer.writerows(selected)

    summary_path = ROOT / "label_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["alignment_rule"] = "minimum event_score in current-and-next 49 frames (50-frame action horizon)"
    for ep_summary, table in zip(summary["episodes"], tables):
        ep_index = int(ep_summary["episode_index"])
        prompt_counts = Counter(float(v) for v in table["advantage"].to_pylist())
        ep_summary["prompt_score_counts"] = {str(k): int(prompt_counts[k]) for k in sorted(prompt_counts)}
        episode_events = manifest["episodes"][str(ep_index)].get("events", [])
        ts = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        ep_summary["events"] = [
            {
                "id": event["id"],
                "start_sec": event["start_sec"],
                "end_sec": event["end_sec"],
                "matched_frames": int(np.sum((ts >= event["start_sec"]) & (ts < event["end_sec"]))),
                "score": event["score"],
                "valid": event.get("valid", True),
            }
            for event in episode_events
        ]
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Episode 0 split into edge grasp -0.5, drop -1, recovery +0.5")


if __name__ == "__main__":
    main()
