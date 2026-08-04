#!/usr/bin/env python3
"""Convert the audited fine-grained labels to traditional binary RECAP labels.

Training semantics:
  1 = a correct action, including a correctly executed recovery action
  0 = the frames where an error or incomplete action actually occurs

The source videos, robot observations, and actions are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data/chunk-000"
EPISODE_META = ROOT / "meta/episodes/chunk-000/file-000.parquet"
FPS = 30.0
EP0_INITIAL_ERROR = {
    "episode_index": 0,
    "source_episode_id": "20260725_162937_433655",
    "id": "ep0_initial_offcenter_grasp_incomplete_placement",
    "start_sec": 0.0,
    "end_sec": 6.5,
    "score": 0.0,
    "valid": True,
    "is_recovery": False,
    "failure_type_id": 5,
    "confidence": 0.99,
    "evidence": (
        "The initial parcel is grasped off-center at an edge/fold, carried and placed diagonally, "
        "and the subsequent push does not reach the required target position."
    ),
    "hand": "bimanual",
    "phase": "offcenter_grasp_incomplete_placement_and_push",
    "attempt": 1,
    "right_redescent": 0,
}

# Manually audited, causal action windows.  These are deliberately not inferred
# from the terminal outcome: a parcel falling off the table is not a successful
# push unless the right hand first reaches it and controls it across the edge.
AUDIT_OVERRIDES = (
    EP0_INITIAL_ERROR,
    {
        "episode_index": 2,
        "source_episode_id": "20260725_163133_933798",
        "id": "ep2_gravity_drop_without_effective_push_1",
        "start_sec": 3.67,
        "end_sec": 5.37,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 6,
        "confidence": 0.96,
        "evidence": (
            "The parcel leaves the table, but the right hand never reaches a stable press/push "
            "pose and does not control the parcel across the edge; the terminal fall is gravity-driven."
        ),
        "hand": "right",
        "phase": "right_push_not_in_place_gravity_drop",
        "attempt": 1,
        "right_redescent": 0,
    },
    {
        "episode_index": 2,
        "source_episode_id": "20260725_163133_933798",
        "id": "ep2_gravity_drop_without_effective_push_2",
        "start_sec": 8.67,
        "end_sec": 10.17,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 6,
        "confidence": 0.96,
        "evidence": (
            "A second parcel falls although the right hand is not at the required press/push "
            "position and does not maintain controlled contact to the edge."
        ),
        "hand": "right",
        "phase": "right_push_not_in_place_gravity_drop",
        "attempt": 1,
        "right_redescent": 0,
    },
    {
        "episode_index": 3,
        "source_episode_id": "20260801_152030_399491",
        "id": "ep3_multi_parcel_grasp_invalid_transfer_1",
        "start_sec": 14.27,
        "end_sec": 22.30,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 7,
        "confidence": 0.98,
        "evidence": (
            "The left hand lifts more than one white parcel from the pile.  The right hand is "
            "absent during the early transfer and later contacts the stacked parcels, so the "
            "attempt violates the one-parcel task even though the parcels leave the table."
        ),
        "hand": "bimanual",
        "phase": "multiple_parcels_grasped_and_invalid_transfer",
        "attempt": 2,
        "right_redescent": 0,
    },
    {
        "episode_index": 5,
        "source_episode_id": "20260801_152323_533309",
        "id": "ep5_human_setup_not_robot_action",
        "start_sec": 0.0,
        "end_sec": 6.50,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 11,
        "confidence": 0.99,
        "evidence": "A person is arranging parcels while the robot is not executing the sorting task.",
        "hand": "none",
        "phase": "human_setup_not_robot_demonstration",
        "attempt": 0,
        "right_redescent": 0,
    },
    {
        "episode_index": 5,
        "source_episode_id": "20260801_152323_533309",
        "id": "ep5_empty_grasp_no_object_acquired_1",
        "start_sec": 9.13,
        "end_sec": 10.43,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 10,
        "confidence": 0.99,
        "evidence": "The left gripper closes but returns without acquiring or transferring a parcel.",
        "hand": "left",
        "phase": "left_empty_grasp_no_object_acquired",
        "attempt": 1,
        "right_redescent": 0,
    },
    {
        "episode_index": 5,
        "source_episode_id": "20260801_152323_533309",
        "id": "ep5_retry_recovery_1",
        "start_sec": 10.43,
        "end_sec": 14.73,
        "score": 1.0,
        "valid": True,
        "is_recovery": True,
        "failure_type_id": 0,
        "confidence": 0.97,
        "evidence": "After the empty grasp, the left hand correctly re-descends, acquires one parcel, and transfers it.",
        "hand": "left",
        "phase": "empty_grasp_recovery_reapproach_and_transfer",
        "attempt": 2,
        "right_redescent": 0,
    },
    {
        "episode_index": 5,
        "source_episode_id": "20260801_152323_533309",
        "id": "ep5_post_release_exit_contact_1",
        "start_sec": 14.73,
        "end_sec": 15.20,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 9,
        "confidence": 0.97,
        "evidence": (
            "After releasing the white parcel, the left hand does not lift clear before withdrawing; "
            "it contacts the parcel again and changes its pose."
        ),
        "hand": "left",
        "phase": "post_release_exit_contact_changes_parcel_pose",
        "attempt": 2,
        "right_redescent": 0,
    },
    {
        "episode_index": 5,
        "source_episode_id": "20260801_152323_533309",
        "id": "ep5_retry_recovery_1_continued",
        "start_sec": 15.20,
        "end_sec": 17.43,
        "score": 1.0,
        "valid": True,
        "is_recovery": True,
        "failure_type_id": 0,
        "confidence": 0.92,
        "evidence": "After the exit-contact error ends, the right hand correctly completes the recovery push.",
        "hand": "right",
        "phase": "retry_recovery_continued",
        "attempt": 2,
        "right_redescent": 0,
    },
    {
        "episode_index": 5,
        "source_episode_id": "20260801_152323_533309",
        "id": "ep5_next_one_shot_cycle_begins",
        "start_sec": 17.43,
        "end_sec": 18.63,
        "score": 1.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 0,
        "confidence": 0.98,
        "evidence": "The previous recovery is complete; the left hand starts the next normal one-shot cycle.",
        "hand": "left",
        "phase": "next_one_shot_cycle_begins",
        "attempt": 1,
        "right_redescent": 0,
    },
    {
        "episode_index": 5,
        "source_episode_id": "20260801_152323_533309",
        "id": "ep5_entangled_edge_extraction_around_53s",
        "start_sec": 52.67,
        "end_sec": 54.40,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 9,
        "confidence": 0.94,
        "evidence": (
            "Around 53 s the left gripper pinches and extracts the black parcel through an overlapping edge; "
            "the selected parcel remains coupled to the pile instead of being lifted cleanly clear."
        ),
        "hand": "left",
        "phase": "entangled_edge_extraction_not_cleanly_disengaged",
        "attempt": 1,
        "right_redescent": 0,
    },
    {
        "episode_index": 6,
        "source_episode_id": "20260803_141007_045842",
        "id": "ep6_empty_grasp_first_attempt_1",
        "start_sec": 21.45,
        "end_sec": 22.65,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 10,
        "confidence": 0.99,
        "evidence": "The first left-hand descent returns without acquiring a parcel.",
        "hand": "left",
        "phase": "left_empty_grasp_no_object_acquired",
        "attempt": 1,
        "right_redescent": 0,
    },
    {
        "episode_index": 6,
        "source_episode_id": "20260803_141007_045842",
        "id": "ep6_empty_grasp_recovery_1",
        "start_sec": 22.65,
        "end_sec": 26.00,
        "score": 1.0,
        "valid": True,
        "is_recovery": True,
        "failure_type_id": 0,
        "confidence": 0.98,
        "evidence": "The left hand repositions, re-descends, acquires one parcel, and the right hand completes the push.",
        "hand": "bimanual",
        "phase": "correct_regrasp_and_push_recovery",
        "attempt": 2,
        "right_redescent": 0,
    },
    {
        "episode_index": 7,
        "source_episode_id": "20260803_171756_767287",
        "id": "ep7_no_right_contact_gravity_slide_1",
        "start_sec": 29.17,
        "end_sec": 30.10,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 6,
        "confidence": 0.98,
        "evidence": "After release, the right wrist remains outside the parcel workspace and the black parcel slides off without a controlled press/push.",
        "hand": "right",
        "phase": "right_push_absent_gravity_slide",
        "attempt": 1,
        "right_redescent": 0,
    },
    {
        "episode_index": 9,
        "source_episode_id": "20260804_115330_347984",
        "id": "ep9_no_right_contact_gravity_slide_1",
        "start_sec": 37.47,
        "end_sec": 38.50,
        "score": 0.0,
        "valid": True,
        "is_recovery": False,
        "failure_type_id": 6,
        "confidence": 0.98,
        "evidence": "The white parcel leaves the placement surface while the right hand never establishes contact; terminal motion is gravity-driven.",
        "hand": "right",
        "phase": "right_push_absent_gravity_slide",
        "attempt": 1,
        "right_redescent": 0,
    },
)

# IDs from the earlier coarse audit that are replaced by more precise events.
REPLACED_EVENT_IDS = {"ep5_missing_right_push_then_retry_1"}

# This previously broad recovery window included the invalid multi-parcel
# attempt.  Only the correct reset/repositioning after that attempt remains a
# recovery action with label 1.
EVENT_REVISIONS = {
    (3, "ep3_recovery_1"): {
        "start_sec": 22.30,
        "end_sec": 25.77,
        "evidence": "Correct reset/repositioning after the invalid multi-parcel attempt.",
        "confidence": 0.95,
    },
}
LABEL_COLUMNS = (
    "advantage",
    "advantage_score",
    "advantage_valid",
    "event_score",
    "event_valid",
    "is_recovery",
    "failure_type_id",
    "label_confidence",
)
STAT_NAMES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def binary(values: list[float]) -> np.ndarray:
    """Positive fine-grained scores are correct actions; negative/zero scores are errors."""
    return (np.asarray(values, dtype=np.float32) > 0.0).astype(np.float32)


def replace(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise KeyError(f"missing required column: {name}")
    return table.set_column(index, name, pa.array(values, type=table.schema.field(index).type))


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


def import_missing_episodes(source_root: Path) -> None:
    """Append converted episodes that are absent from the checked-in labeled dataset."""
    source_data = source_root / "data/chunk-000"
    source_paths = sorted(source_data.glob("file-*.parquet"))
    existing_paths = sorted(DATA_DIR.glob("file-*.parquet"))
    if len(source_paths) <= len(existing_paths):
        return
    if len(existing_paths) != 6 or len(source_paths) != 10:
        raise RuntimeError(
            f"expected the audited 6-episode base and 10-episode source, got {len(existing_paths)} and {len(source_paths)}"
        )

    template = pq.read_table(existing_paths[0])
    defaults = {
        "advantage": 1.0,
        "advantage_score": 1.0,
        "advantage_valid": 1,
        "event_score": 1.0,
        "event_valid": 1,
        "is_recovery": 0,
        "failure_type_id": 0,
        "label_confidence": 1.0,
    }
    for episode in range(len(existing_paths), len(source_paths)):
        source = pq.read_table(source_paths[episode])
        arrays = []
        for field in template.schema:
            if field.name in source.column_names:
                arrays.append(pa.array(source[field.name].to_pylist(), type=field.type))
            else:
                arrays.append(pa.array([defaults[field.name]] * source.num_rows, type=field.type))
        pq.write_table(pa.Table.from_arrays(arrays, schema=template.schema), DATA_DIR / f"file-{episode:03d}.parquet")

    cameras = (
        "observation.images.base_0_rgb",
        "observation.images.left_wrist_0_rgb",
        "observation.images.right_wrist_0_rgb",
    )
    for camera in cameras:
        source_dir = source_root / f"videos/{camera}/chunk-000"
        target_dir = ROOT / f"videos/{camera}/chunk-000"
        target_dir.mkdir(parents=True, exist_ok=True)
        for episode in range(len(existing_paths), len(source_paths)):
            shutil.copy2(source_dir / f"file-{episode:03d}.mp4", target_dir / f"file-{episode:03d}.mp4")

    sidecar_path = ROOT / "labels/frame_labels.parquet"
    sidecar = pq.read_table(sidecar_path)
    new_rows = []
    for episode in range(len(existing_paths), len(source_paths)):
        table = pq.read_table(DATA_DIR / f"file-{episode:03d}.parquet")
        for frame_index, timestamp in zip(table["frame_index"].to_pylist(), table["timestamp"].to_pylist()):
            new_rows.append(
                {
                    "episode_index": episode,
                    "frame_index": frame_index,
                    "timestamp": timestamp,
                    "advantage": 1.0,
                    "advantage_valid": 1,
                    "event_score": 1.0,
                    "event_valid": 1,
                    "is_recovery": 0,
                    "failure_type_id": 0,
                    "label_confidence": 1.0,
                    "event_id": "",
                    "hand": "",
                    "phase": "normal_one_shot_action",
                    "attempt": 1,
                    "right_redescent": 0,
                }
            )
    sidecar = pa.concat_tables([sidecar, pa.Table.from_pylist(new_rows, schema=sidecar.schema)])
    pq.write_table(sidecar, sidecar_path)

    source_info = json.loads((source_root / "meta/info.json").read_text(encoding="utf-8"))
    current_info = json.loads((ROOT / "meta/info.json").read_text(encoding="utf-8"))
    for name in LABEL_COLUMNS:
        source_info["features"][name] = current_info["features"][name]
    (ROOT / "meta/info.json").write_text(json.dumps(source_info, ensure_ascii=False, indent=4), encoding="utf-8")
    shutil.copy2(source_root / "meta/tasks.parquet", ROOT / "meta/tasks.parquet")
    shutil.copy2(source_root / "meta/stats.json", ROOT / "meta/stats.json")
    shutil.copy2(source_root / "conversion_quality_report.json", ROOT / "conversion_quality_report.json")

    source_episodes = pq.read_table(source_root / "meta/episodes/chunk-000/file-000.parquet")
    current_episodes = pq.read_table(EPISODE_META)
    for field in current_episodes.schema:
        if field.name not in source_episodes.column_names:
            source_episodes = source_episodes.append_column(field, pa.nulls(source_episodes.num_rows, type=field.type))
    pq.write_table(source_episodes, EPISODE_META)

    source_ids = (
        "20260803_141007_045842",
        "20260803_171756_767287",
        "20260804_114502_714806",
        "20260804_115330_347984",
    )
    manifest_path = ROOT / "label_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for episode, source_id in enumerate(source_ids, start=6):
        manifest["episodes"][str(episode)] = {
            "source_episode_id": source_id,
            "candidate_status": "three_camera_and_joint_trajectory_audited",
            "events": [],
        }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_path = ROOT / "label_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for episode, source_id in enumerate(source_ids, start=6):
        summary["episodes"].append({"episode_index": episode, "source_episode_id": source_id, "events": []})
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    direct_path = ROOT / "labels/direct_annotation_manifest.json"
    direct = json.loads(direct_path.read_text(encoding="utf-8"))
    direct["episodes"] = len(source_paths)
    direct["frames"] = sum(pq.read_metadata(path).num_rows for path in source_paths)
    direct_path.write_text(json.dumps(direct, ensure_ascii=False, indent=2), encoding="utf-8")


def event_mask(episodes: np.ndarray, timestamps: np.ndarray, event: dict) -> np.ndarray:
    return (
        (episodes == int(event["episode_index"]))
        & (timestamps >= float(event["start_sec"]))
        & (timestamps < float(event["end_sec"]))
    )


def apply_training_overrides(table: pa.Table, event_score: np.ndarray) -> tuple[pa.Table, np.ndarray]:
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    episodes = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    failure_type = np.asarray(table["failure_type_id"].to_pylist(), dtype=np.int64)
    confidence = np.asarray(table["label_confidence"].to_pylist(), dtype=np.float32)
    recovery = np.asarray(table["is_recovery"].to_pylist(), dtype=np.int64)
    for event in AUDIT_OVERRIDES:
        mask = event_mask(episodes, timestamps, event)
        event_score[mask] = float(event["score"])
        failure_type[mask] = int(event["failure_type_id"])
        confidence[mask] = float(event["confidence"])
        recovery[mask] = int(event["is_recovery"])
    table = replace(table, "failure_type_id", failure_type)
    table = replace(table, "label_confidence", confidence)
    table = replace(table, "is_recovery", recovery)
    return table, event_score


def rewrite_training_parquets() -> list[pa.Table]:
    tables: list[pa.Table] = []
    for path in sorted(DATA_DIR.glob("file-*.parquet")):
        table = pq.read_table(path)
        event_score = binary(table["event_score"].to_pylist())
        table, event_score = apply_training_overrides(table, event_score)
        # Binary RECAP labels the action being demonstrated at this frame.  Do not
        # propagate an earlier failure into the subsequent correct recovery action.
        advantage = event_score.copy()
        table = replace(table, "advantage", advantage)
        table = replace(table, "advantage_score", advantage)
        table = replace(table, "event_score", event_score)
        pq.write_table(table, path)
        tables.append(table)
    if not tables:
        raise RuntimeError(f"no parquet files found under {DATA_DIR}")
    return tables


def rewrite_frame_sidecar() -> pa.Table:
    path = ROOT / "labels/frame_labels.parquet"
    table = pq.read_table(path)
    event_score = binary(table["event_score"].to_pylist())
    episodes = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    for event in AUDIT_OVERRIDES:
        mask = event_mask(episodes, timestamps, event)
        event_score[mask] = float(event["score"])
        updates = {
            "is_recovery": int(event["is_recovery"]),
            "failure_type_id": int(event["failure_type_id"]),
            "label_confidence": float(event["confidence"]),
            "event_id": event["id"],
            "hand": event["hand"],
            "phase": event["phase"],
            "attempt": int(event["attempt"]),
            "right_redescent": int(event["right_redescent"]),
        }
        for name, value in updates.items():
            values = np.asarray(table[name].to_pylist(), dtype=object)
            values[mask] = value
            table = replace(table, name, values)
    table = replace(table, "advantage", event_score)
    table = replace(table, "event_score", event_score)
    pq.write_table(table, path)
    return table


def rewrite_events_csv() -> None:
    path = ROOT / "labels/events.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0]) if rows else []
    for row in rows:
        row["advantage"] = "1.0" if int(row.get("recovery", "0")) == 1 else "0.0"
        revision = EVENT_REVISIONS.get((int(row["episode_index"]), row["event_id"]))
        if revision:
            for name, value in revision.items():
                row[name] = str(value)
    override_ids = {event["id"] for event in AUDIT_OVERRIDES} | REPLACED_EVENT_IDS
    rows = [row for row in rows if row["event_id"] not in override_ids]
    for event in AUDIT_OVERRIDES:
        rows.append(
            {
                "episode_index": str(event["episode_index"]),
                "source_episode_id": event["source_episode_id"],
                "event_id": event["id"],
                "start_sec": str(event["start_sec"]),
                "end_sec": str(event["end_sec"]),
                "advantage": str(event["score"]),
                "valid": "1" if event["valid"] else "0",
                "failure_type_id": str(event["failure_type_id"]),
                "confidence": str(event["confidence"]),
                "evidence": event["evidence"],
                "hand": event["hand"],
                "phase": event["phase"],
                "attempt": str(event["attempt"]),
                "recovery": "1" if event["is_recovery"] else "0",
                "right_redescent": str(event["right_redescent"]),
            }
        )
    rows.sort(key=lambda row: (int(row["episode_index"]), float(row["start_sec"])))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rewrite_manifests(tables: list[pa.Table]) -> None:
    path = ROOT / "label_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 3
    manifest["description"] = (
        "Traditional binary RECAP: correct actions are 1, including correctly executed recovery "
        "actions; only frames where an error or incomplete action occurs are 0."
    )
    manifest["score_bins"] = [0.0, 1.0]
    manifest["default_event_score"] = 1.0
    manifest["binary_rule"] = {
        "positive": "correct action execution, including correct recovery actions",
        "negative": "frames where an error or incomplete action actually occurs",
        "prompt_alignment": "frame-local event label; recovery is not overwritten by the preceding error",
    }
    manifest.setdefault("failure_types", {})["5"] = "offcenter_grasp_and_incomplete_target_placement"
    manifest["failure_types"]["6"] = "parcel_falls_without_effective_right_press_push"
    manifest["failure_types"]["7"] = "multiple_parcels_grasped_in_single_attempt"
    manifest["failure_types"]["9"] = "post_release_contact_or_entangled_exit"
    manifest["failure_types"]["10"] = "empty_grasp_no_object_acquired"
    manifest["failure_types"]["11"] = "human_setup_not_robot_demonstration"
    manifest["episodes"]["3"]["candidate_status"] = "user_confirmed_and_three_camera_audited"
    override_ids = {event["id"] for event in AUDIT_OVERRIDES} | REPLACED_EVENT_IDS
    for episode_index, episode in manifest["episodes"].items():
        revised_events = []
        for event in episode.get("events", []):
            if event["id"] in override_ids:
                continue
            revision = EVENT_REVISIONS.get((int(episode_index), event["id"]))
            if revision:
                event.update(revision)
            revised_events.append(event)
        revised_events.extend(
            {
                key: value
                for key, value in override.items()
                if key not in {"episode_index", "source_episode_id", "hand", "phase", "attempt", "right_redescent"}
            }
            for override in AUDIT_OVERRIDES
            if int(override["episode_index"]) == int(episode_index)
        )
        revised_events.sort(key=lambda event: float(event["start_sec"]))
        episode["events"] = revised_events
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    direct_path = ROOT / "labels/direct_annotation_manifest.json"
    direct = json.loads(direct_path.read_text(encoding="utf-8"))
    direct["schema_version"] = 4
    direct["annotation_mode"] = "direct_manual_event_windows_binary_recap"
    direct["score_bins"] = [0.0, 1.0]
    direct["binary_rule"] = manifest["binary_rule"]
    direct["right_redescent_rule"]["score"] = 1.0
    direct.get("files", {}).pop("problem_clips", None)
    direct_path.write_text(json.dumps(direct, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_path = ROOT / "label_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["schema_version"] = 2
    summary["source_dataset"] = "/home/fiveages/data/recap"
    summary["output_dataset"] = str(ROOT)
    summary["alignment_rule"] = "frame-local binary event label; correct recovery frames remain 1"
    for item, table in zip(summary["episodes"], tables):
        counts = Counter(int(v) for v in table["advantage"].to_pylist())
        item["prompt_score_counts"] = {str(key): counts[key] for key in (0, 1)}
        timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        episode_events = manifest["episodes"][str(item["episode_index"])].get("events", [])
        item["events"] = [
            {
                "id": event["id"],
                "start_sec": event["start_sec"],
                "end_sec": event["end_sec"],
                "matched_frames": int(
                    np.sum((timestamps >= event["start_sec"]) & (timestamps < event["end_sec"]))
                ),
                "score": event["score"],
                "valid": event.get("valid", True),
            }
            for event in episode_events
        ]
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def rewrite_stats(tables: list[pa.Table]) -> None:
    dataset_stats_path = ROOT / "meta/stats.json"
    dataset_stats = json.loads(dataset_stats_path.read_text(encoding="utf-8"))
    for name in LABEL_COLUMNS:
        values = np.concatenate([np.asarray(table[name].to_pylist()) for table in tables])
        dataset_stats[name] = stats(values)
    dataset_stats_path.write_text(json.dumps(dataset_stats, ensure_ascii=False, indent=4), encoding="utf-8")

    episodes = pq.read_table(EPISODE_META)
    for name in LABEL_COLUMNS:
        per_episode = [stats(np.asarray(table[name].to_pylist())) for table in tables]
        for stat_name in STAT_NAMES:
            column = f"stats/{name}/{stat_name}"
            index = episodes.schema.get_field_index(column)
            if index < 0:
                raise KeyError(f"missing episode statistics column: {column}")
            values = [item[stat_name] for item in per_episode]
            episodes = episodes.set_column(
                index, column, pa.array(values, type=episodes.schema.field(index).type)
            )
    pq.write_table(episodes, EPISODE_META)


def write_readme() -> None:
    (ROOT / "README.md").write_text(
        """# 传统二值 RECAP 标注数据（0/1）

这是 `recap_all_labeled` 的二值训练版本，机器人观测、action 和三个相机视频没有改动。

- `advantage=1`：当前动作正确，包括正确执行的补抓、补推等修复动作。
- `advantage=0`：当前帧正在发生抓错、未到位、掉落、漏动作等错误。
- `event_score` 与 `advantage` 使用相同的逐帧二值语义。
- 错误结束后进入正确修复阶段，标签立即恢复为 1，不让前面的错误覆盖修复动作。
- `is_recovery`、`failure_type_id`、`attempt` 和 `right_redescent` 仍保留，仅用于诊断，不改变二值训练标签。
- Episode 0 的 `0.00–6.50s` 已按三相机复核修正为 0：偏斜抓取、偏位放置并且推送未到目标位置。
- Episode 2 的两次“右手未到位、包裹靠重力掉落”动作已修正为 0；不能用最终掉落替代有效按推。
- Episode 3 的多包裹抓取和无效传送（`14.27–22.30s`）已修正为 0；任务要求一次只处理一个包裹。
- Episode 5 的释放后再次碰撞（`14.73–15.20s`）和 53 秒附近未干净脱离包裹堆
  （`52.67–54.40s`）已修正为 0；后续正常搬运/推送仍为 1。
- Episode 5 的人工布置（`0.00–6.50s`）不作为正确机器人示范；`9.13–10.43s`
  已按三相机与夹爪轨迹确认为空抓。`10.43s` 起的重新下探是正确修复，恢复为 1。
- Episode 6 的第一次下探（`21.45–22.65s`）没有取得包裹，标为 0；随后重新定位、
  补抓和有效推送（`22.65–26.00s`）是正确恢复，标为 1。
- Episode 7 的 `29.17–30.10s` 与 Episode 9 的 `37.47–38.50s` 中，右手没有建立
  有效接触，包裹靠斜面自行滑落，标为 0；之后新的正确单件周期恢复为 1。
- Episode 8 已逐次检查十次抓取和对应右手接触，未发现空抓、掉包、多件抓取或漏推，全部为 1。

训练直接读取 `data/chunk-000/file-*.parquet` 中的 `advantage`。所有训练分数严格属于 `{0, 1}`。

`labels/frame_labels.parquet` 是按 `(episode_index, frame_index)` 连接的完整旁路标签；
`review/annotated_videos/` 是十条三相机二值标注视频。

## CVT 兼容训练输出

- `/home/fiveages/data/recap_data`：成功数据，`advantage` 全为 1。
- `/home/fiveages/data/fail_data`：问题数据，错误帧为 0，正常及正确修复帧为 1。
- 两个目录均保持原 cvt 的 `data/`、`meta/`、`videos/` 结构，只增加一个 `int8 advantage` 数据列。

FluxVLA 训练使用 `EpisodeMetadataPrompter(training=True, use_advantage=True)`；推理使用
`EpisodeMetadataPrompter(training=False, desired_advantage=True, use_advantage=True)`。
数据中存 0/1，Prompter 自动生成 `Advantage: false.` / `Advantage: true.`。

一键交互导出运行 `./run_recap_pipeline.sh`，可自行填写输入/输出路径并选择是否生成 Prompt 配置。
""",
        encoding="utf-8",
    )


def ass_time(seconds: float) -> str:
    centiseconds = max(0, int(round(seconds * 100)))
    hours, rem = divmod(centiseconds, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def ass_escape(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def write_ass(episode: int, rows: list[dict], source_id: str, path: Path) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 720
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Label,Noto Sans CJK SC,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&H98000000,0,0,0,0,100,100,0,0,3,2,0,2,24,24,18,1
Style: Header,Noto Sans CJK SC,28,&H00FFFFFF,&H00FFFFFF,&H00000000,&H88000000,0,0,0,0,100,100,0,0,3,1,0,8,20,20,490,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    end_all = float(rows[-1]["timestamp"]) + 1.0 / FPS
    lines = [
        f"Dialogue: 0,0:00:00.00,{ass_time(end_all)},Header,,0,0,0,,"
        f"Episode {episode} | Source {source_id} | 传统 RECAP：正确动作（含修复）=1，实际错误部分=0"
    ]
    keys = ("advantage", "event_score", "is_recovery", "failure_type_id", "phase", "attempt", "right_redescent")
    start = 0
    for index in range(1, len(rows) + 1):
        changed = index == len(rows) or any(rows[index][key] != rows[start][key] for key in keys)
        if not changed:
            continue
        row = rows[start]
        label = int(row["advantage"])
        event = int(row["event_score"])
        recovery = int(row["is_recovery"])
        color = "&H0000E676&" if label == 1 else "&H002020FF&"
        if label == 1 and recovery:
            reason = "正确修复动作：虽然是二次尝试，但当前动作本身正确，因此标 1"
        elif label == 1:
            reason = "正确动作：当前动作执行正确，标 1"
        elif int(row["failure_type_id"]) == EP0_INITIAL_ERROR["failure_type_id"]:
            reason = "错误：抓取偏斜、放置偏位，且推送未到目标位置，标 0"
        elif int(row["failure_type_id"]) == 6:
            reason = "错误：右手未形成有效按推，包裹只是靠重力掉落，标 0"
        elif int(row["failure_type_id"]) == 7:
            reason = "错误：一次抓取/传送了多个包裹，违反单件任务语义，标 0"
        elif int(row["failure_type_id"]) == 9:
            reason = "错误：夹取/释放后没有干净脱离，挂带或再次碰撞并改变包裹状态，标 0"
        elif int(row["failure_type_id"]) == 10:
            reason = "错误：左手闭合后没有抓到包裹，属于空抓，标 0"
        elif int(row["failure_type_id"]) == 11:
            reason = "非机器人任务动作：人工整理数据不作为正确示范，标 0"
        elif event == 0:
            reason = "错误或未一次到位：当前事件标 0"
        else:
            reason = "错误动作：标 0"
        start_sec = float(rows[start]["timestamp"])
        end_sec = float(rows[index]["timestamp"]) if index < len(rows) else end_all
        detail = (
            f"event={event} | recovery={recovery} | attempt={int(row['attempt'])} | "
            f"right_redescent={int(row['right_redescent'])} | phase={ass_escape(row['phase'])}"
        )
        lines.append(
            f"Dialogue: 0,{ass_time(start_sec)},{ass_time(end_sec)},Label,,0,0,0,,"
            f"{{\\b1\\c{color}}}RECAP Advantage={label}{{\\r}}  （当前动作标签）"
            f"\\N{detail}\\N{reason}"
        )
        start = index
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def generate_review_videos(sidecar: pa.Table, manifest: dict) -> None:
    output = ROOT / "review/annotated_videos"
    output.mkdir(parents=True, exist_ok=True)
    all_rows = sidecar.to_pylist()
    with tempfile.TemporaryDirectory(prefix="recap_binary_ass_") as temp_dir:
        for episode in sorted(int(key) for key in manifest["episodes"]):
            rows = [row for row in all_rows if int(row["episode_index"]) == episode]
            rows.sort(key=lambda row: int(row["frame_index"]))
            source_id = manifest["episodes"][str(episode)]["source_episode_id"]
            ass_path = Path(temp_dir) / f"episode-{episode:03d}_labels.ass"
            video_path = output / f"episode-{episode:03d}_annotated.mp4"
            write_ass(episode, rows, source_id, ass_path)
            inputs = [
                ROOT / f"videos/{camera}/chunk-000/file-{episode:03d}.mp4"
                for camera in (
                    "observation.images.base_0_rgb",
                    "observation.images.left_wrist_0_rgb",
                    "observation.images.right_wrist_0_rgb",
                )
            ]
            command = ["ffmpeg", "-y", "-loglevel", "error"]
            for item in inputs:
                command.extend(["-i", str(item)])
            filter_graph = (
                f"[0:v][1:v][2:v]hstack=inputs=3[stack];"
                f"[stack]pad=1920:720:0:0:black[canvas];"
                f"[canvas]ass='{ass_path}':fontsdir='/usr/share/fonts/opentype/noto'[out]"
            )
            command.extend(
                ["-filter_complex", filter_graph, "-map", "[out]", "-an", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", str(video_path)]
            )
            subprocess.run(command, check=True)
            print(f"rendered {video_path.name}")


def verify(tables: list[pa.Table], sidecar: pa.Table) -> dict:
    advantages = np.concatenate([np.asarray(table["advantage"].to_pylist()) for table in tables])
    events = np.concatenate([np.asarray(table["event_score"].to_pylist()) for table in tables])
    recoveries = np.concatenate([np.asarray(table["is_recovery"].to_pylist()) for table in tables])
    for name, values in (("advantage", advantages), ("event_score", events)):
        unique = set(float(item) for item in np.unique(values))
        if not unique <= {0.0, 1.0}:
            raise AssertionError(f"{name} contains non-binary values: {sorted(unique)}")
    if np.any(advantages[recoveries == 1] != 1):
        raise AssertionError("correct recovery frames must have advantage=1")
    ep0 = tables[0]
    ep0_timestamps = np.asarray(ep0["timestamp"].to_pylist(), dtype=np.float64)
    ep0_advantage = np.asarray(ep0["advantage"].to_pylist(), dtype=np.float32)
    initial_error = (
        (ep0_timestamps >= EP0_INITIAL_ERROR["start_sec"])
        & (ep0_timestamps < EP0_INITIAL_ERROR["end_sec"])
    )
    if np.any(ep0_advantage[initial_error] != 0):
        raise AssertionError("Episode 0 initial off-center/incomplete action must be labeled 0")
    audited_windows = {}
    for event in AUDIT_OVERRIDES:
        episode = int(event["episode_index"])
        timestamps = np.asarray(tables[episode]["timestamp"].to_pylist(), dtype=np.float64)
        values = np.asarray(tables[episode]["advantage"].to_pylist(), dtype=np.float32)
        mask = (timestamps >= event["start_sec"]) & (timestamps < event["end_sec"])
        if not np.any(mask) or np.any(values[mask] != float(event["score"])):
            raise AssertionError(f"audited window was not applied: {event['id']}")
        audited_windows[event["id"]] = {
            "episode_index": episode,
            "window_sec": [event["start_sec"], event["end_sec"]],
            "matched_frames": int(np.sum(mask)),
            "advantage": int(event["score"]),
        }
    side_values = set(float(item) for item in sidecar["advantage"].to_pylist())
    if not side_values <= {0.0, 1.0}:
        raise AssertionError(f"sidecar contains non-binary values: {sorted(side_values)}")
    counts = Counter(int(item) for item in advantages)
    report = {
        "episodes": len(tables),
        "frames": int(len(advantages)),
        "advantage_counts": {"0": counts[0], "1": counts[1]},
        "recovery_frames": int(np.sum(recoveries == 1)),
        "recovery_frames_labeled_one": int(np.sum(advantages[recoveries == 1] == 1)),
        "episode_0_initial_error_window_sec": [
            EP0_INITIAL_ERROR["start_sec"],
            EP0_INITIAL_ERROR["end_sec"],
        ],
        "episode_0_initial_error_frames_labeled_zero": int(
            np.sum(ep0_advantage[initial_error] == 0)
        ),
        "audited_windows": audited_windows,
        "verified": True,
    }
    (ROOT / "binary_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, help="optional complete 10-episode CVT dataset")
    parser.add_argument("--render-videos", action="store_true", help="render all annotated review videos")
    args = parser.parse_args()

    if args.source_root:
        import_missing_episodes(args.source_root.resolve())
    tables = rewrite_training_parquets()
    sidecar = rewrite_frame_sidecar()
    rewrite_events_csv()
    rewrite_manifests(tables)
    rewrite_stats(tables)
    write_readme()
    report = verify(tables, sidecar)
    if args.render_videos:
        manifest = json.loads((ROOT / "label_manifest.json").read_text(encoding="utf-8"))
        generate_review_videos(sidecar, manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
