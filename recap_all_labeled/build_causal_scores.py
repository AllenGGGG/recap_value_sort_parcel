#!/usr/bin/env python3
"""Build the audited -1..1 causal RECAP labels and review videos.

``event_score`` is frame-local action quality. ``advantage`` is aligned with
the future action chunk generated from the current observation: the minimum
event score in frames t+1..t+50.  This keeps a correct recovery positive while
preventing a chunk containing a real error from being prompted as high quality.
"""

from __future__ import annotations

import argparse
import csv
import json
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
ACTION_HORIZON = 50
SCORE_BINS = (-1.0, -0.5, 0.0, 0.5, 1.0)
STAT_NAMES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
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

FAILURE_TYPES = {
    "0": "none",
    "1": "grasp_then_drop_or_premature_release",
    "2": "left_attempt_without_right_press_push",
    "3": "incomplete_push_requires_retry",
    "4": "edge_grasp_unstable_or_off_center",
    "5": "offcenter_grasp_and_incomplete_target_placement",
    "6": "parcel_falls_without_effective_right_press_push",
    "7": "multiple_parcels_grasped_in_single_attempt",
    "8": "safe_reset_without_task_progress",
    "9": "post_release_contact_or_entangled_exit",
    "10": "empty_grasp_no_object_acquired",
    "11": "human_setup_not_robot_demonstration",
}


def event(
    event_id: str,
    start: float,
    end: float,
    score: float,
    failure: int,
    confidence: float,
    evidence: str,
    hand: str,
    phase: str,
    attempt: int = 1,
    recovery: bool = False,
    right_redescent: int = 0,
) -> dict:
    return {
        "id": event_id,
        "start_sec": start,
        "end_sec": end,
        "score": score,
        "valid": True,
        "is_recovery": recovery,
        "failure_type_id": failure,
        "confidence": confidence,
        "evidence": evidence,
        "hand": hand,
        "phase": phase,
        "attempt": attempt,
        "right_redescent": right_redescent,
    }


EPISODES = {
    0: {
        "source_episode_id": "20260725_162937_433655",
        "events": [
            event(
                "ep0_initial_offcenter_grasp_incomplete_placement",
                0.0, 6.5, -0.5, 5, 0.99,
                "The initial parcel is grasped off-center, placed diagonally, and the push does not reach the target.",
                "bimanual", "offcenter_grasp_incomplete_placement_and_push",
            ),
            event(
                "ep0_edge_grasp_1", 10.9, 11.9, -0.5, 4, 0.94,
                "Left fingers hold only the parcel edge/seam; the grasp is unstable and off-center.",
                "left", "left_edge_grasp_unstable",
            ),
            event(
                "ep0_premature_release_drop_1", 11.9, 13.3, -1.0, 1, 0.97,
                "The edge grasp is lost and the parcel is released before transfer.",
                "left", "left_grasp_drop_or_premature_release",
            ),
            event(
                "ep0_regrasp_recovery_1", 13.3, 17.3, 0.5, 0, 0.96,
                "Correct regrasp and completed transfer; useful recovery but not one-shot.",
                "bimanual", "retry_recovery", attempt=2, recovery=True,
            ),
        ],
    },
    1: {
        "source_episode_id": "20260725_163040_633466",
        "events": [
            event(
                "ep1_missing_right_push_1", 1.5, 4.85, -1.0, 2, 0.95,
                "The left attempt proceeds while the right wrist remains outside the parcel workspace.",
                "right", "right_press_push_missing",
            ),
            event(
                "ep1_retry_recovery_1", 4.85, 8.9, 0.5, 0, 0.95,
                "A new acquisition obtains right contact and completes the push.",
                "bimanual", "retry_recovery", attempt=2, recovery=True,
            ),
        ],
    },
    2: {
        "source_episode_id": "20260725_163133_933798",
        "events": [
            event(
                "ep2_gravity_drop_without_effective_push_1", 3.67, 5.37, -1.0, 6, 0.96,
                "The right hand never forms a stable press/push; the parcel leaves through gravity rather than controlled transfer.",
                "right", "right_push_not_in_place_gravity_drop",
            ),
            event(
                "ep2_gravity_drop_without_effective_push_2", 8.67, 10.17, -1.0, 6, 0.96,
                "A second parcel falls without the required right-hand controlled contact to the edge.",
                "right", "right_push_not_in_place_gravity_drop",
            ),
            event(
                "ep2_incomplete_push_1", 13.9, 15.6, -0.5, 3, 0.96,
                "The push semantics are correct, but the first push is incomplete and requires another action.",
                "right", "right_first_push_incomplete",
            ),
            event(
                "ep2_push_recovery_1", 15.6, 17.3, 0.5, 0, 0.96,
                "The right-hand re-descent correctly completes the transfer.",
                "right", "right_redescent_push_recovery", attempt=2, recovery=True, right_redescent=1,
            ),
            event(
                "ep2_incomplete_push_2", 19.9, 21.7, -0.5, 3, 0.95,
                "The second first-push attempt is incomplete and needs a follow-up push.",
                "right", "right_first_push_incomplete",
            ),
            event(
                "ep2_push_recovery_2", 21.7, 23.3, 0.5, 0, 0.95,
                "The follow-up right-hand push correctly completes the transfer.",
                "right", "right_redescent_push_recovery", attempt=2, recovery=True, right_redescent=1,
            ),
        ],
    },
    3: {
        "source_episode_id": "20260801_152030_399491",
        "candidate_status": "user_confirmed_and_three_camera_audited",
        "events": [
            event(
                "ep3_short_grasp_no_push_1", 7.77, 14.27, -1.0, 1, 0.94,
                "A short/failed grasp is followed by immediate reacquisition and lacks the required right transfer.",
                "left", "left_grasp_drop_or_premature_release",
            ),
            event(
                "ep3_multi_parcel_grasp_invalid_transfer_1", 14.27, 22.30, -1.0, 7, 0.98,
                "The left hand lifts multiple white parcels; the right hand is initially absent and later contacts the stacked parcels.",
                "bimanual", "multiple_parcels_grasped_and_invalid_transfer", attempt=2,
            ),
            event(
                "ep3_safe_reset_after_multi_parcel_1", 22.30, 25.77, 0.0, 8, 0.95,
                "Safe reset/repositioning after the invalid multi-parcel attempt; no task progress yet.",
                "bimanual", "safe_reset_after_invalid_attempt", attempt=2, recovery=True,
            ),
            event(
                "ep3_short_grasp_no_push_2", 25.77, 29.27, -1.0, 1, 0.92,
                "Another parcel attempt has almost no required right-arm transfer and is followed by reacquisition.",
                "left", "left_grasp_drop_or_premature_release",
            ),
            event(
                "ep3_recovery_2", 29.27, 36.57, 0.5, 0, 0.90,
                "The follow-up single-parcel acquisition contains the required right-arm transfer.",
                "bimanual", "retry_recovery", attempt=2, recovery=True,
            ),
        ],
    },
    4: {
        "source_episode_id": "20260801_152214_699565",
        "events": [
            event("ep4_missing_right_push_1", 7.4, 10.7, -1.0, 2, 0.94,
                  "Left parcel handling occurs with no effective right press/push.", "right", "right_press_push_missing"),
            event("ep4_missing_right_push_2", 24.6, 27.7, -1.0, 2, 0.93,
                  "A second left attempt has no effective right press/push.", "right", "right_press_push_missing"),
            event("ep4_missing_right_push_3", 38.9, 43.8, -1.0, 2, 0.92,
                  "A long left hold occurs while the right wrist remains outside the parcel workspace.", "right", "right_press_push_missing"),
        ],
    },
    5: {
        "source_episode_id": "20260801_152323_533309",
        "events": [
            event(
                "ep5_human_setup_not_robot_action", 0.0, 6.50, 0.0, 11, 0.99,
                "A person arranges parcels while the robot is not executing the sorting task.",
                "none", "human_setup_not_robot_demonstration", attempt=0,
            ),
            event(
                "ep5_empty_grasp_no_object_acquired_1", 9.13, 10.43, -0.5, 10, 0.99,
                "The left gripper closes but returns without acquiring or transferring a parcel.",
                "left", "left_empty_grasp_no_object_acquired",
            ),
            event(
                "ep5_retry_recovery_1", 10.43, 14.73, 0.5, 0, 0.97,
                "The left hand correctly re-descends, acquires one parcel, and transfers it after the empty grasp.",
                "left", "empty_grasp_recovery_reapproach_and_transfer", attempt=2, recovery=True,
            ),
            event(
                "ep5_post_release_exit_contact_1", 14.73, 15.20, -0.5, 9, 0.97,
                "After release, the left hand fails to lift clear, contacts the parcel again, and changes its pose.",
                "left", "post_release_exit_contact_changes_parcel_pose", attempt=2,
            ),
            event(
                "ep5_retry_recovery_1_continued", 15.20, 17.43, 0.5, 0, 0.92,
                "The right hand correctly completes the recovery push after the exit-contact error ends.",
                "right", "retry_recovery_continued", attempt=2, recovery=True,
            ),
            event(
                "ep5_entangled_edge_extraction_around_53s", 52.67, 54.40, -0.5, 9, 0.94,
                "The left gripper extracts the black parcel through an overlapping edge and does not cleanly disengage it from the pile.",
                "left", "entangled_edge_extraction_not_cleanly_disengaged",
            ),
        ],
    },
}


def replace(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise KeyError(f"missing column: {name}")
    return table.set_column(index, name, pa.array(values, type=table.schema.field(index).type))


def scalar_stats(values: np.ndarray) -> dict[str, list[float | int]]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": [float(np.min(values))], "max": [float(np.max(values))],
        "mean": [float(np.mean(values))], "std": [float(np.std(values))],
        "count": [int(len(values))], "q01": [float(np.quantile(values, 0.01))],
        "q10": [float(np.quantile(values, 0.10))], "q50": [float(np.quantile(values, 0.50))],
        "q90": [float(np.quantile(values, 0.90))], "q99": [float(np.quantile(values, 0.99))],
    }


def future_chunk_min(event_score: np.ndarray) -> np.ndarray:
    result = np.empty_like(event_score)
    for index in range(len(event_score)):
        future = event_score[index + 1 : min(index + 1 + ACTION_HORIZON, len(event_score))]
        result[index] = np.min(future) if len(future) else event_score[index]
    return result


def build_tables() -> list[pa.Table]:
    tables = []
    for path in sorted(DATA_DIR.glob("file-*.parquet")):
        table = pq.read_table(path)
        episode = int(table["episode_index"][0].as_py())
        timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        size = len(timestamps)
        event_score = np.ones(size, dtype=np.float32)
        recovery = np.zeros(size, dtype=np.int64)
        failure = np.zeros(size, dtype=np.int64)
        confidence = np.ones(size, dtype=np.float32)
        for item in EPISODES[episode]["events"]:
            mask = (timestamps >= item["start_sec"]) & (timestamps < item["end_sec"])
            event_score[mask] = item["score"]
            recovery[mask] = int(item["is_recovery"])
            failure[mask] = item["failure_type_id"]
            confidence[mask] = item["confidence"]
        advantage = future_chunk_min(event_score)
        values = {
            "advantage": advantage,
            "advantage_score": advantage,
            "advantage_valid": np.ones(size, dtype=np.int64),
            "event_score": event_score,
            "event_valid": np.ones(size, dtype=np.int64),
            "is_recovery": recovery,
            "failure_type_id": failure,
            "label_confidence": confidence,
        }
        for name, array in values.items():
            table = replace(table, name, array)
        pq.write_table(table, path)
        tables.append(table)
    if len(tables) != len(EPISODES):
        raise RuntimeError(f"expected {len(EPISODES)} episode parquets, got {len(tables)}")
    return tables


def event_for(episode: int, timestamp: float) -> dict | None:
    return next(
        (item for item in EPISODES[episode]["events"] if item["start_sec"] <= timestamp < item["end_sec"]),
        None,
    )


def build_sidecar_and_csv(tables: list[pa.Table]) -> pa.Table:
    rows = []
    event_rows = []
    for episode, metadata in EPISODES.items():
        for item in metadata["events"]:
            event_rows.append({
                "episode_index": episode, "source_episode_id": metadata["source_episode_id"],
                "event_id": item["id"], "start_sec": item["start_sec"], "end_sec": item["end_sec"],
                "event_score": item["score"], "valid": int(item["valid"]),
                "failure_type_id": item["failure_type_id"], "confidence": item["confidence"],
                "evidence": item["evidence"], "hand": item["hand"], "phase": item["phase"],
                "attempt": item["attempt"], "recovery": int(item["is_recovery"]),
                "right_redescent": item["right_redescent"],
            })
    event_rows.sort(key=lambda row: (row["episode_index"], row["start_sec"]))
    with (ROOT / "labels/events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(event_rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(event_rows)

    for table in tables:
        for row in table.to_pylist():
            episode = int(row["episode_index"]); timestamp = float(row["timestamp"])
            item = event_for(episode, timestamp)
            rows.append({
                "episode_index": episode, "frame_index": int(row["frame_index"]), "timestamp": timestamp,
                "advantage": float(row["advantage"]), "advantage_valid": int(row["advantage_valid"]),
                "event_score": float(row["event_score"]), "event_valid": int(row["event_valid"]),
                "is_recovery": int(row["is_recovery"]), "failure_type_id": int(row["failure_type_id"]),
                "label_confidence": float(row["label_confidence"]),
                "event_id": item["id"] if item else "", "hand": item["hand"] if item else "none",
                "phase": item["phase"] if item else "normal", "attempt": item["attempt"] if item else 1,
                "right_redescent": item["right_redescent"] if item else 0,
            })
    schema = pa.schema([
        ("episode_index", pa.int64()), ("frame_index", pa.int64()), ("timestamp", pa.float32()),
        ("advantage", pa.float32()), ("advantage_valid", pa.int64()), ("event_score", pa.float32()),
        ("event_valid", pa.int64()), ("is_recovery", pa.int64()), ("failure_type_id", pa.int64()),
        ("label_confidence", pa.float32()), ("event_id", pa.string()), ("hand", pa.string()),
        ("phase", pa.string()), ("attempt", pa.int8()), ("right_redescent", pa.int8()),
    ])
    sidecar = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(sidecar, ROOT / "labels/frame_labels.parquet")
    return sidecar


def write_manifests_and_summary(tables: list[pa.Table]) -> dict:
    manifest = {
        "schema_version": 4,
        "description": "Causal, ordinal -1..1 RECAP labels prioritizing one-shot completion while preserving positive recovery examples.",
        "score_bins": list(SCORE_BINS), "action_horizon_frames": ACTION_HORIZON,
        "default_event_score": 1.0, "failure_types": FAILURE_TYPES,
        "scoring_policy": {
            "1.0": "single parcel, valid causal contact, one-shot completion, preferred placement quality (q>=0.75)",
            "0.5": "correct task-completing recovery, or one-shot completion with acceptable non-preferred placement (0.5<=q<0.75)",
            "0.0": "safe reset/repositioning with no task progress and no harmful action",
            "-0.5": "correct task semantics but incomplete/low-quality execution that requires a retry",
            "-1.0": "semantic or causal violation: wrong/missing hand, uncontrolled gravity fall, drop, or multiple parcels",
            "causal_gate": "terminal outcome never overrides missing controlled contact or the one-parcel constraint",
        },
        "prompt_alignment": "advantage[t] = min(event_score[t+1:t+51]); event_score is frame-local",
        "episodes": {str(index): metadata for index, metadata in EPISODES.items()},
    }
    (ROOT / "label_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "schema_version": 2, "source_dataset": "/home/fiveages/data/recap",
        "output_dataset": str(ROOT), "action_horizon_frames": ACTION_HORIZON,
        "alignment_rule": "minimum frame-local event score in future 50-frame action chunk (t+1..t+50)",
        "episodes": [],
    }
    for episode, table in enumerate(tables):
        timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        counts = Counter(float(value) for value in table["advantage"].to_pylist())
        summary["episodes"].append({
            "episode_index": episode, "source_episode_id": EPISODES[episode]["source_episode_id"],
            "frames": table.num_rows, "prompt_score_counts": {str(key): counts[key] for key in SCORE_BINS},
            "events": [{
                "id": item["id"], "start_sec": item["start_sec"], "end_sec": item["end_sec"],
                "matched_frames": int(np.sum((timestamps >= item["start_sec"]) & (timestamps < item["end_sec"]))),
                "score": item["score"], "valid": item["valid"],
            } for item in EPISODES[episode]["events"]],
        })
    (ROOT / "label_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    direct = {
        "schema_version": 5, "annotation_mode": "direct_manual_causal_event_windows_ordinal_recap",
        "episodes": len(EPISODES), "frames": sum(table.num_rows for table in tables),
        "score_bins": list(SCORE_BINS), "frame_score_column": "event_score",
        "prompt_column": "advantage", "join_key": ["episode_index", "frame_index"],
        "prompt_alignment": manifest["prompt_alignment"], "scoring_policy": manifest["scoring_policy"],
        "files": {"training_data": "data/chunk-000/file-*.parquet", "frame_sidecar": "labels/frame_labels.parquet",
                  "events": "labels/events.csv", "videos": "review/annotated_videos/episode-*_annotated.mp4"},
    }
    (ROOT / "labels/direct_annotation_manifest.json").write_text(
        json.dumps(direct, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def write_stats(tables: list[pa.Table]) -> None:
    global_path = ROOT / "meta/stats.json"
    global_stats = json.loads(global_path.read_text(encoding="utf-8"))
    for name in LABEL_COLUMNS:
        global_stats[name] = scalar_stats(np.concatenate([np.asarray(table[name].to_pylist()) for table in tables]))
    global_path.write_text(json.dumps(global_stats, ensure_ascii=False, indent=4), encoding="utf-8")

    episodes = pq.read_table(EPISODE_META)
    for name in LABEL_COLUMNS:
        per_episode = [scalar_stats(np.asarray(table[name].to_pylist())) for table in tables]
        for stat_name in STAT_NAMES:
            column = f"stats/{name}/{stat_name}"; index = episodes.schema.get_field_index(column)
            if index < 0: raise KeyError(column)
            episodes = episodes.set_column(index, column, pa.array([item[stat_name] for item in per_episode], type=episodes.schema.field(index).type))
    pq.write_table(episodes, EPISODE_META)


def write_labels_csv(tables: list[pa.Table]) -> None:
    fields = ["episode_index", "frame_index", "timestamp", *LABEL_COLUMNS]
    with (ROOT / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader()
        for table in tables: writer.writerows(table.select(fields).to_pylist())


def ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100))); hours, rem = divmod(cs, 360000)
    minutes, rem = divmod(rem, 6000); secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def ass_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def write_ass(rows: list[dict], episode: int, path: Path) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 720
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Label,Noto Sans CJK SC,30,&H00FFFFFF,&H00FFFFFF,&H00000000,&H98000000,0,0,0,0,100,100,0,0,3,2,0,2,24,24,18,1
Style: Header,Noto Sans CJK SC,26,&H00FFFFFF,&H00FFFFFF,&H00000000,&H88000000,0,0,0,0,100,100,0,0,3,1,0,8,20,20,490,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    end_all = float(rows[-1]["timestamp"]) + 1.0 / FPS
    lines = [f"Dialogue: 0,0:00:00.00,{ass_time(end_all)},Header,,0,0,0,,Episode {episode} | causal RECAP -1..1 | frame score + future-50 prompt score"]
    keys = ("advantage", "event_score", "is_recovery", "failure_type_id", "phase", "attempt")
    start = 0
    colors = {-1.0: "&H002020FF&", -0.5: "&H000080FF&", 0.0: "&H00C0C0C0&", 0.5: "&H0000D7FF&", 1.0: "&H0000E676&"}
    for index in range(1, len(rows) + 1):
        if index < len(rows) and all(rows[index][key] == rows[start][key] for key in keys): continue
        row = rows[start]; frame_score = float(row["event_score"]); prompt_score = float(row["advantage"])
        start_sec = float(rows[start]["timestamp"]); end_sec = float(rows[index]["timestamp"]) if index < len(rows) else end_all
        detail = f"phase={ass_escape(row['phase'])} | attempt={int(row['attempt'])} | recovery={int(row['is_recovery'])} | failure={int(row['failure_type_id'])}"
        lines.append(
            f"Dialogue: 0,{ass_time(start_sec)},{ass_time(end_sec)},Label,,0,0,0,,"
            f"{{\\b1\\c{colors[prompt_score]}}}Prompt Advantage={prompt_score:+.1f}{{\\r}} | Frame event_score={frame_score:+.1f}"
            f"\\N{detail}\\NPrompt 分数对应当前观测后生成的 50 帧 action chunk；Frame 分数只评价当前动作"
        )
        start = index
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def render_videos(sidecar: pa.Table) -> None:
    output = ROOT / "review/annotated_videos"; output.mkdir(parents=True, exist_ok=True)
    all_rows = sidecar.to_pylist()
    with tempfile.TemporaryDirectory(prefix="causal_recap_ass_") as temp_dir:
        for episode in EPISODES:
            rows = sorted((row for row in all_rows if int(row["episode_index"]) == episode), key=lambda row: int(row["frame_index"]))
            ass_path = Path(temp_dir) / f"episode-{episode:03d}.ass"; write_ass(rows, episode, ass_path)
            inputs = [ROOT / f"videos/{camera}/chunk-000/file-{episode:03d}.mp4" for camera in (
                "observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_0_rgb")]
            command = ["ffmpeg", "-y", "-loglevel", "error"]
            for item in inputs: command.extend(["-i", str(item)])
            graph = f"[0:v][1:v][2:v]hstack=inputs=3[stack];[stack]pad=1920:720:0:0:black[canvas];[canvas]ass='{ass_path}':fontsdir='/usr/share/fonts/opentype/noto'[out]"
            target = output / f"episode-{episode:03d}_annotated.mp4"
            command.extend(["-filter_complex", graph, "-map", "[out]", "-an", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", str(target)])
            subprocess.run(command, check=True); print(f"rendered {target.name}")


def write_readme() -> None:
    (ROOT / "README.md").write_text("""# 因果语义 -1~1 RECAP 标注

这是六条问题 LeRobot episode 的五档离散标注版本，原始观测、action 和三个相机视频不变。

- `+1`：单包裹、因果链完整、一次完成且位置优选。
- `+0.5`：正确完成的修复动作；或一次完成但位置只达到合格区。
- `0`：安全回位/重置，没有错误，但暂时没有任务进展。
- `-0.5`：语义流程正确但执行不到位，需要补推或重试。
- `-1`：语义/因果错误，如漏右手、重力碰巧掉落、掉包或一次抓多个包裹。

`event_score` 是当前帧动作分数。`advantage` 是从当前观测将要生成的未来 50 帧 action chunk 的最低分，即
`min(event_score[t+1:t+51])`，用于 Prompt。这样正确修复本身保持正分，但包含错误动作的 chunk 不会被伪装成高质量。

位置质量先通过任务完成和因果门控，再离散化：`q>=0.75` 给 `+1`，`0.5<=q<0.75` 给 `+0.5`；如果未完成并需要重试则给 `-0.5`。任何多包裹或无有效接触的重力掉落直接给 `-1`，不看终局是否碰巧成功。

释放/撤离同样属于动作：没有及时抬离、再次碰撞目标，或从包裹堆抽取时发生挂带，二值版为 `0`；
五档版在语义仍正确且未造成掉落/多件抓取时为 `-0.5`。空抓为 `-0.5`，后续正确重新下探为 `+0.5`。
人工布置而机器人未执行任务的帧为 `0`，不能作为高质量机器人示范。

训练读取 `data/chunk-000/file-*.parquet` 的 `advantage`；逐帧审计读取 `event_score`。视频在 `review/annotated_videos/`。
""", encoding="utf-8")


def verify(tables: list[pa.Table]) -> dict:
    report = {"episodes": len(tables), "frames": sum(table.num_rows for table in tables), "action_horizon_frames": ACTION_HORIZON}
    for name in ("event_score", "advantage"):
        values = np.concatenate([np.asarray(table[name].to_pylist()) for table in tables])
        unique = set(float(value) for value in np.unique(values))
        if not unique <= set(SCORE_BINS): raise AssertionError(f"{name}: {sorted(unique)}")
        report[f"{name}_counts"] = {str(score): int(np.sum(values == score)) for score in SCORE_BINS}
    audited = {}
    for episode, metadata in EPISODES.items():
        table = tables[episode]; timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        values = np.asarray(table["event_score"].to_pylist(), dtype=np.float32)
        for item in metadata["events"]:
            mask = (timestamps >= item["start_sec"]) & (timestamps < item["end_sec"])
            if not np.any(mask) or np.any(values[mask] != item["score"]): raise AssertionError(item["id"])
            audited[item["id"]] = {"episode": episode, "window_sec": [item["start_sec"], item["end_sec"]], "frames": int(np.sum(mask)), "event_score": item["score"]}
    report["audited_windows"] = audited; report["verified"] = True
    (ROOT / "causal_score_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--render-videos", action="store_true"); args = parser.parse_args()
    tables = build_tables(); sidecar = build_sidecar_and_csv(tables)
    write_manifests_and_summary(tables); write_stats(tables); write_labels_csv(tables); write_readme()
    report = verify(tables)
    if args.render_videos: render_videos(sidecar)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
