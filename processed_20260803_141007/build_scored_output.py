#!/usr/bin/env python3
"""Build reviewed RECAP labels and an ASS score overlay for one converted episode.

The source MCAP and converted LeRobot parquet are read-only.  Labels are written
as a sidecar keyed by (episode_index, frame_index), so the base LeRobot schema is
not broken.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/chunk-000/file-000.parquet"
LABEL_DIR = ROOT / "labels"
REVIEW_DIR = ROOT / "review"


# Times come from left-hand close/open transitions in observation.state.
# Parcel centers and right-push completion were then checked against the head
# camera at 5 fps.  A parcel is one-shot only if it reaches the black output
# surface without a second right-arm approach.
EVENTS = [
    # id, left_start, grasp, release, right_start, right_done, center_x, center_y
    (1, 0.20, 0.93, 1.933, 2.05, 3.20, 365, 369),
    (2, 2.90, 3.33, 4.433, 4.55, 6.35, 373, 373),
    (3, 5.50, 5.90, 7.000, 7.10, 8.40, 370, 380),
    (4, 9.10, 9.50, 10.633, 10.75, 12.20, 375, 370),
    (5, 12.80, 13.20, 14.600, 14.72, 15.80, 386, 373),
    (6, 15.80, 16.20, 17.400, 17.52, 18.80, 380, 395),
    (7, 18.90, 19.33, 20.500, 20.62, 21.80, 389, 374),
    # Event 8 has a missed first grasp.  The successful second descent starts
    # at 23.10 s and closes at 23.50 s; the full event starts at 21.45 s.
    (8, 21.45, 23.50, 24.600, 24.72, 26.00, 392, 365),
    (9, 25.70, 26.10, 27.200, 27.32, 29.00, 383, 368),
    (10, 28.90, 29.30, 31.200, 31.32, 33.40, 382, 385),
]

TARGET_CENTER = (382.0, 373.0)
TARGET_SIGMA = (35.0, 30.0)
PLACEMENT_THRESHOLD = 0.75


def placement_quality(x: float, y: float) -> float:
    """Elliptical image-space centrality score in [0, 1]."""
    dx = (x - TARGET_CENTER[0]) / TARGET_SIGMA[0]
    dy = (y - TARGET_CENTER[1]) / TARGET_SIGMA[1]
    return float(math.exp(-0.5 * (dx * dx + dy * dy)))


def phase_for_left(t: float, event: dict) -> str | None:
    if not (event["left_start"] <= t <= event["release"]):
        return None
    if event["event_id"] == 8:
        if t < event["first_attempt_end"]:
            return "左手第一次下探/未抓住"
        if t < event["recovery_start"]:
            return "失败后重新定位"
        if t < event["grasp"]:
            return "左手第二次下探（修复）"
        return "二次抓取成功/搬运放置"
    return "左手接近/抓取" if t < event["grasp"] else "左手搬运/居中放置"


def score_for_left(t: float, event: dict) -> float:
    if event["event_id"] != 8:
        return float(event["placement_score"])
    if t < event["first_attempt_end"]:
        return -0.5
    if t < event["recovery_start"]:
        return 0.0
    return 0.5


def phase_for_right(t: float, event: dict) -> str | None:
    if event["right_start"] <= t <= event["right_done"]:
        return "右手按住/一次推送"
    return None


def ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def ass_escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def main() -> None:
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(DATA)
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    frame_indices = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    episode_indices = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)

    events = []
    for row in EVENTS:
        event_id, left_start, grasp, release, right_start, right_done, cx, cy = row
        q = placement_quality(cx, cy)
        events.append(
            {
                "event_id": event_id,
                "left_start": left_start,
                "grasp": grasp,
                "release": release,
                "right_start": right_start,
                "right_done": right_done,
                "parcel_center_x": cx,
                "parcel_center_y": cy,
                "placement_quality": q,
                "placement_score": 1.0 if q >= PLACEMENT_THRESHOLD else 0.5,
                "right_push_score": 1.0,
                "attempt": 2 if event_id == 8 else 1,
                "recovery": 1 if event_id == 8 else 0,
                "dropped": 0,
                "one_shot_success": 0 if event_id == 8 else 1,
                "final_success": 1,
                "event_advantage": 0.5 if event_id == 8 else (1.0 if q >= PLACEMENT_THRESHOLD else 0.5),
                "first_attempt_end": 22.65 if event_id == 8 else None,
                "recovery_start": 23.10 if event_id == 8 else None,
            }
        )

    rows = []
    overlay_states = []
    for episode_index, frame_index, t in zip(episode_indices, frame_indices, timestamps):
        active_left = [(e, phase_for_left(t, e)) for e in events]
        active_left = [(e, p) for e, p in active_left if p is not None]
        active_right = [(e, phase_for_right(t, e)) for e in events]
        active_right = [(e, p) for e, p in active_right if p is not None]

        left_event = active_left[0][0] if active_left else None
        right_event = active_right[0][0] if active_right else None
        left_phase = active_left[0][1] if active_left else "未启用"
        right_phase = active_right[0][1] if active_right else "未启用"
        left_score = score_for_left(t, left_event) if left_event else 0.0
        right_score = right_event["right_push_score"] if right_event else 0.0
        active_scores = [s for s in (left_score, right_score) if s != 0.0]
        advantage = min(active_scores) if active_scores else 0.0

        display_event = left_event or right_event
        placement_q = display_event["placement_quality"] if display_event else 0.0
        placement_score = display_event["placement_score"] if display_event else 0.0
        if left_event:
            if left_event["event_id"] == 8:
                attempt = 1 if t < left_event["recovery_start"] else 2
                recovery = 1 if t >= left_event["recovery_start"] else 0
            else:
                attempt, recovery = 1, 0
        elif right_event:
            attempt, recovery = 1, 0
        else:
            attempt, recovery = 0, 0

        if left_event and right_event:
            phase = "双臂并行"
        elif left_event:
            phase = left_phase
        elif right_event:
            phase = right_phase
        else:
            phase = "空闲/切换"

        rows.append(
            {
                "episode_index": int(episode_index),
                "frame_index": int(frame_index),
                "timestamp": float(t),
                "left_event_id": int(left_event["event_id"]) if left_event else 0,
                "right_event_id": int(right_event["event_id"]) if right_event else 0,
                "phase": phase,
                "left_score": float(left_score),
                "right_score": float(right_score),
                "placement_quality": float(placement_q),
                "placement_score": float(placement_score),
                "attempt": int(attempt),
                "recovery": int(recovery),
                "advantage": float(advantage),
            }
        )
        overlay_states.append(
            (
                int(left_event["event_id"]) if left_event else 0,
                int(right_event["event_id"]) if right_event else 0,
                left_phase,
                right_phase,
                round(placement_q, 3),
                placement_score,
                left_score,
                right_score,
                attempt,
                recovery,
                advantage,
                phase,
            )
        )

    schema = pa.schema(
        [
            ("episode_index", pa.int64()),
            ("frame_index", pa.int64()),
            ("timestamp", pa.float32()),
            ("left_event_id", pa.int16()),
            ("right_event_id", pa.int16()),
            ("phase", pa.string()),
            ("left_score", pa.float32()),
            ("right_score", pa.float32()),
            ("placement_quality", pa.float32()),
            ("placement_score", pa.float32()),
            ("attempt", pa.int8()),
            ("recovery", pa.int8()),
            ("advantage", pa.float32()),
        ]
    )
    label_table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(label_table, LABEL_DIR / "frame_labels.parquet")

    # The converter was intentionally run with success=False before review.
    # Promote only this processed copy after all parcel events pass the audit.
    episodes_path = ROOT / "meta/episodes/chunk-000/file-000.parquet"
    episodes_table = pq.read_table(episodes_path)
    if all(e["final_success"] for e in events):
        success_index = episodes_table.schema.get_field_index("success")
        episodes_table = episodes_table.set_column(
            success_index,
            "success",
            pa.array([True] * len(episodes_table), type=pa.bool_()),
        )
        pq.write_table(episodes_table, episodes_path)

    with (LABEL_DIR / "frame_labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    event_fields = list(events[0])
    with (LABEL_DIR / "events.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(events)

    manifest = {
        "source_episode": "20260803_141007_045842",
        "source_untouched": True,
        "reviewed_episode_success": True,
        "frames": len(rows),
        "events": len(events),
        "scoring_range": [-1.0, 1.0],
        "discrete_advantages": [-1.0, -0.5, 0.0, 0.5, 1.0],
        "placement_rule": "visual placement_quality >= 0.75 -> +1; otherwise successful-but-offset -> +0.5",
        "failure_rule": "critical semantic/drop -> -1; correct-semantic failed grasp or incomplete first push -> -0.5; reset -> 0; successful second attempt -> +0.5",
        "frame_rule": "inactive hand score is 0; when both hands are active, frame advantage is min(non-zero hand scores)",
        "quality_method": {
            "type": "reviewed image-space target centrality",
            "camera": "observation.images.base_0_rgb",
            "target_center_px": TARGET_CENTER,
            "target_sigma_px": TARGET_SIGMA,
            "note": "Parcel-size-aware visual review was used; absolute joint-pose KNN was rejected for this clip because body pose drift made valid large parcels look like outliers.",
        },
        "audit": {
            "one_shot_successes": sum(e["one_shot_success"] for e in events),
            "repairs": sum(e["recovery"] for e in events),
            "drops": sum(e["dropped"] for e in events),
            "placement_half_scores": sum(e["placement_score"] == 0.5 for e in events),
            "event_half_scores": sum(e["event_advantage"] == 0.5 for e in events),
            "critical_failures": 0,
        },
        "join_key": ["episode_index", "frame_index"],
        "files": {
            "frame_labels": "labels/frame_labels.parquet",
            "event_labels": "labels/events.csv",
            "annotated_video": "review/scored_three_camera.mp4",
        },
    }
    (LABEL_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Build one ASS dialogue block for each interval where the state is constant.
    boundaries = [0]
    for i in range(1, len(overlay_states)):
        if overlay_states[i] != overlay_states[i - 1]:
            boundaries.append(i)
    boundaries.append(len(overlay_states))

    ass = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 720",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Score,Noto Sans CJK SC,44,&H0000A5FF,&H0000A5FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,8,20,20,12,1",
        "Style: Detail,Noto Sans CJK SC,27,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,8,20,20,12,1",
        "Style: Good,Noto Sans CJK SC,28,&H0000FF66,&H0000FF66,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,1,0,8,20,20,12,1",
        "Style: Bad,Noto Sans CJK SC,44,&H003C3CFF,&H003C3CFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,8,20,20,12,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    end_time = float(timestamps[-1] + 1 / 30)
    for bi in range(len(boundaries) - 1):
        a, b = boundaries[bi], boundaries[bi + 1]
        start = float(timestamps[a])
        end = float(timestamps[b]) if b < len(timestamps) else end_time
        left_id, right_id, left_phase, right_phase, q, pscore, left_score, right_score, attempt, recovery, adv, phase = overlay_states[a]
        if adv > 0:
            score_text = f"Advantage={adv:+.1f}  |  {phase}"
            score_style = "Score"
        elif adv < 0:
            score_text = f"Advantage={adv:+.1f}  |  {phase}"
            score_style = "Bad"
        else:
            score_text = "Advantage=0  |  空闲/包裹切换（未使用的手记 0）"
            score_style = "Detail"
        event_text = (
            f"Left event={left_id or 0}: {left_phase}  score={left_score:+.1f}"
            f"    |    Right event={right_id or 0}: {right_phase}  score={right_score:+.1f}"
        )
        if left_id or right_id:
            if left_id == 8 and left_score < 0:
                detail_text = "第一次下探未带起包裹 -> -0.5 | 正确手/正确语义，但没有一次抓取成功"
            elif left_id == 8 and left_score == 0:
                detail_text = "失败后的撤回与重新定位 -> 0 | 不奖励空转，也不删除修复上下文"
            elif left_id == 8 and left_score == 0.5:
                detail_text = f"第二次抓取成功 -> +0.5 | Placement quality={q:.3f} -> {pscore:+.1f} | Recovery=1"
            elif right_id == 8:
                detail_text = f"右手推送本身一次完成 -> +1.0 | 包裹级 Event advantage=+0.5（左手曾修复）"
            else:
                detail_text = (
                    f"Placement quality={q:.3f} -> {pscore:+.1f} (threshold 0.75)"
                    f"    |    Attempt={attempt or 1}  Recovery={recovery}  一步完成"
                )
        else:
            detail_text = "本段不累计动作得分；下一动作仍保留异常后的修复能力"
        for layer, style, y, value in (
            (0, score_style, 505, score_text),
            (0, "Detail", 570, event_text),
            (0, "Good", 625, detail_text),
            (0, "Detail", 680, "Episode: 最终成功 10/10 | 一步完成 9/10 | 抓取修复=1 | 掉落=0 | 严重语义错误=0"),
        ):
            positioned = rf"{{\an8\pos(960,{y})}}{ass_escape(value)}"
            ass.append(
                f"Dialogue: {layer},{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{positioned}"
            )
    (REVIEW_DIR / "score_overlay.ass").write_text("\n".join(ass) + "\n", encoding="utf-8")

    print(json.dumps(manifest["audit"], ensure_ascii=False))
    print(f"wrote {len(rows)} frame labels and {len(events)} event labels")


if __name__ == "__main__":
    main()
