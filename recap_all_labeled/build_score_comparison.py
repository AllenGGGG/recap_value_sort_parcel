#!/usr/bin/env python3
"""Compare the 0/1 and causal -1..1 RECAP outputs on identical frames."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--binary-root",
        type=Path,
        default=Path("/home/fiveages/recap_value_model/recap_all_labeled_0_1"),
    )
    parser.add_argument("--ordinal-root", type=Path, default=HERE)
    parser.add_argument("--episodes", type=int, nargs="+", default=[2, 3, 5])
    parser.add_argument("--output", type=Path, default=HERE / "review/comparison")
    return parser.parse_args()


def load_episode(root: Path, episode: int, columns: list[str]) -> pa.Table:
    path = root / f"data/chunk-000/file-{episode:03d}.parquet"
    table = pq.read_table(path, columns=columns)
    order = sorted(range(table.num_rows), key=lambda index: int(table["frame_index"][index].as_py()))
    return table.take(pa.array(order, type=pa.int64()))


def render_pair(binary_root: Path, ordinal_root: Path, output: Path, episode: int) -> Path:
    binary_video = binary_root / f"review/annotated_videos/episode-{episode:03d}_annotated.mp4"
    ordinal_video = ordinal_root / f"review/annotated_videos/episode-{episode:03d}_annotated.mp4"
    target = output / f"episode-{episode:03d}_0_1_vs_minus1_1.mp4"
    graph = (
        "[0:v]scale=1280:480,drawbox=x=0:y=0:w=1280:h=44:color=black@0.72:t=fill,"
        "drawtext=text='TOP  0/1 frame-local RECAP':x=18:y=8:fontsize=28:fontcolor=white[top];"
        "[1:v]scale=1280:480,drawbox=x=0:y=0:w=1280:h=44:color=black@0.72:t=fill,"
        "drawtext=text='BOTTOM  causal -1..1 (frame + future-50 prompt)':x=18:y=8:fontsize=28:fontcolor=white[bottom];"
        "[top][bottom]vstack=inputs=2[out]"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(binary_video), "-i", str(ordinal_video),
         "-filter_complex", graph, "-map", "[out]", "-an", "-c:v", "libx264", "-crf", "22",
         "-preset", "veryfast", str(target)],
        check=True,
    )
    return target


def concatenate(videos: list[Path], target: Path) -> None:
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    for video in videos:
        command.extend(["-i", str(video)])
    streams = "".join(f"[{index}:v]" for index in range(len(videos)))
    graph = f"{streams}concat=n={len(videos)}:v=1:a=0[out]"
    command.extend(["-filter_complex", graph, "-map", "[out]", "-an", "-c:v", "libx264",
                    "-crf", "22", "-preset", "veryfast", str(target)])
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    binary_root = args.binary_root.expanduser().resolve()
    ordinal_root = args.ordinal_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    cross = Counter()
    episode_reports = {}
    for episode in args.episodes:
        binary = load_episode(binary_root, episode, ["episode_index", "frame_index", "timestamp", "advantage"])
        ordinal = load_episode(
            ordinal_root,
            episode,
            ["episode_index", "frame_index", "timestamp", "event_score", "advantage", "is_recovery", "failure_type_id"],
        )
        if binary.num_rows != ordinal.num_rows:
            raise AssertionError(f"episode {episode}: frame count differs")
        binary_rows = binary.to_pylist(); ordinal_rows = ordinal.to_pylist()
        per_episode = Counter()
        for left, right in zip(binary_rows, ordinal_rows):
            if int(left["frame_index"]) != int(right["frame_index"]):
                raise AssertionError(f"episode {episode}: frame alignment differs")
            binary_score = int(left["advantage"])
            frame_score = float(right["event_score"])
            prompt_score = float(right["advantage"])
            cross[(binary_score, frame_score)] += 1
            per_episode[(binary_score, frame_score)] += 1
            rows.append({
                "episode_index": episode,
                "frame_index": int(left["frame_index"]),
                "timestamp": float(left["timestamp"]),
                "binary_frame_advantage": binary_score,
                "ordinal_frame_event_score": frame_score,
                "ordinal_future50_advantage": prompt_score,
                "is_recovery": int(right["is_recovery"]),
                "failure_type_id": int(right["failure_type_id"]),
            })
        episode_reports[str(episode)] = {
            f"binary={key[0]},ordinal_frame={key[1]:+.1f}": value
            for key, value in sorted(per_episode.items())
        }

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, output / "frame_score_comparison.parquet")
    videos = [render_pair(binary_root, ordinal_root, output, episode) for episode in args.episodes]
    if len(videos) == 1:
        combined = videos[0]
    else:
        episode_tag = "-".join(f"{episode:03d}" for episode in args.episodes)
        combined = output / f"episode-{episode_tag}_0_1_vs_minus1_1.mp4"
        concatenate(videos, combined)

    report = {
        "binary_root": str(binary_root),
        "ordinal_root": str(ordinal_root),
        "episodes": args.episodes,
        "aligned_frames": len(rows),
        "interpretation": {
            "binary": "frame-local: actual error=0; correct action including recovery=1",
            "ordinal_frame": "current causal action quality in {-1,-0.5,0,+0.5,+1}",
            "ordinal_prompt": "minimum ordinal frame score in future 50-frame generated action chunk",
        },
        "cross_tab": {
            f"binary={key[0]},ordinal_frame={key[1]:+.1f}": value
            for key, value in sorted(cross.items())
        },
        "by_episode": episode_reports,
        "videos": [str(video) for video in videos],
        "combined_video": str(combined),
        "frame_table": str(output / "frame_score_comparison.parquet"),
    }
    (output / "comparison_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
