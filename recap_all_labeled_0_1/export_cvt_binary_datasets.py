#!/usr/bin/env python3
"""Export CVT-compatible LeRobot v3 datasets with one binary advantage field.

Outputs:
  /home/fiveages/data/recap_data  -- curated success episodes, advantage=1
  /home/fiveages/data/fail_data   -- audited error episodes, per-frame 0/1

Both outputs keep the original CVT ``data/``, ``meta/`` and ``videos/``
layout.  The only added data feature is ``advantage`` (int8).
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SCRIPT_DIR = Path(__file__).resolve().parent

STAT_NAMES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
DETAILED_LABELS = {
    "advantage",
    "advantage_score",
    "advantage_valid",
    "event_score",
    "event_valid",
    "is_recovery",
    "failure_type_id",
    "label_confidence",
}


def scalar_stats(values: np.ndarray) -> dict[str, list[float | int]]:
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


def prepare_destination(destination: Path) -> Path:
    temporary = destination.parent / f".{destination.name}.building"
    if temporary.exists():
        raise FileExistsError(f"stale temporary output exists: {temporary}")
    if destination.exists():
        if any(destination.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty output: {destination}")
        destination.rmdir()
    return temporary


def copy_lerobot_core(source: Path, temporary: Path) -> None:
    temporary.mkdir(parents=True)
    for name in ("data", "meta", "videos"):
        source_item = source / name
        if not source_item.exists():
            raise FileNotFoundError(source_item)
        shutil.copytree(source_item, temporary / name)


def replace_or_append(table: pa.Table, name: str, array: pa.Array) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index >= 0:
        return table.set_column(index, name, array)
    return table.append_column(name, array)


def rewrite_data_parquets(
    root: Path,
    base_columns: list[str],
    force_all_one: bool,
) -> tuple[dict[int, np.ndarray], Counter]:
    by_episode: dict[int, np.ndarray] = {}
    counts: Counter = Counter()
    paths = sorted((root / "data").rglob("*.parquet"))
    if not paths:
        raise RuntimeError(f"no data parquet under {root}")

    for path in paths:
        table = pq.read_table(path)
        missing = [name for name in base_columns if name not in table.column_names]
        if missing:
            raise KeyError(f"{path} is missing base CVT fields: {missing}")
        if force_all_one:
            advantage = np.ones(table.num_rows, dtype=np.int8)
        else:
            if "advantage" not in table.column_names:
                raise KeyError(f"{path} has no audited advantage column")
            advantage = (
                np.asarray(table["advantage"].to_pylist(), dtype=np.float32) > 0
            ).astype(np.int8)

        table = table.select(base_columns)
        table = table.append_column("advantage", pa.array(advantage, type=pa.int8()))
        pq.write_table(table, path)

        episode_values = set(int(value) for value in table["episode_index"].to_pylist())
        if len(episode_values) != 1:
            raise ValueError(f"expected one episode per parquet in {path}, got {episode_values}")
        episode = episode_values.pop()
        by_episode[episode] = advantage
        counts.update(int(value) for value in advantage)
    return by_episode, counts


def rewrite_info(root: Path, base_features: dict) -> None:
    path = root / "meta/info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["features"] = dict(base_features)
    info["features"]["advantage"] = {
        "dtype": "int8",
        "shape": [1],
        "names": None,
    }
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def rewrite_global_stats(root: Path, base_stat_keys: set[str], values: np.ndarray) -> None:
    path = root / "meta/stats.json"
    existing = json.loads(path.read_text(encoding="utf-8"))
    filtered = {key: value for key, value in existing.items() if key in base_stat_keys}
    filtered["advantage"] = scalar_stats(values)
    path.write_text(json.dumps(filtered, ensure_ascii=False, indent=4), encoding="utf-8")


def rewrite_episode_stats(root: Path, by_episode: dict[int, np.ndarray]) -> None:
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        drop = [
            name
            for name in table.column_names
            if any(name.startswith(f"stats/{label}/") for label in DETAILED_LABELS)
        ]
        if drop:
            table = table.drop_columns(drop)

        episodes = [int(value) for value in table["episode_index"].to_pylist()]
        per_episode = []
        for episode in episodes:
            if episode not in by_episode:
                raise KeyError(f"episode {episode} in {path} has no data parquet")
            per_episode.append(scalar_stats(by_episode[episode]))

        for stat_name in STAT_NAMES:
            name = f"stats/advantage/{stat_name}"
            values = [item[stat_name] for item in per_episode]
            value_type = pa.list_(pa.int64()) if stat_name == "count" else pa.list_(pa.float64())
            table = replace_or_append(table, name, pa.array(values, type=value_type))
        pq.write_table(table, path)


def validate_output(root: Path, expect_zero: bool) -> dict:
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    assert set(root.iterdir()) == {root / "data", root / "meta", root / "videos"}
    assert info["codebase_version"] == "v3.0"
    assert info["features"]["advantage"]["dtype"] == "int8"

    paths = sorted((root / "data").rglob("*.parquet"))
    counts: Counter = Counter()
    columns = None
    for path in paths:
        table = pq.read_table(path)
        columns = columns or table.column_names
        assert table.column_names == columns
        assert table.column_names[-1] == "advantage"
        unique = set(int(value) for value in table["advantage"].to_pylist())
        assert unique <= {0, 1}
        counts.update(int(value) for value in table["advantage"].to_pylist())
    if expect_zero:
        assert counts[0] > 0
    else:
        assert counts[0] == 0 and counts[1] > 0

    return {
        "root": str(root),
        "episodes": int(info["total_episodes"]),
        "frames": sum(counts.values()),
        "advantage_counts": {"0": counts[0], "1": counts[1]},
        "data_columns": columns,
        "data_parquets": len(paths),
        "video_files": len(list((root / "videos").rglob("*.mp4"))),
    }


def export_one(
    source: Path,
    destination: Path,
    base_columns: list[str],
    base_features: dict,
    base_stat_keys: set[str],
    force_all_one: bool,
) -> dict:
    temporary = prepare_destination(destination)
    try:
        copy_lerobot_core(source, temporary)
        by_episode, counts = rewrite_data_parquets(temporary, base_columns, force_all_one)
        rewrite_info(temporary, base_features)
        values = np.concatenate(list(by_episode.values()))
        rewrite_global_stats(temporary, base_stat_keys, values)
        rewrite_episode_stats(temporary, by_episode)
        temporary.rename(destination)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return validate_output(destination, expect_zero=not force_all_one)


def write_prompt_config(path: Path, good_output: Path, fail_output: Path, fail_repeat: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'''"""Generated FluxVLA Advantage prompt settings.

Copy these values into the corresponding train/inference dataset configs.
The numeric parquet labels are converted by EpisodeMetadataPrompter to
``Advantage: true.`` and ``Advantage: false.``.
"""

RECAP_DATA_ROOT = {str(good_output)!r}
FAIL_DATA_ROOT = {str(fail_output)!r}

# Repeating the small failure dataset raises false-prompt exposure without
# cutting action windows out of their full episodes.
RECAP_TRAIN_DATA_ROOTS = [RECAP_DATA_ROOT] + [FAIL_DATA_ROOT] * {fail_repeat}

RECAP_TRAIN_PROMPTER = dict(
    type='EpisodeMetadataPrompter',
    training=True,
    block_dropout_prob=0.15,
    field_dropout_prob=0.05,
    control_mode='joint',
    use_speed=True,
    use_advantage=True,
)

RECAP_INFERENCE_PROMPTER = dict(
    type='EpisodeMetadataPrompter',
    training=False,
    control_mode='joint',
    desired_speed=1.0,
    desired_advantage=True,
    use_speed=True,
    use_advantage=True,
)

# Training dataset also needs: use_advantage=True
# Put the selected prompter immediately before PreparePromptWithState.
''',
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--good-source", type=Path, required=True)
    parser.add_argument("--fail-source", type=Path, required=True)
    parser.add_argument("--good-output", type=Path, required=True)
    parser.add_argument("--fail-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=SCRIPT_DIR / "cvt_binary_export_report.json")
    parser.add_argument("--prompt-config-output", type=Path)
    parser.add_argument("--fail-repeat", type=int, default=20)
    parser.add_argument(
        "--only",
        choices=("all", "good", "fail"),
        default="all",
        help="export both datasets, or refresh only one generated dataset",
    )
    args = parser.parse_args()
    if args.fail_repeat < 1:
        parser.error("--fail-repeat must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    good_source = args.good_source.expanduser().resolve()
    fail_source = args.fail_source.expanduser().resolve()
    good_output = args.good_output.expanduser().resolve()
    fail_output = args.fail_output.expanduser().resolve()
    report_path = args.report.expanduser().resolve()

    good_info = json.loads((good_source / "meta/info.json").read_text(encoding="utf-8"))
    good_stats = json.loads((good_source / "meta/stats.json").read_text(encoding="utf-8"))
    first = sorted((good_source / "data").rglob("*.parquet"))[0]
    base_columns = pq.read_schema(first).names

    good_report = None
    fail_report = None
    if args.only in {"all", "good"}:
        good_report = export_one(
            good_source,
            good_output,
            base_columns,
            good_info["features"],
            set(good_stats),
            force_all_one=True,
        )
    if args.only in {"all", "fail"}:
        fail_report = export_one(
            fail_source,
            fail_output,
            base_columns,
            good_info["features"],
            set(good_stats),
            force_all_one=False,
        )
    previous_report = {}
    if report_path.exists():
        previous_report = json.loads(report_path.read_text(encoding="utf-8"))
    report = {
        "schema": "LeRobot v3.0 CVT layout plus one int8 advantage column",
        "semantics": {"1": "correct action, including correct recovery", "0": "actual error"},
        "recap_data": good_report if good_report is not None else previous_report.get("recap_data"),
        "fail_data": fail_report if fail_report is not None else previous_report.get("fail_data"),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.prompt_config_output is not None:
        prompt_path = args.prompt_config_output.expanduser().resolve()
        write_prompt_config(prompt_path, good_output, fail_output, args.fail_repeat)
        report["prompt_config"] = str(prompt_path)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
