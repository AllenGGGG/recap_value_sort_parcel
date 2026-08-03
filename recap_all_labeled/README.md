# RECAP 直接标注输出

来源：`/home/fiveages/data/recap` 中的 6 条 MCAP；`lerobot_data` 已排除，原始文件未修改。

- `data/chunk-000/file-*.parquet`：可直接训练的 LeRobot 数据，已嵌入 `advantage`、`event_score`、`is_recovery`、`failure_type_id` 等标签。
- `labels/frame_labels.parquet`：以 `(episode_index, frame_index)` 为键的扩展标签，额外包含 `hand`、`phase`、`attempt` 和 `right_redescent`。
- `labels/events.csv`：17 个直接人工事件时间窗。
- `review/annotated_videos/`：6 条三相机完整标注视频。
- `review/problem_clips/`：只保留问题与修复片段，便于快速复核。

评分：一步完成 `+1`；修复成功 `+0.5`；动作未到位 `-0.5`；掉落、漏掉必要右手动作等严重错误 `-1`。

Episode 2 的两次右手再次下探/补推已显式标记：

- `15.60–17.30s`：`attempt=2, is_recovery=1, right_redescent=1, advantage=+0.5`
- `21.70–23.30s`：`attempt=2, is_recovery=1, right_redescent=1, advantage=+0.5`
