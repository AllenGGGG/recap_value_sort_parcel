# 传统二值 RECAP 标注数据（0/1）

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
