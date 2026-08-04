# RECAP 0/1 标注规范

本分支：`recap_0_1`

本分支只实现传统二值 RECAP。写入 LeRobot 数据的训练字段为 `advantage`，其取值严格属于 `{0, 1}`。

## 逐帧定义

| `advantage` | 含义 | 典型情况 |
|---:|---|---|
| `1` | 当前机器人动作是可学习的正确动作 | 一次完成；错误后正确补抓、补推；正常撤手 |
| `0` | 当前机器人动作有错，或不是机器人有效示范 | 空抓、掉包、抓多件、未按住就推、碰巧靠重力掉落、释放后挂碰、人工布置 |

## 时间边界原则

1. 只把错误实际发生的时间段标为 `0`，不能把后面的正确恢复动作一起覆盖。
2. 恢复动作本身如果正确就标为 `1`；`is_recovery=1` 仅作为诊断字段保留。
3. 不能因为 episode 最终成功，就把前面的空抓、漏按或掉包改成 `1`。
4. 双手同时动作时分别判断因果链；任一只手在该时刻造成任务错误，当前帧为 `0`。
5. `event_score` 与 `advantage` 都表示当前帧的二值质量，不做未来窗口最小值传播。

## Prompt 约定

训练从 parquet 直接读取数值 `advantage`。如使用 FluxVLA 的布尔 Prompter：

- `0` -> `Advantage: false.`
- `1` -> `Advantage: true.`

不得在本分支引入 `-1`、`-0.5`、`+0.5` 等五档值。

## 实现和输出

- 构建脚本：`recap_all_labeled_0_1/build_binary_recap.py`
- CVT 格式导出：`recap_all_labeled_0_1/export_cvt_binary_datasets.py`
- 一键入口：`recap_all_labeled_0_1/run_recap_pipeline.sh`
- 标注规则及已审计事件：`recap_all_labeled_0_1/README.md`
- 逐帧旁路标签：`recap_all_labeled_0_1/labels/frame_labels.parquet`
- 带标注复核视频：`recap_all_labeled_0_1/review/annotated_videos/`

输出 LeRobot 数据保持 observation、action、相机视频和元数据结构不变，只增加标注字段及审计文件。
