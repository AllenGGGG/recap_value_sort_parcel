# RECAP -1～1 因果语义标注规范

本分支：`recap_minus1_1`

本分支实现离散五档 RECAP。逐帧动作质量使用 `event_score`，Prompt 使用面向 action chunk 的 `advantage`，取值严格属于 `{-1, -0.5, 0, 0.5, 1}`。

## 逐帧 `event_score`

| 分数 | 含义 | 典型情况 |
|---:|---|---|
| `+1` | 因果链完整、单包裹、一步完成且位置质量优选 | 正确抓取、居中放置、有效按住并一次推送 |
| `+0.5` | 当前动作正确但质量次优 | 正确恢复；一次完成但只落在合格区 |
| `0` | 安全中性、没有任务进展 | 回位、重置、人工布置等非机器人示范 |
| `-0.5` | 语义意图正确但执行不到位 | 空抓、未到位、需要重试、释放后轻微挂碰 |
| `-1` | 任务语义或关键因果链错误 | 错手、抓多件、掉包、漏右手、靠重力碰巧完成 |

位置质量只有在“任务完成且因果链正确”后才参与评分：`q >= 0.75` 为 `+1`，`0.5 <= q < 0.75` 为 `+0.5`；需要重试时不能仅凭终局位置给正分。

## Prompt `advantage`

`event_score[t]` 评价当前帧；`advantage[t]` 评价从当前观测将要生成的未来 action chunk：

```text
advantage[t] = min(event_score[t+1 : t+1+chunk_size])
```

当前实现默认 `chunk_size=50`。因此恢复动作本身可以是 `+0.5`，但如果当前 Prompt 所对应的未来 chunk 内即将出现错误，`advantage` 会提前降低。训练和推理必须使用同一离散值编码，不得把 `advantage=1` 当作运行时强制正确开关。

## 时间与双手原则

1. 错误、恢复、下一次正常尝试必须分别切段，不能让恢复分数覆盖新的正常周期。
2. 双手任一侧破坏关键因果链时，按造成的后果给 `-0.5` 或 `-1`；不能对左右手简单求平均掩盖错误。
3. 空抓为 `-0.5`；之后正确重新下探为 `+0.5`；新的独立一次成功周期恢复为 `+1`。
4. 多包裹、掉落或无有效按压却靠重力完成属于语义错误，直接为 `-1`。

## 实现和输出

- 构建脚本：`recap_all_labeled/build_causal_scores.py`
- 对比脚本：`recap_all_labeled/build_score_comparison.py`
- 标注规则及已审计事件：`recap_all_labeled/README.md`
- 逐帧旁路标签：`recap_all_labeled/labels/frame_labels.parquet`
- 带标注复核视频：`recap_all_labeled/review/annotated_videos/`

输出 LeRobot 数据保持 observation、action、相机视频和元数据结构不变，只增加评分字段及审计文件。
