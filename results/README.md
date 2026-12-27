# 从研究结论定位数据

这里保存用于报告的结果、训练记录与必要的离线输入。新实验写入根目录 `runs/`；不要把已发布的表当成断点继续训练。路径均相对本目录。

| 证据 | 主要文件 | 统计单位 |
|---|---|---|
| 诊断和核验、资源价格 | [两专家实验说明](routing/RESULTS.md) · [预算](routing/tables/adaptation.csv) · [期限](routing/tables/horizons.csv) · [学习](routing/tables/E7_common.csv) | 逐环境精确期望；同题比较另报 20,000 题抽样值 |
| 动态重选的必要条件 | [联合扫描](selection/selection.csv) · [误报](selection/noisy-difficulty.csv) · [依赖](selection/dependence.csv) · [达标资源](selection/fixed.csv) | 945 个网格点不是总体概率；固定精度表只比较枚举候选 |
| 跨预算学习 | [训练与环境](learning/learning.csv) · [按路线迁移](learning/transfer.csv) · [新路线](learning/transfer-new-routes.csv) | 一次训练可在多个任务评测；五种子均值 |
| 反馈价值、双资源约束 | [条件收益](analysis/conditional.csv) · [均值上限](analysis/frontier.csv) · [策略混合](analysis/mixtures.csv) · [等调用](analysis/equal-calls.csv) | 按 `id` 关联前沿与混合策略；等调用改变早停权限 |
| 匹配训练与损失 | [分项均值](analysis/losses.csv) · [配对区间](analysis/paired.csv) · [策略](analysis/attribution.csv) · [节点](analysis/nodes.csv) | 环境、种子、日志量、方法四列联合索引；有效样本为 10 对种子 |
| 评论 | [联合预测](benchmarks/reviews/joint.csv) · [配对差](benchmarks/reviews/paired.csv) · [改选](benchmarks/reviews/switches.csv) · [固定前缀](benchmarks/feedback/summary.csv) | 同域 1,177 条、Kitchen 1,978 条 |
| ARC 与 GSM8K | [独立测试](benchmarks/llm-formal-bf16/evaluation/report.md) · [主比较](benchmarks/llm-formal-bf16/evaluation/primary.csv) · [逐题路径](benchmarks/llm-formal-bf16/evaluation/paths.csv) | 640 道独立题；重复预算和消息不增加独立题量 |
| 终止规则与文本交接 | [独立回答的裁决](benchmarks/terminal/routing-terminal.csv) · [固定收件人](benchmarks/llm-formal-bf16/evaluation/generation.json) · [输出顺序](benchmarks/gsm-a40/gsm-paired.csv) | 固定路线回放、原测试子集与新 64 题不能混合 |
| 真实首答特征 | [验证选择](analysis/validation.csv) · [配对对照](analysis/feedback.csv) · [逐题数据](analysis/items.csv.gz) | 54 种设置共用 3,795 道题，含 15 组初始路由基线 |
| P0：通信容量、达标资源与动态重选 | [硬容量](p0/hard-caps.csv) · [评论回放](p0/reviews-hard-caps.csv) · [逆向资源](p0/mean-boundaries.csv) · [有理数证书](p0/mean-certificates.json) · [数字测试配对](p0/digits-paired.csv) · [冻结策略](p0/digits-frozen.json) | 84 个硬预算值、98 个逆向 LP 点、160 个评论策略回放设置、345 张独立测试图 |
| P1：决策充分编码、匹配学习、强基线与成本 | [编码网格](p1/encoding-grid.csv) · [学习消融](p1/learning-summary.csv) · [语言基线](p1/llm-baselines.csv) · [数字重复](p1/digits-repeat.csv) · [离线成本](p1/llm-costs.csv) · [在线计时](p1/llm-cost-online.csv) | 960 个精确容量点、每环境 10 个配对种子、640 道正式题、每在线配置 12 题 |
| 第二轮复审：定长边界、终止/后继分离、数字强基线 | [精确边界](review2/fixed-encoding-boundaries.csv) · [证书](review2/fixed-encoding-certificates.json) · [学习消融](review2/reward-summary.csv) · [数字原测试](review2/digits-review-original.csv) · [重划分](review2/digits-review-stability.csv) | 203 个固定编码、每环境 10 个配对种子、345 张原测试图及同数据集的 30 次重划分 |

## 证据与复现

- [分析说明](analysis/README.md)给出各项对照的权限、费用和统计口径。[路由实验记录](routing/verification.json)保存完整仿真验收数，对应运行分片需重新生成。本地 `archive/routing/RESULTS.md` 记录了另一组实验配置下的独立复核。
- `analysis/*.json` 的 `recorded_inputs` 是采集结果时的原始文件名及 SHA-256，`inputs` 是当前复跑入口和缓存的指纹，`outputs` 是原始数据输出的指纹。原始执行环境仍按各文件的 `python`、`platform`、`packages` 记录。新跑的 JSON 仅记录实际运行时的输入与输出。
- `benchmarks/llm-formal-bf16/` 内的清单、标签、生成记录、冻结策略、采集代码快照及校验文件共同构成一份原始实验记录。快照保留采集时包名供核对，日常开发使用 [orchestrator](../orchestrator/)。`arc-abc32` 和 `arc-abcl32-bf16` 只用于开发及格式审计。
- `learning/matched-q.csv` 是独立单环境对照。报告使用 `analysis/` 的多环境归档，不用复跑结果替换归档。跨环境差异和复跑命令见[复现指南](../docs/reproducibility.md)。
