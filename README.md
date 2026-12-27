# 计算与通信预算下的异构模型序贯编排

[研究报告 PDF](submission/report.pdf) · [LaTeX 源码](submission/report.tex) · [研究结论与推导](docs/research/findings.md) · [复现指南](docs/reproducibility.md) · [结果索引](results/README.md)

**已经能按题选路、随时停止时，读完首答再换专家还有多少价值？** 我们在每道题的计算、通信和调用次数上设硬上限，比较固定路线、提前停止、初始路由和根据反馈重新选人的策略。外部大模型 L 只作对照，网络不能调用它。

## 研究结论

- **赢准确率未必赢效用。** 两专家仿真中，可靠诊断后选人达到 92.1%，L 为 90%。网络少用 1 单位计算、多用 2 单位通信；按默认单价计算，效用为 0.831，低于 L 的 0.840。[价格边界与不可胜区域](results/routing/RESULTS.md)
- **把“继续问”和“换谁问”分开。** 在同一初始信息分组内，如果所有反馈下都有同一位最优候选，重选没有额外价值。三专家构造中，锁定路线的最优准确率为 86.35%；允许重选后在相同平均资源上限下为 89.41%，在较宽的逐题上限下为 94%。若平均上限收紧到 L 的实际消耗，两者都只有 68.33%。[假设与证明](docs/research/feedback-value.md)
- **最优策略不等于学到的策略。** 同一批日志、10 对种子、344,064 条转移下，主例归档均值为表格 Double Q 90.41%、DDQN 84.38%。对照环境中没有稳定排序。[决策损失与复跑差异](results/analysis/README.md)
- **原评论与语言任务未见稳定的换人净收益。** 同域评论的首次路由提升 2.46 个百分点，再换人纠正 3 条、诱错 3 条。正式语言任务主预算下，两类冻结策略在 640 道题上路径和答案逐题一致。独立的 64 道 GSM8K 新题上，先解释再作答时单模型与交接均答对 56 道。[真实任务与反例](docs/research/evidence-audit.md) · [输出顺序对照](docs/research/supplementary-experiments.md)
- **P0：通信能改变可行路径；有可识别的专家互补性时，换人确实能提高准确率。** 三专家构造中，固定逐题计算上限 5，4 bits 的总预算允许用决策编码达到 94%，原始无损消息在同预算下只能达到 82%。按原抽象平均资源记账，固定平均计算上限 4，追平 90% 至少要 $751/231$ 单位通信。独立的 345 张手写数字图上，受控分工的 S3 在等调用对照下净纠正 16 题（+4.64 点）。[实验、证明与限制](docs/research/p0-experiments.md)
- **P1：同一份日志足够做出更好的决策，而抽象成本低不一定更快。** 三个仿真环境中，经验 DP 用匹配长日志达到精确最优；主例中真实期望 Bellman 目标把同宽 DDQN 从 83.62% 提至 94.00%。GSM8K 主实验中，单独 A 与 S3 准确率相同但生成更快；S3 的抽象计算量低于 L，实际生成时间却更长。[编码、学习消融、强基线与成本](docs/research/p1-experiments.md)
- **第二轮复审：真实定长编码的计算边界不同；简单反馈路由能匹配受控重选。** 按实际位宽收费，主例追平 90% 的最小平均计算是 $130/33$（固定平均通信上限 4 bits）。长日志中，仅替换终止奖励就把主例 DDQN 提到 94.00%，仅替换后继得到 84.27%。原数字测试中，无需 D 的两比特提示规则答对 333/345，受控 S3 为 332/345。[补实验与适用范围](docs/research/second-review-experiments.md)

![三专家模型：固定一项平均预算，改变另一项；L 的虚线仅覆盖可行部分](results/analysis/figures/frontier.png)

两种仿真使用不同的专家和消息协议。图中 S2 在首答前锁定专家顺序，S3 可在首答后改选，双方均可早停。图按平均消耗限制策略，**每条实际路径仍须满足硬预算**。仿真单位、评论的特征容量和语言模型的调用单位不能跨任务换算。

## 快速核验

在仓库根目录、Python 3.12 环境下执行。以下步骤不下载模型、不访问集群，也不改写研究数据。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m orchestrator.routing.check
python -m orchestrator.routing.boundaries
python -m orchestrator.analysis.verify
```

核验包括 1,440 组解析检查、通信价格交点 0.0155、24 棵最优策略树、612 个线性规划解、120 份学习策略和 54 组反馈实验。要重建数据而非检查存档，请按[复现指南](docs/reproducibility.md)在 `runs/` 中运行。

## 按问题找实现

| 研究问题 | 实现 | 结果与理论 |
|---|---|---|
| 诊断和核验何时值得付费？ | [routing](orchestrator/routing/) · [参数](configs/base.json) | [路由仿真](results/routing/) · [核验阈值](docs/research/threshold.md) |
| 何时只有反馈重选才能胜出？ | [selection](orchestrator/selection/) | [封闭解与全局比较](docs/research/selection.md) · [参数扫描](results/selection/) |
| 学习者能找到路线、迁移到新预算吗？ | [learning](orchestrator/learning/) | [策略与迁移](docs/research/policy-experiments.md) · [训练记录](results/learning/) |
| 收益来自选人、判别还是消息格式？ | [benchmarks](orchestrator/benchmarks/) · [GPU 作业](jobs/) | [正式任务](docs/research/formal-experiments.md) · [冻结数据](results/benchmarks/) |
| 如何控制平均开销、分解决策损失？ | [analysis](orchestrator/analysis/) | [证明](docs/research/feedback-value.md) · [最优前沿与逐题分析](results/analysis/) |

[研究协议](docs/research/protocol.md) · [相关工作](docs/research/literature.md) · [实验数表](docs/research/tables.md) · [课程要求](docs/course/Course_Project.pdf) · [原始提案](docs/course/Proposal.md)

`submission/` 保存报告和对应源码。执行 `make report` 可重新编译，图表直接引用 `results/` 的矢量图，构建中间文件写入 `runs/`。独立的两专家复核记录保存在本地 `archive/`。持有本地 `tests/` 的成员可以用 `make test` 运行单元测试。
