# SI252 异构小模型的序贯编排

[书面报告](submission/report.pdf) · [14 页答辩幻灯片](submission/SI252-slides.pptx) · [结果导读](results-v2/RESULTS.md) · [实验配置](configs/base.json)

在预算固定的二元分类仿真中，系统可以先诊断题型、选择专家并核验答案。精确 DP 求解给定信息协议下的最优策略。表格 Q-learning 从公开历史和奖励学习。全套实验包含 E0–E8、诊断失配 mismatch 和调度开销 robust。

**默认结果**为 DP 准确率 92.1%，L 为 90%。按默认价格计费时，网络效用 0.831，L 为 0.840。计算上限 4、通信上限 3 时，自适应策略比可早停固定顺序高 10.85 个百分点。结论限于设定的仿真模型。

## 环境与快速核验

从仓库根目录运行。v2 在 Windows、Python 3.13.6 下验证，依赖版本见 requirements-v2.txt。原始 Python 3.12 运行的 requirements.txt 保持不变。可使用独立虚拟环境。

```powershell
python -m pip install -r requirements-v2.txt
python routing_check.py
python -m experiments.boundaries
python -m pytest -q
```

以上命令也适用于 Linux。前两个检查分别验证 1,440 组路由公式与信息上界，以及默认通信价格边界两侧的最优效用。测试另覆盖观测后验、核验临界值、非对称采样、非法动作、种子重复、配对区间与检查点选择。

快速运行可只选 E8，输出到新目录。若需单独执行其他实验，将 E8 替换为对应名称，例如 `--suite E2 E6 E7`。

```text
python -m experiments run --suite E8 --output results-quick --workers 2
python -m experiments verify --output results-quick --deep
python -m experiments plot --output results-quick
```

## 完整复现

第一次使用空的 results-repro 目录，预计需要约 320 MiB 数据空间，另预留 Python 环境和临时文件空间。复跑相同版本可以续跑。切换计算源码、基础配置、Python 或 NumPy 版本时请使用新的输出目录。源码和运行时指纹写入 experiment.json。

**Windows PowerShell**

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m experiments run --suite all --output results-repro --workers 8
python -m experiments verify --output results-repro --deep
python -m experiments plot --output results-repro
```

**Linux / Bash**

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments run --suite all --output results-repro --workers 8
python -m experiments verify --output results-repro --deep
python -m experiments plot --output results-repro
```

`verify` 检查覆盖范围、轨迹编码、抽样偏差、预算单调性和训练记录。`--deep` 另外逐一重放冻结策略，按动作重新记账并核对公开状态、精确和样本指标、所选检查点以及 CSV 内容。完整复现的验收值为 10,990 个比较配置、135 次训练和 13,820 份策略记录。请在运行实验的同一环境中核验，浮点序列化会受运行时影响。

仓库的 results 是原始 E0–E5 存档。results-v2 是本次运行的表格、图和核验记录。v2 原始 runs 和 audit 目录在本机保留，未放入轻量提交包。独立复现时先执行 run，再对同一个输出目录使用 verify 或 export。默认输出路径是 results-v2，为保护现有记录建议显式指定新目录。

## 实验索引

| 实验 | 问题 | 主要输出 |
|---|---|---|
| E0、E1 | 解析边界与先验偏斜 | cells.csv，决策边界图 |
| E2 | 相同硬预算下的胜负、同精度资源前沿 | adaptation.csv、pareto.csv |
| E3 | 专长差异与共享错误的影响 | error_correlation.csv、cells.csv |
| E4 | 通信定价与消融 | E4_price_threshold.pdf、E4_ablation.pdf |
| E5 | 五种子学习误差、原始 bootstrap 区间 | learning_summary.csv、E5_common.csv |
| E6 | 相同预算下放宽调用期限与开放核验 | horizons.csv |
| E7 | 十种子训练与验证并列选择 | E7_resources.csv、E7_common.csv |
| E8 | 专家能力发生非对称偏移 | asymmetry.csv |
| mismatch、robust | 诊断参数失配与调度开销 | cells.csv、comparisons.csv |

E6 的 H2、H3、H4 分别允许最多 2、3、4 次调用，V0 和 V1 表示禁用和允许核验。E7 精度训练的 q0 和 q0_efficient 共用种子 0 的检查点，后者优先选择验证准确率最高且资源价格最低的检查点。末尾加 _bayes 的版本只用于诊断终止预测损失。E8 的 offset 将专家 A 两类能力同时上调、B 同时下调，缺省为零。

## 逐题导出与报告编译

在完成全部复现后，以下命令各导出 20,000 行。每行含题号、最终预测、正确性、消耗、动作、消息、停止步和节点用量。L 用同一题目的潜在随机数与指定强度比较。仅在可行时导出 L。

```text
python -m experiments export --output results-repro --experiment E2 --run-id budgets_overhead-0.0_C-4_M-3_objective-accuracy --large-accuracy 0.90 --large-compute 4 --policy dp --csv results-repro/dp.csv
python -m experiments export --output results-repro --experiment E2 --run-id budgets_overhead-0.0_C-4_M-3_objective-accuracy --large-accuracy 0.90 --large-compute 4 --policy L --csv results-repro/L.csv
python -m experiments export --output results-repro --experiment E7 --run-id E7_point-default_objective-accuracy --policy q0_efficient --csv results-repro/q0-efficient.csv
```

报告使用随包的 results-v2/figures 中的矢量图。安装带 ctex 和 Fandol 字体的 TeX Live 后，在 submission 目录执行两次 `xelatex -interaction=nonstopmode -halt-on-error report.tex`。署名与实际贡献分别由 authors.tex 和 contributions.tex 引入。PowerPoint 的标题、表格与讲者备注均可直接编辑。

## 提交包

运行 `python submission/package.py` 可在 submission 下重新生成 SI252-project.zip。压缩包保留代码、38 项测试、报告及其 LaTeX 源文件、可编辑的 14 页幻灯片、15 张 CSV 表和 18 组 PDF/PNG 图。无需下载外部数据。原始训练分片、冻结策略与潜在题目可以通过完整复现命令重建。
