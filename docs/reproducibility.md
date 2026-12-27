# 复现指南

以下命令从仓库根目录运行，示例使用 Bash。只核查报告时无需下载数据或启动 GPU 作业。`results/` 是报告证据，`runs/` 是本地重建区；完整重跑请选择空目录。不要跨源码、Python 或 NumPy 版本续跑。

## 环境与快速验收

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
make check
```

没有 Make 时见[等价命令](../README.md)。默认依赖覆盖全部 CPU 模块和本地测试。持有本地 `tests/` 的成员可以另行执行 `make test`。归档使用的独立环境分别见[两专家仿真](../requirements/routing.txt)、[反馈前沿与归因](../requirements/analysis.txt)及本地 `archive/requirements-routing.txt`。这些文件记录不同运行的版本，请分别创建环境。GPU 采集另需兼容设备的 PyTorch、[补充依赖](../requirements/gpu.txt)、模型和数据分片。

`orchestrator.analysis.verify` 默认只读归档。它检查源文件和数据指纹，重放策略，核验资源约束、LP 对偶上界和逐题纠错算术。归档有 24 项精确策略、612 个前沿解、120 份学习策略、2,832 条访问历史、54 组反馈配置与 36,075 条配对记录。后两项含同一道题的重复对照。

## P0：通信边界与独立重选测试

[实验协议、命题和结论](research/p0-experiments.md) · [归档结果](../results/p0/)

```bash
P0=runs/p0-repro
python -m orchestrator.analysis.p0_communication --out "$P0"
python -m orchestrator.analysis.p0_boundary --out "$P0"
python -m orchestrator.benchmarks.p0_reviews \
  --joint results/benchmarks/reviews/joint.csv --out "$P0"
python -m orchestrator.benchmarks.p0_digits freeze --frozen "$P0/digits-frozen.json"
python -m orchestrator.benchmarks.p0_digits score \
  --frozen "$P0/digits-frozen.json" --out "$P0"
```

使用新的输出目录。无需网络或 GPU；数字数据随 scikit-learn 安装。`freeze` 不生成测试回复，也不会覆盖已有的冻结文件。`score` 验证冻结的源文件、依赖版本、数据和模型指纹，再在独立测试集上评分。只核验原始冻结规则，可在 `score` 中用 `--frozen results/p0/digits-frozen.json`，保留本地输出目录。同环境下用 `diff -qr results/p0 "$P0"` 检查一致性；跨平台数值差异以可行性、目标值、精确证书和配对计数为准，不要求浮点 CSV 逐字节一致。

验收应有 84 个硬预算值、98 个逆向 LP 点（63 个可行、35 个不可行）、160 组评论回放。在 345 条数字测试上，主比较和等调用对照均为纠正 16、诱错 0；等调用对照应有 167 次直接换专家，且双方逐题实耗都为 5 计算单位、4 bits。

## P1：编码、学习、基线与成本

[协议与结论](research/p1-experiments.md) · [归档表](../results/p1/)

```bash
P1=runs/p1-repro
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m orchestrator.analysis.p1_encoding --out "$P1"
python -m orchestrator.analysis.p1_learning --workers 3 --out "$P1"
python -m orchestrator.benchmarks.p1_baselines --out "$P1"
python -m orchestrator.benchmarks.p1_costs --out "$P1"
make test-p1
diff -qr results/p1 "$P1"
```

四个入口只读原始归档，不下载模型或启动 GPU 作业。学习实验默认三环境、每环境 10 个配对种子，含有调用日志之外的 oracle 机制对照；单种子开发试跑可用 `--cases high --seeds 1 --workers 1`，另用输出目录。归档的实测 GPU 生成时间与在线端到端时间是两个不同口径；复跑代码不重新测量。硬性验收是 960 个精确编码点、30 个配对种子、640 道正式 LLM 题、26,240 条归档费用路径和 108 条独立在线记录。同环境可逐字节比较，跨平台先核查合法性、精确值、配对正确性及误差，不把 DDQN 的跨平台浮点轨迹当作逐字节要求。`make test-p1` 使用随仓库分发的新增回归测试，不依赖原本被忽略的 `tests/`。

## 第二轮复审：定长边界、目标分离与数字强基线

[协议与结论](research/second-review-experiments.md) · [归档表](../results/review2/)

```bash
R2=runs/review2-repro
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m orchestrator.analysis.r2_fixed_encoding --out "$R2"
python -m orchestrator.analysis.r2_learning --workers 4 --out "$R2"
python -m orchestrator.benchmarks.r2_digits --out "$R2"
python -m orchestrator.analysis.r2_learning --verify-only --out "$R2"
make test-review2
diff -qr results/review2 "$R2"
```

使用新目录；不需要网络和 GPU。本轮独立归档 13 个产物。验收：203 个固定编码中只有 5 个在主例可达 90%；计算、通信边界分别为 $130/33$ 和 $751/231$；三个环境各 10 个种子、两档日志、六种方法，回放 360 个所选策略，核验 1,440 个候选检查点和 240 份日志/梯度采样快照；数字任务 14 个方法，原分区加 30 次预定重划分。已纠正的最少符号表不放在第二份归档，由上一节的 `p1_encoding` 重建。复跑核验最长日志的普通 DDQN 和两项目标都替换的对照与同环境 P1 归档相符；不同平台的网络轨迹和浮点 CSV 不保证逐字节相同。

## 反馈、最优前沿和学习归因

```bash
python -m orchestrator.analysis.run --suite all --workers 3 --output runs/analysis
python -m orchestrator.analysis.verify --output runs/analysis
python -m orchestrator.analysis.figures --output runs/analysis
```

只重建部分结果时，`run` 与 `verify` 都传相同的 `--suite theory frontier`，或 `attribution`、`feedback`。图表依赖完整的四套输出。`run` 会核验已有文件再跳过；有缺失、输入变化或需要重新训练时换一个新目录。`--replace` 仅用于明确要覆盖的本地重建目录。

**如何判断复跑是否一致。** 先查可行性与目标值，再比较每个种子的动作、检查点和准确率，不要要求不同平台的浮点字符串、并列解或神经网络轨迹逐字节相同。Windows / Python 3.13.6 归档主例长训练为表格 90.41%、DDQN 84.38%，配对差 6.04 点。macOS / Python 3.12.16、根目录依赖复跑为 90.41%、83.62%，配对差 6.80 点。三环境共 7 个长训练 DDQN 种子的精度与归档不同：high 1、6；low 1、8；boundary 1、7、8。在同一台机器上用迁移前的实现复跑这 7 组，动作表、检查点与准确率和迁移后相同。尚不能确定跨环境差异的具体原因。表格法及短训练精度未出现同类变化，前沿精度差小于 $10^{-12}$，反馈对照的精度、配对差、区间与改选次数一致。主表使用同一轮归档，不拼接不同运行。

## 诊断、核验与双预算

```bash
python -m orchestrator.routing run --suite E8 --workers 2 --output runs/asymmetry
python -m orchestrator.routing verify --deep --output runs/asymmetry
python -m orchestrator.routing plot --output runs/asymmetry
```

E8 应有 36 个比较配置、180 份策略重放。完整复现将 `E8` 改成 `all`，三条命令统一换到新的目录（例如 `runs/routing`），预留至少 320 MiB 加临时空间。完整实验包含 E0–E8、诊断失配和调度开销，验收数是 10,990 个比较配置、135 次训练、13,820 份策略重放。[默认配置](../configs/base.json) · [结果和口径](../results/routing/RESULTS.md)

逐题导出需先完整运行或至少生成所需实验的分片。例如：

```bash
python -m orchestrator.routing export --output runs/routing --experiment E2 \
  --run-id budgets_overhead-0.0_C-4_M-3_objective-accuracy \
  --large-accuracy 0.90 --large-compute 4 --policy dp --csv runs/dp.csv
```

## 三专家机制与迁移

```bash
mkdir -p runs/selection runs/learning
python -m orchestrator.selection.certificate
python -m orchestrator.selection.exact --out runs/selection
python -m orchestrator.selection.noise runs/selection/noisy-difficulty.csv
python -m orchestrator.learning.ddqn --out runs/learning/learning.csv
python -m orchestrator.learning.transfer runs/learning
python -m orchestrator.learning.attribution runs/learning
python -m orchestrator.learning.transfer_new_routes runs/learning/transfer-new-routes.csv
```

`exact` 会用两专家的归档期限表交叉核对 198 组参数。跨预算训练为独立的 600 次训练，不是匹配回放实验。单环境双方法对照另见[控制实验](research/supplementary-experiments.md)。若只重建[数表附录](research/tables.md)，执行 `mkdir -p runs` 后运行 `python -m orchestrator.analysis.tables results runs/tables.md`，无需训练。

## 真实任务

**语言任务离线评分。** 只复制评分必需的输入，不复制已有评估目录。冻结数据和模型权重会进行指纹检查。以下命令不运行语言模型。

```bash
R=results/benchmarks/llm-formal-bf16
T=runs/llm
mkdir -p "$T"
cp -R "$R"/{manifest,labels,records,frozen.json,rl-frozen.json,rl-frozen.npz} "$T/"
python -m orchestrator.benchmarks.llm_evaluation evaluate "$T"
diff -qr "$R/evaluation" "$T/evaluation"
python -m orchestrator.benchmarks.terminal "$R" runs/terminal
mkdir -p runs/gsm
python -m orchestrator.benchmarks.answer_order score results/benchmarks/gsm-a40 runs/gsm
```

**评论。** 只重算反馈对照可用[已保存的联合预测](../results/benchmarks/reviews/joint.csv)，见[冻结与回放命令](research/feedback-routing.md)。要从文本重新拟合，先从[数据发布方](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/)取得 `processed_acl.tar.gz`，把 `ARCHIVE` 设为本地路径。程序核验压缩包 SHA-256。

```bash
python -m orchestrator.benchmarks.reviews "$ARCHIVE" --out runs/benchmarks/reviews
python -m orchestrator.benchmarks.diagnostics runs
```

**重新生成回复。** 见[正式采集协议](research/formal-experiments.md)、[试跑环境](research/gpu.md)与 [Slurm 模板](../jobs/)。按集群修改分区、账户、模型路径和解释器。提交作业时从仓库根目录启动；若另指定工作目录，须在 `PYTHONPATH` 中保留仓库根目录。离线计分时间不是 GPU 端到端时延。发布原始题干或回复前请核对数据与模型的再分发条件。

## 编译手稿

在安装了 LuaLaTeX、`latexmk`、`ctex`、`luatexja` 和 Fandol 字体的 TeX Live 环境中执行 `make report`。编辑器中也请选择 LuaLaTeX。它为 Fandol 常规体和粗体嵌入 `ToUnicode` 映射，避免依赖阅读器外部的中文字符映射表。构建从 `submission/` 解析 `../results/` 的矢量图，中间文件放在 `runs/report/`，成功后才更新 `submission/report.pdf`。只转发 PDF 无需附件；编译源码需要保留仓库内图表路径。
