# SI252 异构小模型网络实验

实现并运行 [Proposal.md](Proposal.md) 的 E0–E5、诊断失配扩展与调度成本扩展。交付的 [结果导读](results/RESULTS.md) 包含主要结论、逐实验图表索引及数值来源。

## 从空目录复现

使用 Python 3.12 和 [requirements.txt](requirements.txt) 中的依赖版本。当前工作区可使用 `/home/zwb/miniconda3/envs/vlm/bin/python`，其他环境安装依赖后使用对应的 Python。

```bash
python -m pip install -r requirements.txt
python routing_check.py
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments run --suite all --output results-repro --workers 8
python -m experiments verify --output results-repro
python -m experiments plot --output results-repro
```

`run --suite` 支持单独运行 `E0` 到 `E5`、`mismatch` 或 `robust`，也支持列出多个实验。同一输出目录可以重跑，已原子写入的实验分片和训练种子会被复用。训练若中断，缺失的种子从 0 回合按原种子重跑。运行配置、源码指纹和运行时版本存入 `experiment.json`。切换配置或计算源码版本时需使用新的输出目录。

## 数据与图表

- [cells.csv](results/tables/cells.csv) 每行对应一个比较配置，含预算、L 的可行性、DP 精度与效用、信息上界和比较结果。
- [policies.csv](results/tables/policies.csv) 给出各策略的精确与抽样准确率、消耗、节点用量和轨迹索引。E2 与调度扩展共享可复用的网络策略，表中的 `experiment=budgets` 通过 `run_id` 对应到两个实验。
- [comparisons.csv](results/tables/comparisons.csv) 保存相对 L 的精确差、配对差、95% 区间、双方单独答对题数和资源支配判定。L 不可行时比较指标为空。
- [pareto.csv](results/tables/pareto.csv) 按 L 强度、L 计算成本和调度开销列出 85%、90%、95% 目标的非支配硬预算与实际开销。筛选 `A_L=0.9` 可重现默认强度的同精度比较。
- [error_correlation.csv](results/tables/error_correlation.csv) 含每组独立校准题上的分类型、混合实测相关系数与理论条件相关系数。
- [training_curves.csv](results/tables/training_curves.csv)、[learning_seeds.csv](results/tables/learning_seeds.csv) 和 [learning_summary.csv](results/tables/learning_summary.csv) 保存 E5 的验证曲线、种子成绩和 2,000 次分层 bootstrap 的区间。纯精度目标的 `utility` 与准确率数值相等。效用组的 `accuracy_dp_gap` 是相对效用 DP 的精度分量，纯精度最优值另见 `cells.csv` 的 `accuracy_dp`。
- [verification.json](results/verification.json) 记录网格覆盖、每点题数、校准集数、训练次数和逐题逻辑记录数。图表在 [figures](results/figures)，每张提供 PNG 和 PDF。

### 导出和核对逐题记录

`runs/<run_id>/` 保存配置、冻结策略、轨迹矩阵和训练文件，`audit/` 保存独立的潜在任务记录。轨迹矩阵按策略和题号索引，以 `2 × 公开状态编号 + 最终预测` 编码，每题的正确性单独保存。同一策略的轨迹可以服务多个 L 强度。L 的答对指示从同题审计记录的 `large_u < A_L` 恢复，计算与通信由比较配置决定。

以下命令导出 E2 同一个比较配置下的网络与 L，各有 20,000 行。行内包含题号、最终预测、正确性、计算、通信、动作、返回消息、停止步和节点用量。

```bash
for policy in dp L; do
  python -m experiments export --output results --experiment E2 \
    --run-id budgets_overhead-0.0_C-4_M-3_objective-accuracy \
    --large-accuracy 0.90 --large-compute 4 --policy "$policy" \
    --csv "/tmp/si252-E2-$policy.csv"
done
```

实验网格与命名见 [design.py](experiments/design.py)，参数见 [base.json](configs/base.json)。E1 的四步无核验组用于匹配四步有核验组的期限与资源。调度扩展对三档 L 计算成本和三档网络调度开销做全交叉。相关误差校准、验证与测试使用分开的随机流。
