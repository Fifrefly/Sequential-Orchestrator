# 单卡真实语言模型开发试跑

**状态**　四套权重已核验。M40 上的三模型 FP16 作业与 L40 上含 14B 基线的四模型 BF16 作业均已完成 32 道开发题。运行参数、实测结果和分析口径见 [本次试跑记录](arc-development-pilot.md)。

## 为什么先固定收件人

参考 [LatentMAS 的序贯协作与任务设置](https://arxiv.org/html/2511.20639v1)，选 ARC-Challenge 做开发试跑，ARC-Easy、GSM8K 做后续任务。这里只测固定 A 给 B 的消息能否纠错或诱错。它不能验证多轮动态策略，也没有复现隐空间通信或四角色系统。

对同一道题，先让 A、B、C、L 各自独立回答。B 再各自读取 A 的答案、答案与置信度、答案与简短解释，并重新生成三次。每题共七次生成，32 题共 224 次。同一模型一次装载，串行切换，B 的三种上下文不共享输出。这个安排测的是消息的作用，无法测出多模型在线常驻的端到端延迟。

## 准备条件

- 在获准的项目目录运行。单卡任务模板为 [pilot.sbatch](../../jobs/pilot.sbatch)，默认 hexm 分区、1 张 GPU、4 个 CPU、40 GB 主存、1 小时。实际资源由调度器分配。
- 使用已安装适配该节点 CUDA 的 PyTorch 的独立 Python 环境。另需 [依赖清单](../../requirements/gpu.txt)。每个权重目录都应含本地可加载的聊天模板、分词器和因果语言模型，支持单卡 BF16。先核实 chat template 是否接受并执行 `enable_thinking=False`。
- 需在环境中导出 `PYTHON`（解释器绝对路径）、`PILOT_DIR`（专用可写目录）、`MODEL_A`、`MODEL_B`、`MODEL_C`、`MODEL_L`（四个不同本地权重目录）和 `REV_A`、`REV_B`、`REV_C`、`REV_L`（对应不可变版本标识）。版本由操作者提供，脚本不校验全部权重文件的内容。试跑后保存环境版本、权重校验信息、GPU 型号和作业日志。
- 准备清单时需要允许访问数据集或已有缓存。作业阶段强制离线。只读阶段不执行以下命令。
- 已有固定版本 Parquet 时，可给 `prepare` 传入 `--local-parquet` 从本地生成清单。生成器会记录该文件的 SHA-256。

```bash
# 在获准的环境安装补充依赖，或直接复用已有环境
"$PYTHON" -m pip install -r requirements/gpu.txt

# 在项目根目录执行。每个任务、数据划分和模型版本组合使用全新目录
"$PYTHON" -m orchestrator.benchmarks.llm prepare "$PILOT_DIR" --task ARC-Challenge --split train --limit 32
bash -n jobs/pilot.sbatch
sbatch jobs/pilot.sbatch

# 等作业完整结束后独立重算
"$PYTHON" -m orchestrator.benchmarks.llm score "$PILOT_DIR"
```

[采集器](../../orchestrator/benchmarks/llm.py)支持 `ARC-Challenge`、`ARC-Easy` 和 `gsm8k`。题目由任务名及题面摘要排序取前 N 条，清单包含数据指纹和标准答案，模型仅收到题目、格式要求和指定前文。开发题需从后续路由训练与最终评测中剔除。清单已存在时拒绝重建。相同设置下可重启作业，逐条跳过已完成键。禁止多进程同时写同一目录。配置更改或尾行截断需先检查日志，另建目录重新采集。

三模型试跑仅需设置 A、B、C 的路径与版本。使用支持该卡型的 Python 环境及专用目录，提交时将 `--without-baseline --precision fp16` 放在 `pilot.sbatch` 后。评分时将 `--without-baseline` 放在运行目录参数后。每题六次生成，32 题共 192 条。

## 验收和待测项

- [ ] 核对 `questions.jsonl` 的题数、唯一 ID 和答案格式。检查每个启用的模型各有 32 条独立记录，`handoff.jsonl` 有 96 条且父记录、收件人版本一致。开发阶段先用小清单估算每小时可完成的题量。
- [ ] 核对严格 JSON 成功率、选项标签及数字解析。无效输出按错误计，A 解析失败时仍给 B 发送含空值的消息。记录这一比例。生成上限为 192 个新 token，解释在提示中要求至多 40 词，实际转发最多 400 个字符。
- [ ] 比较 B 独立与各类交接的纠正数、诱错数、净变化及按题配对区间。输出含输入和生成 token 数、累计生成秒数、峰值已分配显存、转发 UTF-8 字节。交接行仅含 B 的生成成本，完整路径还需计 A。计时不含加载、排队、分词及消息组装。
- [ ] 冻结模型、解析规则、预算、任务及测试题量后，另采独立评测数据。把顺序、消息和收件人一起作为上下文标识。若路线受前文影响，必须重生成该分支，不能从独立答案推断。
- [ ] 真实 LLM 上的 S0 到 S3、独立及预算条件 RL、真实时延与成本前沿仍待验证。需另行实现有上下文的动态采集和评估，不能用本试跑或二元评论回放替代。
