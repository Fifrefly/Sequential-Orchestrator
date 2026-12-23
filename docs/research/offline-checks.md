# 复审附录 · 离线核对与经验上限

对应[复审结论](evidence-audit.md)。以下命令从项目根目录执行。采用项目的 Python 3.12 虚拟环境。新文件仅生成在临时目录中，不覆盖正式评测。复算使用现有冻结策略，不能替代重跑 GPU 生成。

## 已复查的项目

- `pytest` 通过 65 项。SHA256SUMS 和 code-SHA256SUMS 在正式目录校验通过，指纹对应归档内的采集源码快照，不是重构后的 Python 路径。
- 开发 96 题、训练 320 题、测试 640 题。重建归一题干分组及 UID，跨划分无重复。分别核对 600、960、3,712 条记录，从原始文本重新解析、重建提示与父记录关系、消息长度和唯一键，无不一致。108 条在线路径与回答均与各自同题同策略的离线版本一致。
- `orchestrator.benchmarks.llm_evaluation evaluate` 重建报告、分预算结果、逐题路径、主要配对差、RL 结果和生成统计，六个文件均与保存版本逐字节一致。原始生成内容没有独立的第三方签名，内部一致性校验不提供来源证明。
- 重新计算 198 组旧版期限对照、两专家证书、945 个三专家点、固定预算与固定准确率、60 个难度扰动点以及 90 行新路线外推。以本地原始评论压缩包重建 joint、metrics、paired 三表。对应文件逐字节一致。未重跑 600 次旧训练、评论 RL 或 GPU 作业。

```bash
set -eu
R=results/benchmarks/llm-formal-bf16
T="$(mktemp -d)"
P=.venv/bin/python
(cd "$R" && shasum -a 256 -c SHA256SUMS && shasum -a 256 -c code-SHA256SUMS)
cp -R "$R"/{manifest,labels,records,frozen.json,rl-frozen.json,rl-frozen.npz} "$T/"
"$P" -m orchestrator.benchmarks.llm_evaluation evaluate "$T"
diff -qr "$R/evaluation" "$T/evaluation"
"$P" -m orchestrator.selection.exact --out "$T"
"$P" -m orchestrator.selection.noise "$T/noisy-difficulty.csv"
"$P" -m orchestrator.learning.transfer_new_routes "$T/transfer-new-routes.csv"
for k in budget dependence fixed selection noisy-difficulty; do
    cmp "results/selection/$k.csv" "$T/$k.csv"
done
cmp results/learning/transfer-new-routes.csv "$T/transfer-new-routes.csv"
# 若有与研究日志中 SHA-256 相同的评论压缩包，将其路径设为 ARCHIVE
if [ -n "${ARCHIVE:-}" ]; then
    "$P" -m orchestrator.benchmarks.reviews "$ARCHIVE" --out "$T/reviews"
    for k in joint metrics paired; do
        cmp "results/benchmarks/reviews/$k.csv" "$T/reviews/$k.csv"
    done
fi
```

## 新增事后诊断的可执行代码

将下面的 Python 代码从根目录通过 `.venv/bin/python -` 运行。只读结果文件。固定训练排名和阈值，按历史的可见消息分组，在每组上选择能达到最大正确题数的动作。递归深度有限，叶子按原投票规则计分。S2 在首次专家回答前枚举全部可行顺序，然后只允许早停或依次执行。S3 每步枚举下一动作。由于同一历史内不能按真值拆组，这个计算不会给每道题任意挑人。**优化本身用到了整批测试标签**，数值只描述该样本的可达上限。末尾数字为正则提取的最后一个数值，经项目现有数值规范化后比较，缺失按错误计，不验证数字的语义。

```python
import csv, json, re
from collections import defaultdict
from pathlib import Path
from orchestrator.benchmarks.llm import normalize
from orchestrator.benchmarks.llm_evaluation import bundle
from orchestrator.benchmarks.llm_policy import CAPS, legal, reply, symbol, terminal

root = Path("results/benchmarks/llm-formal-bf16")
items, gold, blind, ctx = bundle(root, "test")
specs = json.loads((root / "frozen.json").read_text())["policies"]
with (root / "evaluation/paths.csv").open() as f:
    paths = {(r["uid"], r["budget"], r["structured"], r["strategy"]):
             (r["path"], r["answer"]) for r in csv.DictReader(f)}
pairs = [(v, paths[i,b,m,"S2"]) for (i,b,m,s),v in paths.items() if s == "S3"]
assert len(pairs) == 6400 and all(a == b for a,b in pairs)

def last_num(reason):
    parts = re.findall(r"(?<![\d.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", reason)
    return normalize(parts[-1], []) if parts else None

for task, qs in items.items():
    src = "ARC-Challenge" if task == "ARC-Easy" else task
    spec = next(s["policy"] for s in specs if s["source"] == src and
                s["budget"] == "main" and s["structured"] and s["level"] == 3)
    rank, threshold = spec["ranking"], spec["threshold"]
    lengths = {q["uid"]:len(q["stem"].split()) for q in qs}
    ids = list(lengths)
    data = {i:{a:reply(blind[a][i], True) for a in "ABC"} for i in ids}

    def best(group, path, dynamic, lock=None):
        # lock=None 允许选择后续路线，空字符串只允许停。
        experts = path.replace("D","")
        score = -1
        if experts:
            score = sum(terminal({a:data[i][a] for a in experts}, rank)
                        == gold[i] for i in group)
        if not dynamic and lock is None:
            # S2 可以首先做 D，在两个分支内分别锁定专家顺序。
            def plans(prefix):
                for a in legal(path+prefix, CAPS["main"]):
                    if a != "D":
                        yield prefix+a
                        yield from plans(prefix+a)
            score = max([score] + [best(group, path, False, p) for p in plans("")])
            actions = "D" if path == "" else ""
        else:
            actions = legal(path, CAPS["main"]) if lock is None else lock[:1]
        for a in actions:
            split = defaultdict(list)
            for i in group:
                k = (lengths[i] > threshold if a == "D" else
                     symbol(data[i][a], [data[i][j] for j in experts]))
                split[k].append(i)
            value = sum(best(g, path+a, dynamic, None if lock is None else lock[1:])
                        for g in split.values())
            score = max(score, value)
        return score

    union = sum(any(data[i][a][0] == gold[i] for a in "ABC") for i in ids)
    print(task, "union, S2*, S3*", union, best(ids,"",False), best(ids,"",True))
    if task != "gsm8k":
        continue
    for a in "AL":
        print(a, "answer, last", sum(blind[a][i]["answer"] == gold[i] for i in ids),
              sum(last_num(blind[a][i]["reason"]) == gold[i] for i in ids))
    subset = ids[:64]
    t = ctx["C"]["text"]
    subsets = [blind["A"], blind["L"], blind["C"], ctx["C"]["answer"],
               ctx["C"]["structured"], t]
    print("A L C C_ans C_struct C_text",
          [sum(model[i]["answer"] == gold[i] for i in subset) for model in subsets])
    fixed = [i for i in subset if blind["A"][i]["answer"] != gold[i]
             and t[i]["answer"] == gold[i]]
    print("rescued, last matches", len(fixed),
          sum(last_num(blind["A"][i]["reason"]) == gold[i] for i in fixed))
    print("wire over 192", sum(t[i]["transmitted_bytes"] > 192 for i in subset),
          sum(t[i]["transmitted_bytes"] + reply(t[i], True)[2] > 192 for i in subset))
```

预期结果如下。

```text
ARC-Challenge union, S2*, S3* 244 232 232
gsm8k union, S2*, S3* 74 56 56
A answer, last 54 182
L answer, last 89 140
A L C C_ans C_struct C_text [12, 23, 8, 5, 6, 45]
rescued, last matches 34 33
wire over 192 12 17
ARC-Easy union, S2*, S3* 126 124 124
```
