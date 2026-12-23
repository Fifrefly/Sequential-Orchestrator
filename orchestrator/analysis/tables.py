"""Render the research log's numerical appendix from the frozen CSV outputs."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from orchestrator.selection.core import frontier


def render(folder):
    def data(name):
        with (folder / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    lines = [
        "# 实验数表",
        "",
        "由 `python -m orchestrator.analysis.tables` 从 [原始结果](../../results/) 重建。准确率用百分数，差值用百分点，计算与通信用每题平均实耗。数值四舍五入，零价格只优化准确率。",
    ]

    def section(title, desc, cols):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                desc,
                "",
                "| " + " | ".join(cols) + " |",
                "|" + "---|" * len(cols),
            ]
        )

    def add(*items):
        lines.append("| " + " | ".join(str(x) for x in items) + " |")

    def avg(rows, field):
        return mean(float(r[field]) for r in rows)

    def point(rows):
        return tuple(avg(rows, f) for f in ("accuracy", "compute", "communication"))

    def stats(rows):
        scores = [100 * float(r["accuracy"]) for r in rows]
        if len(scores) != 5:
            raise ValueError("expected five seeds")
        return (
            f"{mean(scores):.2f} ± {stdev(scores):.2f}",
            f"{avg(rows, 'compute'):.3f}",
            f"{avg(rows, 'communication'):.3f}",
        )

    section(
        "固定准确率下的资源需求",
        "按策略类分别筛选已搜索的结构化消息候选。括号依次为计算、通信。两列独立求非支配对，可能对应不同策略。— 表示候选中未达到目标。只传答案时，除 L 外无候选达到 80%。",
        ["门槛", "策略", "每题上限", "平均实耗"],
    )
    fixed = data("selection/fixed")
    for target in ("0.8", "0.85", "0.9", "0.95"):
        for level in ("S0", "S1", "S2", "S3", "L"):

            def pairs(kind, target=target, level=level):
                return (
                    "、".join(
                        f"({float(r['compute']):.3f}, {float(r['communication']):.3f})"
                        for r in fixed
                        if r["mode"] == "structured"
                        and r["target"] == target
                        and r["level"] == level
                        and r["kind"] == kind
                        and r["reachable"] == "True"
                    )
                    or "—"
                )

            add(f"{float(target) * 100:.0f}%", level, pairs("cap"), pairs("actual"))

    rl = data("learning/learning")
    if len(rl) != 2400:
        raise ValueError("expected complete learning.csv")
    zero = [r for r in rl if float(r["price_c"]) == float(r["price_m"]) == 0]
    section(
        "有限题池与联合偏移",
        "各预算等权，再对五个种子求均值。训练内七点的独立策略及留出两点的直接迁移列在同一列。重训使用额外交互，DP 知道所在环境。",
        ["分布", "训练题数", "预算", "共享", "独立或迁移", "重训", "DP"],
    )
    for domain in ("iid", "shift"):
        for n in ("400", "1200", "4000"):
            for split in ("seen", "held"):
                rows = [
                    r
                    for r in zero
                    if (r["domain"], r["pool"], r["split"]) == (domain, n, split)
                ]

                def acc(method, rows=rows):
                    subset = [r for r in rows if r["method"] == method]
                    return f"{100 * avg(subset, 'accuracy'):.3f}" if subset else "—"

                add(
                    domain,
                    n,
                    split,
                    acc("shared"),
                    acc("transfer" if split == "held" else "independent"),
                    acc("retrained"),
                    f"{100 * avg(rows, 'dp'):.3f}",
                )

    section(
        "逐预算 Double DQN",
        "4,000 题，零价格。准确率列为五种子均值 ± 样本标准差。损失是同分布、同上限的精确最优准确率减学习策略准确率。",
        ["分布", "预算", "分组", "方法", "准确率", "计算", "通信", "损失"],
    )

    def group(rows, keys):
        groups = {}
        for r in rows:
            groups.setdefault(tuple(r[k] for k in keys), []).append(r)
        return sorted(groups.items())

    for (domain, c, m, s, k), rows in group(
        [r for r in zero if r["pool"] == "4000"],
        ["domain", "C", "M", "split", "method"],
    ):
        add(
            domain,
            f"{c},{m}",
            s,
            k,
            *stats(rows),
            f"{max(0, 100 * avg(rows, 'loss')):.3f}",
        )

    section(
        "学习策略的成本权衡",
        "同分布 4,000 题。在各预算内，比较不同方法与四组训练价格的五种子平均三元组。仅列经验非支配点，保留并列。此处不混入 DP 或 L，亦不按测试分数选权重。",
        ["预算", "方法", "计算价", "通信价", "准确率", "计算", "通信"],
    )
    for (c, m), rows in group(
        [r for r in rl if r["pool"] == "4000" and r["domain"] == "iid"], ["C", "M"]
    ):
        candidates = group(rows, ["method", "price_c", "price_m"])
        for idx in frontier([point(g) for _, g in candidates]):
            key, g = candidates[idx]
            add(f"{c},{m}", *key, *stats(g))

    section(
        "按调用路径选迁移来源",
        "探索性补测。使用已有独立策略，最小化合法调用序列集合的对称差大小。4,000 题，零价格，重新输入目标预算并应用目标动作掩码。",
        ["分布", "目标预算", "来源", "不同序列数", "准确率", "计算", "通信"],
    )
    for (domain, c, m, dc, dm, d), rows in group(
        data("learning/transfer"), ["domain", "C", "M", "donor_c", "donor_m", "distance"]
    ):
        add(domain, f"{c},{m}", f"{dc},{dm}", d, *stats(rows))

    section(
        "评论数据的冻结策略",
        "每个策略类按验证集选择价格。test 为同域测试，ood 为厨房用品。回退为遇到路由训练集未覆盖消息的题目比例。L 仅在 (60,8) 可行。",
        ["分布", "消息", "预算", "策略", "准确率", "计算", "通信", "回退 %"],
    )
    for r in data("benchmarks/reviews/metrics"):
        if r["selected"] == "True":
            add(
                r["split"],
                r["mode"],
                r["C"] + "," + r["M"],
                r["method"],
                f"{100 * float(r['accuracy']):.3f}",
                f"{float(r['compute']):.3f}",
                f"{float(r['communication']):.3f}",
                f"{100 * float(r['unseen']):.2f}",
            )

    section(
        "评论数据的配对差",
        "一题一对。区间为固定模型下按题重抽样 2,000 次的 95% 百分位区间。胜负只计两者对错不同的题。",
        ["分布", "消息", "预算", "对比", "差值", "区间", "胜", "负"],
    )
    for r in data("benchmarks/reviews/paired"):
        add(
            r["split"],
            r["mode"],
            r["C"] + "," + r["M"],
            r["contrast"],
            f"{100 * float(r['delta']):+.3f}",
            f"[{100 * float(r['lo']):+.3f}, {100 * float(r['hi']):+.3f}]",
            r["wins"],
            r["losses"],
        )
    section(
        "评论上的路径逐题对照",
        "结构化消息，预算 (5,6)。每行列出两种策略在同一批题目上分别采取的路径，胜负以 S3 为准。",
        ["分布", "S2", "S3", "题数", "胜", "负"],
    )
    for r in data("benchmarks/reviews/switches"):
        add(*(r[k] for k in ("split", "S2", "S3", "count", "wins", "losses")))
    section(
        "评论上的 Double DQN",
        "结构化消息，三个训练预算。五种子均值 ± 样本标准差，未做留出预算外推。",
        ["分布", "预算", "策略", "准确率", "计算", "通信"],
    )
    for (split, c, m, k), rows in group(
        data("benchmarks/reviews/learned"), ["split", "C", "M", "shared"]
    ):
        add(split, f"{c},{m}", "共享" if k == "True" else "独立", *stats(rows))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(render(a.results), encoding="utf8")
