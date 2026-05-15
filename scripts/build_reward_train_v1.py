#!/usr/bin/env python3
import argparse
import glob
import json
import math
import os
import random
from collections import Counter, defaultdict
from statistics import mean


TARGET_RATIOS = {
    "hallucination": 0.35,
    "reasoning": 0.25,
    "general": 0.25,
    "ocr": 0.15,
}


OCR_KEYWORDS = (
    "text", "read", "word", "letter", "written", "sign", "number", "digit",
    "label", "logo", "document", "receipt", "table", "chart", "graph", "ocr",
)
REASONING_KEYWORDS = (
    "why", "how many", "count", "calculate", "sum", "total", "compare",
    "which", "more", "less", "left", "right", "before", "after", "reason",
    "infer", "deduce", "because", "math", "difference",
)
HALLUCINATION_KEYWORDS = (
    "is there", "are there", "can you see", "visible", "present", "exist",
    "does the image", "in the image", "not", "any", "object", "person",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build high-confidence balanced reward_train_v1.")
    parser.add_argument("--teacher-glob", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--filtered-output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--min-margin", type=float, default=0.5)
    parser.add_argument("--length-ratio-max", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-total", type=int, default=0, help="0 means largest feasible balanced set.")
    return parser.parse_args()


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                yield {"_parse_error": repr(exc), "_path": path, "_line_no": line_no}


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def classify(row):
    text = " ".join(
        str(row.get(k, "")) for k in ("query", "question", "prompt", "chosen", "rejected")
    ).lower()
    if any(k in text for k in OCR_KEYWORDS):
        return "ocr"
    if any(k in text for k in REASONING_KEYWORDS):
        return "reasoning"
    if any(k in text for k in HALLUCINATION_KEYWORDS):
        return "hallucination"
    return "general"


def length_ratio(row):
    chosen_len = len(str(row.get("chosen", "")))
    rejected_len = len(str(row.get("rejected", "")))
    short = max(1, min(chosen_len, rejected_len))
    long = max(chosen_len, rejected_len)
    return long / short


def quantiles(values, probs):
    if not values:
        return {p: None for p in probs}
    values = sorted(values)
    out = {}
    for p in probs:
        idx = min(len(values) - 1, max(0, int(round((len(values) - 1) * p))))
        out[p] = values[idx]
    return out


def largest_balanced_total(counts, max_total):
    feasible = []
    for cat, ratio in TARGET_RATIOS.items():
        if ratio <= 0:
            continue
        feasible.append(math.floor(counts.get(cat, 0) / ratio))
    total = min(feasible) if feasible else 0
    if max_total:
        total = min(total, max_total)
    return max(0, total)


def select_balanced(rows, seed, max_total):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["balance_category"]].append(row)
    for values in groups.values():
        rng.shuffle(values)

    counts = {cat: len(values) for cat, values in groups.items()}
    total = largest_balanced_total(counts, max_total)
    if total <= 0:
        return [], counts, {}

    target_counts = {cat: int(math.floor(total * ratio)) for cat, ratio in TARGET_RATIOS.items()}
    remainder = total - sum(target_counts.values())
    for cat in sorted(TARGET_RATIOS, key=lambda c: TARGET_RATIOS[c], reverse=True):
        if remainder <= 0:
            break
        target_counts[cat] += 1
        remainder -= 1

    selected = []
    actual_counts = {}
    for cat, target in target_counts.items():
        take = min(target, len(groups.get(cat, [])))
        actual_counts[cat] = take
        selected.extend(groups.get(cat, [])[:take])
    rng.shuffle(selected)
    return selected, counts, actual_counts


def main():
    args = parse_args()
    paths = sorted(glob.glob(args.teacher_glob))
    if not paths:
        raise FileNotFoundError(f"no teacher files matched {args.teacher_glob}")

    total_rows = 0
    parse_errors = 0
    teacher_errors = 0
    agree = reject = tie = 0
    margin_pass = 0
    length_pass = 0
    seen = set()
    duplicate_ids = 0
    margins = []
    source_before = Counter()
    source_after = Counter()
    cat_before = Counter()
    cat_after = Counter()
    filtered = []

    for path in paths:
        for row in read_jsonl(path):
            total_rows += 1
            if row.get("_parse_error"):
                parse_errors += 1
                continue
            sample_id = str(row.get("id", row.get("_sample_id", f"{path}:{total_rows}")))
            if sample_id in seen:
                duplicate_ids += 1
                continue
            seen.add(sample_id)
            source_before[str(row.get("source", "unknown"))] += 1
            if row.get("teacher_error") or row.get("teacher_margin") is None:
                teacher_errors += 1
                continue
            margin = float(row["teacher_margin"])
            margins.append(margin)
            status = row.get("teacher_status")
            if status == "agree":
                agree += 1
            elif status == "reject":
                reject += 1
            else:
                tie += 1
            category = classify(row)
            cat_before[category] += 1
            ratio = length_ratio(row)
            row["balance_category"] = category
            row["length_ratio"] = ratio
            row["teacher_margin_abs"] = abs(margin)

            if status == "agree" and margin >= args.min_margin:
                margin_pass += 1
                if ratio <= args.length_ratio_max:
                    length_pass += 1
                    source_after[str(row.get("source", "unknown"))] += 1
                    cat_after[category] += 1
                    filtered.append(row)

    filtered.sort(key=lambda r: (str(r.get("id", r.get("_sample_id", "")))))
    selected, available_by_cat, selected_by_cat = select_balanced(
        filtered, args.seed, args.max_total
    )
    selected.sort(key=lambda r: (str(r.get("id", r.get("_sample_id", "")))))

    write_jsonl(args.filtered_output, filtered)
    write_jsonl(args.output, selected)

    q = quantiles(margins, [0.1, 0.25, 0.5, 0.75, 0.9])
    report = []
    report.append("# reward_train_v1 构建报告\n")
    report.append("## 目标\n")
    report.append(
        "基于 IXC2.5-Reward teacher 对 reward_train_v0 打分，保留 teacher 同意且 margin 较高的偏好对，"
        "再做 length filter 和启发式类别均衡，得到下一阶段 scalar reward model 训练集。\n"
    )
    report.append("## 参数\n")
    report.append(f"- teacher 文件: `{args.teacher_glob}`\n")
    report.append(f"- min teacher margin: `{args.min_margin}`\n")
    report.append(f"- max chosen/rejected length ratio: `{args.length_ratio_max}`\n")
    report.append(f"- 类别目标比例: `{TARGET_RATIOS}`\n")
    report.append("## 统计\n")
    report.append(f"- teacher 原始行数: {total_rows}\n")
    report.append(f"- 去重后样本数: {len(seen)}\n")
    report.append(f"- JSON 解析错误: {parse_errors}\n")
    report.append(f"- teacher 推理错误: {teacher_errors}\n")
    report.append(f"- duplicate id: {duplicate_ids}\n")
    report.append(f"- teacher agree/reject/tie: {agree}/{reject}/{tie}\n")
    report.append(f"- teacher agree 且 margin >= {args.min_margin}: {margin_pass}\n")
    report.append(f"- 通过 length filter: {length_pass}\n")
    report.append(f"- filtered 输出: `{args.filtered_output}`，{len(filtered)} 条\n")
    report.append(f"- balanced v1 输出: `{args.output}`，{len(selected)} 条\n")
    report.append("## Margin 分布\n")
    report.append(f"- mean: {mean(margins) if margins else None}\n")
    for p, value in q.items():
        report.append(f"- q{int(p * 100)}: {value}\n")
    report.append("## Source 分布\n")
    report.append(f"- 原始 scored source: `{dict(source_before)}`\n")
    report.append(f"- filtered source: `{dict(source_after)}`\n")
    report.append("## 启发式类别分布\n")
    report.append(f"- scored category: `{dict(cat_before)}`\n")
    report.append(f"- filtered category: `{dict(cat_after)}`\n")
    report.append(f"- balance 可用类别数: `{available_by_cat}`\n")
    report.append(f"- balance 选中类别数: `{selected_by_cat}`\n")
    report.append("## 说明\n")
    report.append(
        "当前 reward_train_v0 没有 VLRewardBench 的官方类别标签，因此这里的 general / hallucination / reasoning / OCR "
        "是基于 query/answer 关键词的启发式分桶。训练时可以直接用 balanced v1，也可以使用 filtered 全量集并按 "
        "`balance_category` 做采样权重。\n"
    )
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write("".join(report))

    summary = {
        "teacher_files": paths,
        "total_rows": total_rows,
        "unique_rows": len(seen),
        "teacher_errors": teacher_errors,
        "agree": agree,
        "reject": reject,
        "tie": tie,
        "margin_pass": margin_pass,
        "length_pass": length_pass,
        "filtered_count": len(filtered),
        "balanced_count": len(selected),
        "source_after": dict(source_after),
        "cat_after": dict(cat_after),
        "selected_by_cat": selected_by_cat,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
