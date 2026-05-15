#!/usr/bin/env python3
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


TARGET_COUNTS_2K = {
    "hallucination": 700,
    "reasoning": 500,
    "general": 600,
    "ocr": 200,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Build v3 hard-negative train set from teacher-scored generated negatives.")
    parser.add_argument("--teacher-glob", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--filtered-output", required=True)
    parser.add_argument("--inspect-output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--min-margin", type=float, default=0.5)
    parser.add_argument("--length-ratio-max", type=float, default=3.0)
    parser.add_argument("--min-generated-chars", type=int, default=10)
    parser.add_argument("--max-total", type=int, default=2000)
    parser.add_argument("--inspect-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def length_ratio(row: Dict) -> float:
    chosen = len(str(row.get("chosen", "")))
    rejected = len(str(row.get("rejected", "")))
    return max(chosen, rejected) / max(1, min(chosen, rejected))


def is_distinct(row: Dict) -> bool:
    chosen = " ".join(str(row.get("chosen", "")).lower().split())
    rejected = " ".join(str(row.get("rejected", "")).lower().split())
    if not chosen or not rejected:
        return False
    return chosen != rejected


def select_balanced(rows: List[Dict], max_total: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get("balance_category", "unknown"))].append(row)
    for values in groups.values():
        values.sort(key=lambda r: float(r.get("teacher_margin", 0.0)), reverse=True)

    target = dict(TARGET_COUNTS_2K)
    if max_total != 2000:
        scale = max_total / 2000.0
        target = {k: int(v * scale) for k, v in TARGET_COUNTS_2K.items()}
        while sum(target.values()) < max_total:
            for k in ("hallucination", "general", "reasoning", "ocr"):
                target[k] += 1
                if sum(target.values()) >= max_total:
                    break

    selected = []
    selected_ids = set()
    for category, count in target.items():
        take = groups.get(category, [])[:count]
        selected.extend(take)
        selected_ids.update(str(r.get("id")) for r in take)

    if len(selected) < max_total:
        leftovers = [
            row
            for values in groups.values()
            for row in values
            if str(row.get("id")) not in selected_ids
        ]
        leftovers.sort(key=lambda r: float(r.get("teacher_margin", 0.0)), reverse=True)
        selected.extend(leftovers[: max_total - len(selected)])

    rng.shuffle(selected)
    return selected[:max_total]


def to_inspect_markdown(rows: List[Dict]) -> str:
    parts = ["# reward_train_v3 hard-negative manual inspection sample\n\n"]
    for idx, row in enumerate(rows, start=1):
        parts.append(f"## Sample {idx}\n\n")
        parts.append(f"- id: `{row.get('id')}`\n")
        parts.append(f"- category: `{row.get('balance_category')}`\n")
        parts.append(f"- source: `{row.get('source')}`\n")
        parts.append(f"- image: `{row.get('image')}`\n")
        parts.append(f"- teacher_margin: `{row.get('teacher_margin')}`\n")
        parts.append(f"- teacher_score_chosen: `{row.get('teacher_score_chosen')}`\n")
        parts.append(f"- teacher_score_rejected: `{row.get('teacher_score_rejected')}`\n")
        parts.append(f"- length_ratio: `{row.get('length_ratio')}`\n\n")
        parts.append("**Query**\n\n")
        parts.append(str(row.get("query", "")).strip()[:2000] + "\n\n")
        parts.append("**Chosen**\n\n")
        parts.append(str(row.get("chosen", "")).strip()[:2500] + "\n\n")
        parts.append("**Generated Rejected**\n\n")
        parts.append(str(row.get("rejected", "")).strip()[:2500] + "\n\n")
        parts.append("**Manual check notes**\n\n")
        parts.append("- chosen better? `[ ] yes / [ ] no / [ ] unclear`\n")
        parts.append("- generated rejected is hard? `[ ] yes / [ ] no / [ ] too poor`\n")
        parts.append("- length/format acceptable? `[ ] yes / [ ] no`\n\n")
    return "".join(parts)


def main() -> None:
    args = parse_args()
    import glob

    paths = sorted(glob.glob(args.teacher_glob))
    if not paths:
        raise FileNotFoundError(f"no files matched {args.teacher_glob}")

    seen = set()
    total = 0
    status_counts = Counter()
    category_before = Counter()
    filtered = []
    reject_reasons = Counter()

    for path in paths:
        for row in read_jsonl(path):
            total += 1
            sample_id = str(row.get("id", f"{path}:{total}"))
            if sample_id in seen:
                reject_reasons["duplicate_id"] += 1
                continue
            seen.add(sample_id)
            category_before[str(row.get("balance_category", "unknown"))] += 1
            status = row.get("teacher_status")
            status_counts[str(status)] += 1
            margin = row.get("teacher_margin")
            if row.get("teacher_error") or margin is None:
                reject_reasons["teacher_error"] += 1
                continue
            row["length_ratio"] = length_ratio(row)
            if status != "agree":
                reject_reasons["teacher_not_agree"] += 1
                continue
            if float(margin) < args.min_margin:
                reject_reasons["margin_low"] += 1
                continue
            if row["length_ratio"] > args.length_ratio_max:
                reject_reasons["length_ratio_high"] += 1
                continue
            if len(str(row.get("rejected", "")).strip()) < args.min_generated_chars:
                reject_reasons["generated_too_short"] += 1
                continue
            if not is_distinct(row):
                reject_reasons["chosen_rejected_same"] += 1
                continue
            row["source_v3"] = "internvl25_base_hard_negative"
            filtered.append(row)

    selected = select_balanced(filtered, max_total=args.max_total, seed=args.seed)
    rng = random.Random(args.seed)
    inspect_rows = list(selected)
    rng.shuffle(inspect_rows)
    inspect_rows = inspect_rows[: args.inspect_count]

    write_jsonl(args.filtered_output, filtered)
    write_jsonl(args.output, selected)
    Path(args.inspect_output).write_text(to_inspect_markdown(inspect_rows), encoding="utf-8")

    report = {
        "teacher_files": paths,
        "total_rows": total,
        "unique_rows": len(seen),
        "teacher_status_counts": dict(status_counts),
        "category_before": dict(category_before),
        "filtered_count": len(filtered),
        "selected_count": len(selected),
        "selected_category_counts": dict(Counter(str(r.get("balance_category", "unknown")) for r in selected)),
        "selected_source_counts": dict(Counter(str(r.get("source", "unknown")) for r in selected)),
        "reject_reasons": dict(reject_reasons),
        "min_margin": args.min_margin,
        "length_ratio_max": args.length_ratio_max,
        "output": args.output,
        "filtered_output": args.filtered_output,
        "inspect_output": args.inspect_output,
    }
    Path(args.report).write_text(
        "# reward_train_v3 hard-negative 2k report\n\n```json\n"
        + json.dumps(report, ensure_ascii=False, indent=2)
        + "\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
