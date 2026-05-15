#!/usr/bin/env python3
import argparse
import glob
import json
import os
import random
import re
from collections import Counter, defaultdict
from statistics import mean
from typing import Dict, Iterable, List


TARGET_COUNTS = {
    "hallucination": 1750,
    "reasoning": 1250,
    "general": 1500,
    "ocr": 500,
}

OCR_PHRASES = (
    "read the text",
    "text in the image",
    "visible text",
    "written on",
    "written in",
    "license plate",
)
OCR_WORDS = (
    "sign",
    "label",
    "logo",
    "document",
    "receipt",
    "chart",
    "graph",
    "poster",
    "menu",
)
REASONING_PHRASES = (
    "how many",
    "cause-and-effect",
)
REASONING_WORDS = (
    "why",
    "count",
    "calculate",
    "sum",
    "total",
    "compare",
    "which",
    "more",
    "less",
    "left",
    "right",
    "before",
    "after",
    "reason",
    "infer",
    "deduce",
    "math",
    "difference",
)
HALLUCINATION_PHRASES = (
    "is there",
    "are there",
    "can you see",
    "does the image",
    "not in the image",
    "any object",
    "any person",
    "describe whether",
)
HALLUCINATION_WORDS = (
    "visible",
    "present",
    "exist",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build v2 balanced hard-negative reward training set.")
    parser.add_argument("--teacher-glob", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--filtered-output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--min-margin", type=float, default=0.5)
    parser.add_argument("--length-ratio-max", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                yield {"_parse_error": repr(exc), "_path": path, "_line_no": line_no}


def write_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def has_word(text: str, word: str) -> bool:
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text) is not None


def has_any_word(text: str, words) -> bool:
    return any(has_word(text, word) for word in words)


def classify(row: Dict) -> str:
    query = str(row.get("query", "")).lower()
    if row.get("source") == "rlaif-v":
        return "hallucination"
    if any(phrase in query for phrase in OCR_PHRASES) or has_any_word(query, OCR_WORDS):
        return "ocr"
    if any(phrase in query for phrase in REASONING_PHRASES) or has_any_word(query, REASONING_WORDS):
        return "reasoning"
    if any(phrase in query for phrase in HALLUCINATION_PHRASES) or has_any_word(query, HALLUCINATION_WORDS):
        return "hallucination"
    return "general"


def length_ratio(row: Dict) -> float:
    chosen_len = len(str(row.get("chosen", "")))
    rejected_len = len(str(row.get("rejected", "")))
    return max(chosen_len, rejected_len) / max(1, min(chosen_len, rejected_len))


def select_by_category(rows: List[Dict], seed: int) -> List[Dict]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["balance_category"]].append(row)
    for cat_rows in groups.values():
        rng.shuffle(cat_rows)

    selected = []
    for category, target in TARGET_COUNTS.items():
        take = min(target, len(groups.get(category, [])))
        selected.extend(groups.get(category, [])[:take])

    selected_ids = {row["_v2_unique_key"] for row in selected}
    total_target = sum(TARGET_COUNTS.values())
    if len(selected) < total_target:
        leftovers = [
            row
            for category in TARGET_COUNTS
            for row in groups.get(category, [])
            if row["_v2_unique_key"] not in selected_ids
        ]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: total_target - len(selected)])

    rng.shuffle(selected)
    return selected[:total_target]


def main() -> None:
    args = parse_args()
    paths = sorted(glob.glob(args.teacher_glob))
    if not paths:
        raise FileNotFoundError(f"no teacher files matched {args.teacher_glob}")

    seen = set()
    total_rows = 0
    parse_errors = 0
    teacher_errors = 0
    status_counts = Counter()
    source_before = Counter()
    source_after = Counter()
    category_before = Counter()
    category_after = Counter()
    margin_values = []
    filtered = []

    for path in paths:
        for row in read_jsonl(path):
            total_rows += 1
            if row.get("_parse_error"):
                parse_errors += 1
                continue
            sample_id = str(row.get("id", row.get("_sample_id", f"{path}:{total_rows}")))
            if sample_id in seen:
                continue
            seen.add(sample_id)
            source_before[str(row.get("source", "unknown"))] += 1
            category = classify(row)
            category_before[category] += 1

            if row.get("teacher_error") or row.get("teacher_margin") is None:
                teacher_errors += 1
                continue
            status = str(row.get("teacher_status", "unknown"))
            status_counts[status] += 1
            margin = float(row["teacher_margin"])
            margin_values.append(margin)
            ratio = length_ratio(row)
            if status != "agree" or margin < args.min_margin or ratio > args.length_ratio_max:
                continue

            row["balance_category"] = category
            row["length_ratio"] = ratio
            row["teacher_margin_abs"] = abs(margin)
            row["_v2_unique_key"] = sample_id
            filtered.append(row)
            source_after[str(row.get("source", "unknown"))] += 1
            category_after[category] += 1

    selected = select_by_category(filtered, seed=args.seed)
    selected_counts = Counter(row["balance_category"] for row in selected)
    selected_sources = Counter(str(row.get("source", "unknown")) for row in selected)
    for row in selected:
        row.pop("_v2_unique_key", None)
    for row in filtered:
        row.pop("_v2_unique_key", None)

    write_jsonl(args.filtered_output, filtered)
    write_jsonl(args.output, selected)

    report = {
        "teacher_files": paths,
        "target_counts": TARGET_COUNTS,
        "total_rows": total_rows,
        "unique_rows": len(seen),
        "parse_errors": parse_errors,
        "teacher_errors": teacher_errors,
        "teacher_status_counts": dict(status_counts),
        "source_before": dict(source_before),
        "source_after_filter": dict(source_after),
        "category_before": dict(category_before),
        "category_after_filter": dict(category_after),
        "selected_counts": dict(selected_counts),
        "selected_sources": dict(selected_sources),
        "filtered_count": len(filtered),
        "selected_count": len(selected),
        "min_margin": args.min_margin,
        "length_ratio_max": args.length_ratio_max,
        "mean_teacher_margin_seen": mean(margin_values) if margin_values else None,
        "output": args.output,
        "filtered_output": args.filtered_output,
    }
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write("# reward_train_v2 balanced hard-negative 5k report\n\n")
        f.write("v2 keeps IXC teacher-agreed high-confidence pairs, applies length filtering, ")
        f.write("then samples an availability-aware 5k mix across hallucination/reasoning/general/OCR.\n\n")
        f.write("```json\n")
        f.write(json.dumps(report, ensure_ascii=False, indent=2))
        f.write("\n```\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
