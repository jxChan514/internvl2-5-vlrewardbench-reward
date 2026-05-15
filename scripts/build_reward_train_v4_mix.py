#!/usr/bin/env python3
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

DEFAULT_TARGET_COUNTS = {
    "hallucination": 2450,
    "reasoning": 1750,
    "general": 1750,
    "ocr": 1050,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Build v4 mixed reward training set: v2 balanced + v3 teacher-filtered hard negatives.")
    parser.add_argument("--v2", required=True)
    parser.add_argument("--v3", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--filtered-output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-total", type=int, default=7000)
    parser.add_argument("--length-ratio-max", type=float, default=2.5)
    parser.add_argument("--min-teacher-margin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def text_len(value) -> int:
    return len(str(value or "").strip())


def length_ratio(row: Dict) -> float:
    a = text_len(row.get("chosen"))
    b = text_len(row.get("rejected"))
    return max(a, b) / max(1, min(a, b))


def normalize_pair_key(row: Dict) -> Tuple[str, str, str]:
    return (
        str(row.get("image", "")),
        " ".join(str(row.get("query", "")).lower().split()),
        " ".join(str(row.get("rejected", "")).lower().split())[:500],
    )


def category(row: Dict) -> str:
    return str(row.get("balance_category") or row.get("category") or "general")


def teacher_margin(row: Dict):
    value = row.get("teacher_margin")
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def source_tag(row: Dict) -> str:
    return str(row.get("source_v3") or row.get("source") or "unknown")


def load_and_filter(v2_path: str, v3_path: str, args) -> Tuple[List[Dict], Dict]:
    filtered = []
    seen = set()
    reject = Counter()
    before = Counter()
    after = Counter()
    source_before = Counter()
    source_after = Counter()

    for split_name, path in [("v2_balanced", v2_path), ("v3_hard_negative", v3_path)]:
        for row in read_jsonl(path):
            before[category(row)] += 1
            source_before[source_tag(row)] += 1
            key = normalize_pair_key(row)
            if key in seen:
                reject["duplicate_pair"] += 1
                continue
            if not row.get("image") or not row.get("query") or not row.get("chosen") or not row.get("rejected"):
                reject["missing_field"] += 1
                continue
            ratio = length_ratio(row)
            if ratio > args.length_ratio_max:
                reject["length_ratio_high"] += 1
                continue
            margin = teacher_margin(row)
            if margin is not None and margin < args.min_teacher_margin:
                reject["teacher_margin_low"] += 1
                continue
            if row.get("teacher_status") not in (None, "agree"):
                reject["teacher_not_agree"] += 1
                continue
            seen.add(key)
            out = dict(row)
            out["mix_source"] = split_name
            out["balance_category"] = category(row)
            out["length_ratio"] = ratio
            if split_name == "v3_hard_negative":
                out["id"] = str(out.get("id", "row")) + ":v3-hardneg"
            filtered.append(out)
            after[category(out)] += 1
            source_after[source_tag(out)] += 1

    report = {
        "before_category_counts": dict(before),
        "after_filter_category_counts": dict(after),
        "before_source_counts": dict(source_before),
        "after_filter_source_counts": dict(source_after),
        "reject_reasons": dict(reject),
        "filtered_count": len(filtered),
    }
    return filtered, report


def scaled_targets(max_total: int) -> Dict[str, int]:
    base_total = sum(DEFAULT_TARGET_COUNTS.values())
    targets = {k: int(v * max_total / base_total) for k, v in DEFAULT_TARGET_COUNTS.items()}
    while sum(targets.values()) < max_total:
        for k in ["hallucination", "reasoning", "general", "ocr"]:
            targets[k] += 1
            if sum(targets.values()) >= max_total:
                break
    return targets


def select_balanced(rows: List[Dict], max_total: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[category(row)].append(row)
    for cat_rows in groups.values():
        cat_rows.sort(key=lambda r: (1 if r.get("mix_source") == "v3_hard_negative" else 0, teacher_margin(r) or 0.0), reverse=True)

    targets = scaled_targets(max_total)
    selected = []
    selected_keys = set()
    for cat, target in targets.items():
        take = groups.get(cat, [])[:target]
        selected.extend(take)
        selected_keys.update(id(r) for r in take)

    if len(selected) < max_total:
        leftovers = [r for values in groups.values() for r in values if id(r) not in selected_keys]
        leftovers.sort(key=lambda r: (1 if r.get("mix_source") == "v3_hard_negative" else 0, teacher_margin(r) or 0.0), reverse=True)
        selected.extend(leftovers[: max_total - len(selected)])

    rng.shuffle(selected)
    return selected[:max_total]


def main() -> None:
    args = parse_args()
    filtered, filter_report = load_and_filter(args.v2, args.v3, args)
    selected = select_balanced(filtered, args.max_total, args.seed)
    write_jsonl(args.filtered_output, filtered)
    write_jsonl(args.output, selected)

    summary = {
        "v2": args.v2,
        "v3": args.v3,
        "output": args.output,
        "filtered_output": args.filtered_output,
        "max_total": args.max_total,
        "length_ratio_max": args.length_ratio_max,
        "min_teacher_margin": args.min_teacher_margin,
        **filter_report,
        "selected_count": len(selected),
        "selected_category_counts": dict(Counter(category(r) for r in selected)),
        "selected_mix_source_counts": dict(Counter(str(r.get("mix_source")) for r in selected)),
        "selected_source_counts": dict(Counter(source_tag(r) for r in selected)),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(
        "# reward_train_v4_mix report\n\n"
        "v4 mixes teacher-filtered v2 preference pairs with v3 InternVL-generated hard negatives, "
        "then applies length filtering, deduplication, and availability-aware source/category balancing.\n\n"
        "```json\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
