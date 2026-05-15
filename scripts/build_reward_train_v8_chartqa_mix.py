#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def category(row: dict) -> str:
    return str(row.get("balance_category") or row.get("category") or "general")


def pair_key(row: dict) -> tuple[str, str, str, str]:
    return (
        str(row.get("image", "")),
        norm_text(row.get("query")),
        norm_text(row.get("chosen"))[:500],
        norm_text(row.get("rejected"))[:500],
    )


def source_tag(row: dict) -> str:
    return str(row.get("source_v3") or row.get("source") or "unknown")


def text_len(value: Any) -> int:
    return len(str(value or "").strip())


def length_ratio(row: dict) -> float:
    a = text_len(row.get("chosen"))
    b = text_len(row.get("rejected"))
    return max(a, b) / max(1, min(a, b))


def select_base(rows: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[category(row)].append(row)
    for values in groups.values():
        rng.shuffle(values)
    total = len(rows)
    targets = {cat: int(round(len(values) * count / total)) for cat, values in groups.items()}
    while sum(targets.values()) > count:
        cat = max(targets, key=targets.get)
        targets[cat] -= 1
    while sum(targets.values()) < count:
        cat = max(groups, key=lambda c: len(groups[c]) - targets.get(c, 0))
        targets[cat] = targets.get(cat, 0) + 1
    selected = []
    for cat, target in targets.items():
        selected.extend(groups[cat][:target])
    rng.shuffle(selected)
    return selected[:count]


def select_hardneg(
    rows: list[dict],
    count: int,
    seed: int,
    negative_types: set[str] | None,
    blocked: set[tuple[str, str, str, str]],
) -> list[dict]:
    rng = random.Random(seed)
    candidates = []
    seen = set()
    for row in rows:
        if negative_types and str(row.get("negative_type")) not in negative_types:
            continue
        key = pair_key(row)
        if key in blocked or key in seen:
            continue
        seen.add(key)
        candidates.append(row)
    rng.shuffle(candidates)
    if len(candidates) < count:
        raise RuntimeError(f"Only {len(candidates)} hard negatives available; requested {count}")
    return candidates[:count]


def summarize(rows: list[dict]) -> dict:
    return {
        "count": len(rows),
        "category_counts": dict(Counter(category(row) for row in rows)),
        "source_counts": dict(Counter(source_tag(row) for row in rows)),
        "negative_type_counts": dict(Counter(str(row.get("negative_type", "")) for row in rows if row.get("source") == "chartqa")),
        "length_ratio": {
            "max": max([length_ratio(row) for row in rows], default=None),
            "mean": sum(length_ratio(row) for row in rows) / max(1, len(rows)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4", type=Path, default=Path("data/reward_train/processed/reward_train_v4_mix_7k.jsonl"))
    parser.add_argument("--hardneg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--base-count", type=int, required=True)
    parser.add_argument("--hardneg-count", type=int, required=True)
    parser.add_argument("--negative-types", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    v4 = read_jsonl(args.v4)
    hard = read_jsonl(args.hardneg)
    base = select_base(v4, args.base_count, args.seed)
    blocked = {pair_key(row) for row in v4}
    negative_types = set(args.negative_types) if args.negative_types else None
    extras = select_hardneg(hard, args.hardneg_count, args.seed + 17, negative_types, blocked)

    rows = []
    seen = set()
    for split, values in [("v4_base", base), ("chartqa_true_reasoning", extras)]:
        for row in values:
            key = pair_key(row)
            if key in seen:
                continue
            seen.add(key)
            out = dict(row)
            out["v8_split_source"] = split
            out["balance_category"] = category(out)
            out["length_ratio"] = length_ratio(out)
            rows.append(out)
    rng = random.Random(args.seed + 99)
    rng.shuffle(rows)
    write_jsonl(args.output, rows)

    summary = {
        "inputs": {"v4": str(args.v4), "hardneg": str(args.hardneg)},
        "output": str(args.output),
        "base_count_requested": args.base_count,
        "hardneg_count_requested": args.hardneg_count,
        "negative_types": sorted(negative_types) if negative_types else "all",
        "base_summary": summarize(base),
        "hardneg_summary": summarize(extras),
        "final_summary": summarize(rows),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        "# reward_train_v8_chartqa_mix report\n\n"
        "v8 mixes v4 preference data with true ChartQA hard negatives. It is intended to test whether "
        "chart/table numeric reasoning hard negatives move VLRewardBench Reasoning beyond the R802 result.\n\n"
        "```json\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
