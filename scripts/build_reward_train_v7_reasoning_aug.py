#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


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


def norm_text(value: object) -> str:
    return " ".join(str(value or "").strip().lower().split())


def category(row: dict) -> str:
    return str(row.get("balance_category") or row.get("category") or "general")


def source_tag(row: dict) -> str:
    return str(row.get("source_v3") or row.get("source") or "unknown")


def text_len(value: object) -> int:
    return len(str(value or "").strip())


def length_ratio(row: dict) -> float:
    a = text_len(row.get("chosen"))
    b = text_len(row.get("rejected"))
    return max(a, b) / max(1, min(a, b))


def margin(row: dict) -> float:
    try:
        return float(row.get("teacher_margin") or row.get("teacher_margin_abs") or 0.0)
    except Exception:
        return 0.0


def pair_key(row: dict) -> Tuple[str, str, str, str]:
    return (
        str(row.get("image", "")),
        norm_text(row.get("query")),
        norm_text(row.get("chosen"))[:500],
        norm_text(row.get("rejected"))[:500],
    )


def overlap_key(row: dict) -> Tuple[str, str, str]:
    return (
        str(row.get("image", "")),
        norm_text(row.get("query")),
        norm_text(row.get("rejected"))[:500],
    )


def select_base(v4_rows: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in v4_rows:
        groups[category(row)].append(row)
    for rows in groups.values():
        rng.shuffle(rows)

    total = len(v4_rows)
    targets = {cat: int(round(len(rows) * count / total)) for cat, rows in groups.items()}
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


def select_reasoning_extra(
    v6_rows: list[dict],
    count: int,
    min_margin: float,
    seed: int,
    blocked_pair_keys: set[Tuple[str, str, str, str]],
    blocked_overlap_keys: set[Tuple[str, str, str]],
    max_length_ratio: float,
) -> list[dict]:
    candidates = []
    seen = set()
    for row in v6_rows:
        if category(row) != "reasoning":
            continue
        if row.get("teacher_status") not in (None, "agree"):
            continue
        if margin(row) < min_margin:
            continue
        if length_ratio(row) > max_length_ratio:
            continue
        pkey = pair_key(row)
        okey = overlap_key(row)
        if pkey in seen or pkey in blocked_pair_keys or okey in blocked_overlap_keys:
            continue
        seen.add(pkey)
        out = dict(row)
        out["v7_extra_reasoning"] = True
        out["v7_reasoning_margin"] = margin(row)
        candidates.append(out)

    rng = random.Random(seed)
    candidates.sort(key=lambda r: (margin(r), -length_ratio(r)), reverse=True)
    top = candidates[: max(count * 3, count)]
    rng.shuffle(top)
    selected = top[:count]
    if len(selected) < count:
        raise RuntimeError(f"Only {len(selected)} reasoning extras available; requested {count}")
    return selected


def summarize(rows: list[dict]) -> dict:
    return {
        "count": len(rows),
        "category_counts": dict(Counter(category(row) for row in rows)),
        "source_counts": dict(Counter(source_tag(row) for row in rows)),
        "mix_counts": dict(Counter(str(row.get("v7_split_source", row.get("mix_source", "base"))) for row in rows)),
        "reasoning_margin": {
            "min": min([margin(r) for r in rows if category(r) == "reasoning"], default=None),
            "max": max([margin(r) for r in rows if category(r) == "reasoning"], default=None),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4", type=Path, default=Path("data/reward_train/processed/reward_train_v4_mix_7k.jsonl"))
    parser.add_argument("--v6", type=Path, default=Path("data/reward_train/processed/reward_train_v6_lm_visual_hard.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--base-count", type=int, required=True)
    parser.add_argument("--reasoning-extra-count", type=int, required=True)
    parser.add_argument("--min-reasoning-margin", type=float, default=1.0)
    parser.add_argument("--max-length-ratio", type=float, default=1.33)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    v4 = read_jsonl(args.v4)
    v6 = read_jsonl(args.v6)
    base = select_base(v4, args.base_count, args.seed)
    blocked_pair_keys = {pair_key(row) for row in v4}
    blocked_overlap_keys = {overlap_key(row) for row in v4}
    extras = select_reasoning_extra(
        v6,
        count=args.reasoning_extra_count,
        min_margin=args.min_reasoning_margin,
        seed=args.seed + 17,
        blocked_pair_keys=blocked_pair_keys,
        blocked_overlap_keys=blocked_overlap_keys,
        max_length_ratio=args.max_length_ratio,
    )

    rows = []
    seen = set()
    for split, values in [("v4_base", base), ("v6_reasoning_extra", extras)]:
        for row in values:
            key = pair_key(row)
            if key in seen:
                continue
            seen.add(key)
            out = dict(row)
            out["v7_split_source"] = split
            out["balance_category"] = category(out)
            out["length_ratio"] = length_ratio(out)
            rows.append(out)

    rng = random.Random(args.seed + 99)
    rng.shuffle(rows)
    write_jsonl(args.output, rows)

    summary = {
        "inputs": {"v4": str(args.v4), "v6": str(args.v6)},
        "output": str(args.output),
        "base_count_requested": args.base_count,
        "reasoning_extra_requested": args.reasoning_extra_count,
        "min_reasoning_margin": args.min_reasoning_margin,
        "max_length_ratio": args.max_length_ratio,
        "seed": args.seed,
        "base_summary": summarize(base),
        "extra_summary": summarize(extras),
        "final_summary": summarize(rows),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        "# reward_train_v7_reasoning_aug report\n\n"
        "v7 mixes the original v4 training set with non-overlapping high-confidence reasoning pairs "
        "from v6_lm_visual_hard. It is a practical Reasoning Stage2-style re-training dataset: "
        "no Stage2 resume is used; models are retrained from the InternVL2.5-2B base using the R602 recipe.\n\n"
        "```json\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
