#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def category(row: dict[str, Any]) -> str:
    return str(row.get("balance_category") or row.get("category") or "general")


def source(row: dict[str, Any]) -> str:
    return str(row.get("source") or row.get("source_v3") or "unknown")


def usable(row: dict[str, Any]) -> bool:
    image = Path(str(row.get("image") or ""))
    return bool(row.get("query")) and bool(row.get("chosen")) and image.exists()


def take(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    rows = [row for row in rows if usable(row)]
    rng.shuffle(rows)
    return rows[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v7", type=Path, default=Path("data/reward_train/processed/reward_train_v7b_reasoning_6000_2000_m1.jsonl"))
    parser.add_argument("--v4", type=Path, default=Path("data/reward_train/processed/reward_train_v4_mix_7k.jsonl"))
    parser.add_argument("--chartqa", type=Path, default=Path("data/reasoning_hardneg/chartqa_hardneg_4000.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total", type=int, default=200)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    v7 = read_jsonl(args.v7)
    v4 = read_jsonl(args.v4)
    chartqa = read_jsonl(args.chartqa)

    v7_reasoning = [
        row
        for row in v7
        if category(row) == "reasoning" and row.get("source") != "chartqa" and row.get("source_v3") != "internvl25_base_hard_negative"
    ]
    v4_hallu = [row for row in v4 if category(row) == "hallucination"]
    v4_ocr = [row for row in v4 if category(row) == "ocr"]
    v4_general = [row for row in v4 if category(row) == "general"]
    chartqa_reasoning = [row for row in chartqa if category(row) == "reasoning"]

    base_targets = [
        ("v7_reasoning", v7_reasoning, 100),
        ("chartqa_reasoning", chartqa_reasoning, 50),
        ("v4_hallucination", v4_hallu, 25),
        ("v4_ocr", v4_ocr, 15),
        ("v4_general", v4_general, 10),
    ]
    scale = args.total / 200.0
    targets = [(name, pool, int(round(count * scale))) for name, pool, count in base_targets]
    while sum(count for _, _, count in targets) > args.total:
        idx = max(range(len(targets)), key=lambda i: targets[i][2])
        name, pool, count = targets[idx]
        targets[idx] = (name, pool, count - 1)
    while sum(count for _, _, count in targets) < args.total:
        idx = max(range(len(targets)), key=lambda i: base_targets[i][2])
        name, pool, count = targets[idx]
        targets[idx] = (name, pool, count + 1)

    rows: list[dict[str, Any]] = []
    for split, pool, count in targets:
        for row in take(pool, count, rng):
            out = dict(row)
            out["id"] = f"d1000:{split}:{row.get('id')}"
            out["d1000_source_split"] = split
            out["original_source_id"] = row.get("id")
            out["balance_category"] = category(out)
            rows.append(out)

    if len(rows) < args.total:
        seen = {row["id"] for row in rows}
        fallback = [row for row in v7 + v4 + chartqa if usable(row)]
        rng.shuffle(fallback)
        for row in fallback:
            if len(rows) >= args.total:
                break
            candidate_id = f"d1000:fallback:{row.get('id')}"
            if candidate_id in seen:
                continue
            out = dict(row)
            out["id"] = candidate_id
            out["d1000_source_split"] = "fallback"
            out["original_source_id"] = row.get("id")
            out["balance_category"] = category(out)
            rows.append(out)
            seen.add(candidate_id)

    rows = rows[: args.total]
    rng.shuffle(rows)
    write_jsonl(args.output, rows)

    summary = {
        "output": str(args.output),
        "rows": len(rows),
        "category_counts": dict(Counter(category(row) for row in rows)),
        "source_counts": dict(Counter(source(row) for row in rows)),
        "split_counts": dict(Counter(str(row.get("d1000_source_split")) for row in rows)),
        "examples": [
            {
                "id": row.get("id"),
                "category": category(row),
                "source": source(row),
                "query": str(row.get("query", ""))[:300],
                "chosen": str(row.get("chosen", ""))[:300],
            }
            for row in rows[:10]
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        "# D1000 Source Smoke Report\n\n"
        "Builds a 200-row non-VLRewardBench source pool for process-level hard-negative generation.\n\n"
        "```json\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
