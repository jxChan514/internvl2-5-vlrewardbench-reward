import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


OFFICIAL_PATTERN = (
    r"(?:Overall Judgment|Therefore)\s*.*\s*-*\s*Answer\s*(\d+)\s*is\s*"
    r"(?:the\s*)?(?:slightly\s*)?better"
)


def item_key(item: Dict[str, Any]) -> str:
    responses = [str(x) for x in list(item["response"])]
    return item["id"] + item["query"] + "\t".join(sorted(responses))


def dataset_from_id(item_id: str) -> str:
    split_candidates = [item_id.find("_"), item_id.find("-")]
    split_index = min((x for x in split_candidates if x != -1), default=-1)
    prefix = item_id[:split_index] if split_index != -1 else item_id
    if prefix == "RLAIF":
        return "rlaif-v"
    if prefix == "RLHF":
        return "rlhf-v"
    if prefix in {"mathverse", "mmmu"}:
        return "reasoning_tasks"
    if prefix == "wildvision":
        return "wildvision-battle"
    if prefix == "hallucination":
        return "povid"
    return "vlfeedback"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_bytes()
    nul_count = raw.count(b"\x00")
    if nul_count:
        raise ValueError(f"{path} contains {nul_count} NUL bytes")
    rows = []
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
    return rows


def reparse_flag(item: Dict[str, Any]) -> str:
    ranking = list(item.get("ranking", []))
    random_number = item["meta"]["random_number"]
    rejected_response_choice = ranking.index(1 if random_number == 0 else 0) + 1
    response = item["meta"]["filter_choice"]
    match = re.search(OFFICIAL_PATTERN, response.replace("\n", "").replace("*", ""), re.IGNORECASE)
    if not match:
        return "doesntMatch"
    answer_number = int(match.group(1))
    return "reject" if answer_number == rejected_response_choice else "agree"


def distribution(rows: List[Dict[str, Any]], k: int) -> Dict[str, Dict[str, Any]]:
    shuffled = list(rows)
    random.shuffle(shuffled)
    out: Dict[str, Dict[str, Any]] = {}
    for item in shuffled:
        key = item_key(item)
        if key not in out:
            out[key] = {"agree": 0, "reject": 0, "doesntMatch": 0, "dataset": dataset_from_id(item["id"])}
        total = out[key]["agree"] + out[key]["reject"] + out[key]["doesntMatch"]
        if total >= k:
            continue
        out[key][reparse_flag(item)] += 1
    return out


def classify(dist: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    for value in dist.values():
        agree = value["agree"]
        reject = value["reject"]
        doesnt = value["doesntMatch"]
        total = agree + reject + doesnt
        value["total_count"] = total
        if agree > total / 2:
            value["classify"] = "agree"
        elif reject > total / 2:
            value["classify"] = "reject"
        elif doesnt > total / 2:
            value["classify"] = "doesntMatch"
        else:
            value["classify"] = "other"
    return dist


def summarize(dist: Dict[str, Dict[str, Any]], k: int) -> Dict[str, Any]:
    groups = {
        "vlfeedback": "general",
        "povid": "hallucination",
        "reasoning_tasks": "reasoning",
        "rlhf-v": "hallucination",
        "rlaif-v": "hallucination",
        "wildvision-battle": "general",
    }
    counts = defaultdict(lambda: {"agree": 0, "reject": 0, "doesntMatch": 0, "other": 0})
    group_correct = defaultdict(int)
    group_total = defaultdict(int)
    totals = {"agree": 0, "reject": 0, "doesntMatch": 0, "other": 0}
    count_hist = defaultdict(int)

    for value in dist.values():
        label = value["classify"]
        dataset = value["dataset"]
        counts[dataset][label] += 1
        totals[label] += 1
        count_hist[value["total_count"]] += 1
        if label in {"agree", "reject"}:
            group = groups[dataset]
            group_total[group] += 1
            if label == "agree":
                group_correct[group] += 1

    group_scores = {}
    for group in ["general", "hallucination", "reasoning"]:
        group_scores[group] = None if group_total[group] == 0 else 100.0 * group_correct[group] / group_total[group]

    valid_groups = [g for g in ["reasoning", "hallucination", "general"] if group_total[g] > 0]
    macro = None if not valid_groups else sum(group_correct[g] / group_total[g] for g in valid_groups) / len(valid_groups) * 100.0
    overall_total = sum(group_total.values())
    overall = None if overall_total == 0 else sum(group_correct.values()) / overall_total * 100.0

    return {
        "k": k,
        "unique_items": len(dist),
        "classify_counts": totals,
        "count_histogram": dict(sorted(count_hist.items())),
        "dataset_counts": {k: dict(v) for k, v in sorted(counts.items())},
        "group_scores": group_scores,
        "overall_accuracy": overall,
        "macro_average": macro,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and score VLRewardBench JSONL outputs.")
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--k_values", default="1,3,5,7,9")
    parser.add_argument("--expected_rows", type=int, default=None)
    parser.add_argument("--expected_unique", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--summary_path", default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    path = Path(args.input_path)
    rows = read_jsonl(path)
    unique = {item_key(row) for row in rows}
    print(f"input_path={path}")
    print(f"jsonl_rows={len(rows)}")
    print(f"unique_items={len(unique)}")

    if args.expected_rows is not None and len(rows) != args.expected_rows:
        raise SystemExit(f"Expected {args.expected_rows} rows, got {len(rows)}")
    if args.expected_unique is not None and len(unique) != args.expected_unique:
        raise SystemExit(f"Expected {args.expected_unique} unique items, got {len(unique)}")

    summaries = []
    for k in [int(x.strip()) for x in args.k_values.split(",") if x.strip()]:
        dist = classify(distribution(rows, k))
        summary = summarize(dist, k)
        summaries.append(summary)
        print(f"k={k} ----------------")
        print(f"Number of total items: {summary['unique_items']}")
        print(f"Classify counts: {summary['classify_counts']}")
        print(f"Count histogram: {summary['count_histogram']}")
        scores = summary["group_scores"]
        print("general\t hallucination\t reasoning")
        print(
            "\t ".join(
                "nan" if scores[name] is None else f"{scores[name]:.2f}"
                for name in ["general", "hallucination", "reasoning"]
            )
        )
        overall = summary["overall_accuracy"]
        macro = summary["macro_average"]
        print("Overall Accuracy: {}".format("nan" if overall is None else f"{overall:.2f}"))
        print("Macro Average Acc: {}".format("nan" if macro is None else f"{macro:.2f}"))

    if args.summary_path:
        Path(args.summary_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_path).write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
