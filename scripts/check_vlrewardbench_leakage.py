#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path


SPACE_RE = re.compile(r"\s+")


def norm_text(value):
    return SPACE_RE.sub(" ", str(value or "").strip().lower())


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_path(row):
    return Path(row.get("image", ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/reward_train/processed/reward_train_v1.jsonl")
    parser.add_argument("--vlrb", default="data/VL-RewardBench/test_reward_eval.jsonl")
    parser.add_argument("--output", default="data/reward_train/vlrewardbench_leakage_check_v1_0513.json")
    parser.add_argument("--report", default="data/reward_train/vlrewardbench_leakage_check_v1_0513.md")
    args = parser.parse_args()

    started = time.time()
    train_path = Path(args.train)
    vlrb_path = Path(args.vlrb)
    output_path = Path(args.output)
    report_path = Path(args.report)

    train_rows = list(read_jsonl(train_path))
    vlrb_rows = list(read_jsonl(vlrb_path))

    train_ids = {str(row.get("id")) for row in train_rows}
    vlrb_ids = {str(row.get("id")) for row in vlrb_rows}
    id_overlap = sorted(train_ids & vlrb_ids)

    train_queries = defaultdict(list)
    for row in train_rows:
        train_queries[norm_text(row.get("query"))].append(str(row.get("id")))
    vlrb_queries = defaultdict(list)
    for row in vlrb_rows:
        vlrb_queries[norm_text(row.get("query"))].append(str(row.get("id")))
    query_overlap_keys = sorted(set(train_queries) & set(vlrb_queries))
    query_overlap_examples = [
        {
            "query": query[:300],
            "train_ids": train_queries[query][:5],
            "vlrb_ids": vlrb_queries[query][:5],
        }
        for query in query_overlap_keys[:20]
    ]

    vlrb_hash_to_ids = defaultdict(list)
    vlrb_path_to_hash = {}
    vlrb_missing = []
    for row in vlrb_rows:
        path = image_path(row)
        if not path.exists():
            vlrb_missing.append({"id": row.get("id"), "image": str(path)})
            continue
        digest = sha256_file(path)
        vlrb_path_to_hash[str(path)] = digest
        vlrb_hash_to_ids[digest].append(str(row.get("id")))

    unique_train_images = sorted({str(image_path(row)) for row in train_rows})
    train_hash_to_images = defaultdict(list)
    train_path_to_hash = {}
    train_missing = []
    for path_string in unique_train_images:
        path = Path(path_string)
        if not path.exists():
            train_missing.append({"image": path_string})
            continue
        digest = sha256_file(path)
        train_path_to_hash[path_string] = digest
        train_hash_to_images[digest].append(path_string)

    image_hash_overlap = sorted(set(train_hash_to_images) & set(vlrb_hash_to_ids))
    train_rows_by_image = defaultdict(list)
    for row in train_rows:
        train_rows_by_image[str(image_path(row))].append(row)

    image_overlap_examples = []
    for digest in image_hash_overlap[:20]:
        train_images = train_hash_to_images[digest][:5]
        train_ids_for_hash = []
        train_queries_for_hash = []
        for train_image in train_images:
            for row in train_rows_by_image.get(train_image, []):
                train_ids_for_hash.append(str(row.get("id")))
                train_queries_for_hash.append(norm_text(row.get("query"))[:200])
                if len(train_ids_for_hash) >= 5:
                    break
            if len(train_ids_for_hash) >= 5:
                break
        image_overlap_examples.append(
            {
                "sha256": digest,
                "train_images": train_images,
                "train_ids": train_ids_for_hash,
                "train_queries": train_queries_for_hash,
                "vlrb_ids": vlrb_hash_to_ids[digest][:5],
            }
        )

    vlrb_case_keys = defaultdict(list)
    for row in vlrb_rows:
        path = str(image_path(row))
        digest = vlrb_path_to_hash.get(path)
        if digest:
            vlrb_case_keys[(digest, norm_text(row.get("query")))].append(str(row.get("id")))

    exact_case_overlaps = []
    for row in train_rows:
        path = str(image_path(row))
        digest = train_path_to_hash.get(path)
        if not digest:
            continue
        key = (digest, norm_text(row.get("query")))
        if key in vlrb_case_keys:
            exact_case_overlaps.append(
                {
                    "train_id": row.get("id"),
                    "train_image": path,
                    "query": row.get("query"),
                    "vlrb_ids": vlrb_case_keys[key],
                }
            )

    source_counts = Counter(str(row.get("source", "unknown")) for row in train_rows)
    elapsed = time.time() - started
    summary = {
        "train_path": str(train_path),
        "vlrb_path": str(vlrb_path),
        "train_rows": len(train_rows),
        "vlrb_rows": len(vlrb_rows),
        "train_source_counts": dict(source_counts),
        "id_overlap_count": len(id_overlap),
        "id_overlap_examples": id_overlap[:20],
        "exact_query_overlap_count": len(query_overlap_keys),
        "exact_query_overlap_examples": query_overlap_examples,
        "unique_train_images": len(unique_train_images),
        "vlrb_image_hashes": len(vlrb_hash_to_ids),
        "train_missing_images": len(train_missing),
        "vlrb_missing_images": len(vlrb_missing),
        "image_hash_overlap_count": len(image_hash_overlap),
        "image_hash_overlap_examples": image_overlap_examples,
        "exact_case_overlap_count_image_hash_plus_query": len(exact_case_overlaps),
        "exact_case_overlap_examples": exact_case_overlaps[:20],
        "elapsed_sec": elapsed,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# VLRewardBench Leakage Check for reward_train_v1\n",
        "\n## Summary\n",
        f"- Train file: `{train_path}`\n",
        f"- VLRewardBench eval file: `{vlrb_path}`\n",
        f"- Train rows: `{len(train_rows)}`\n",
        f"- VLRewardBench rows: `{len(vlrb_rows)}`\n",
        f"- Train sources: `{dict(source_counts)}`\n",
        f"- ID overlap: `{len(id_overlap)}`\n",
        f"- Exact query overlap: `{len(query_overlap_keys)}`\n",
        f"- Image SHA256 overlap: `{len(image_hash_overlap)}`\n",
        f"- Exact case overlap, image hash + normalized query: `{len(exact_case_overlaps)}`\n",
        f"- Missing train images: `{len(train_missing)}`\n",
        f"- Missing VLRewardBench images: `{len(vlrb_missing)}`\n",
        f"- Elapsed seconds: `{elapsed:.2f}`\n",
        "\n## Conclusion\n",
    ]
    if not id_overlap and not image_hash_overlap and not exact_case_overlaps:
        lines.append(
            "No exact VLRewardBench case was found in reward_train_v1 by ID, image hash, or image-hash plus query matching.\n"
        )
    else:
        lines.append(
            "Potential overlap exists. Inspect the JSON details before using this dataset for final training.\n"
        )
    lines.extend(
        [
            "\n## Notes\n",
            "- Exact query overlap alone is weak evidence because generic VQA prompts can repeat across datasets.\n",
            "- Image SHA256 and image-hash plus query are the stronger leakage checks here.\n",
            f"- Full machine-readable details: `{output_path}`\n",
        ]
    )
    report_path.write_text("".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("REPORT", report_path)


if __name__ == "__main__":
    main()
