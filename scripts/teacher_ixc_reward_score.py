#!/usr/bin/env python3
import argparse
import json
import os
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Score reward_train jsonl with IXC2.5-Reward teacher.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--model-path", default="./models/IXC2_5_Reward")
    parser.add_argument("--image-root", default="/")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Limit rows after sharding; 0 means all.")
    parser.add_argument("--batch-chats", type=int, default=2, help="Number of chats per teacher forward.")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--hd-num", type=int, default=6)
    parser.add_argument("--tie-eps", type=float, default=1e-6)
    parser.add_argument("--report-every", type=int, default=100)
    return parser.parse_args()


def load_done_ids(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            sample_id = row.get("id", row.get("_sample_id"))
            if sample_id is not None:
                done.add(str(sample_id))
    return done


def iter_rows(path, shard_index, num_shards, done_ids, limit):
    yielded = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx % num_shards != shard_index:
                continue
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(row.get("id", f"line_{line_idx}"))
            if sample_id in done_ids:
                continue
            row["_sample_id"] = sample_id
            row["_line_index"] = line_idx
            yield row
            yielded += 1
            if limit and yielded >= limit:
                return


def normalize_image_path(image_path, image_root):
    if not image_path:
        return image_path
    if os.path.isabs(image_path):
        return image_path
    return os.path.abspath(os.path.join(image_root, image_path))


def get_query(row):
    for key in ("query", "question", "prompt", "instruction"):
        value = row.get(key)
        if value:
            return value
    raise KeyError("missing query/question/prompt/instruction")


def get_answer(row, key):
    value = row.get(key)
    if value is None:
        raise KeyError(f"missing {key}")
    return value


def build_chat(query, answer):
    return [
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer},
    ]


def to_float_list(scores):
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().float().cpu().view(-1).tolist()
    elif not isinstance(scores, (list, tuple)):
        scores = [scores]
    out = []
    for item in scores:
        if isinstance(item, (list, tuple)):
            if len(item) != 1:
                raise ValueError(f"unexpected nested score shape: {item}")
            item = item[0]
        out.append(float(item))
    return out


def score_rows(model, rows, args):
    chats = []
    images = []
    for row in rows:
        query = get_query(row)
        image_path = normalize_image_path(row.get("image"), args.image_root)
        for answer_key in ("chosen", "rejected"):
            chats.append(build_chat(query, get_answer(row, answer_key)))
            images.append([image_path] if image_path else [])
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            scores = to_float_list(
                model.get_scores(chats, images, max_length=args.max_length, hd_num=args.hd_num)
            )
    if len(scores) != len(rows) * 2:
        raise ValueError(f"expected {len(rows) * 2} scores, got {len(scores)}")

    outputs = []
    for i, row in enumerate(rows):
        chosen_score = scores[2 * i]
        rejected_score = scores[2 * i + 1]
        margin = chosen_score - rejected_score
        if margin > args.tie_eps:
            status = "agree"
        elif margin < -args.tie_eps:
            status = "reject"
        else:
            status = "tie"
        out = dict(row)
        out["id"] = row.get("id", row.get("_sample_id"))
        out["teacher_score_chosen"] = chosen_score
        out["teacher_score_rejected"] = rejected_score
        out["teacher_margin"] = margin
        out["teacher_status"] = status
        out["chosen_len_chars"] = len(str(row.get("chosen", "")))
        out["rejected_len_chars"] = len(str(row.get("rejected", "")))
        out["teacher_model"] = Path(args.model_path).name
        outputs.append(out)
    return outputs


def write_jsonl(handle, rows):
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def main():
    args = parse_args()
    start = time.time()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, num_shards)")
    if args.batch_chats < 2:
        raise ValueError("--batch-chats must be at least 2")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs(os.path.dirname(args.summary), exist_ok=True)
    done_ids = load_done_ids(args.output)

    print(
        json.dumps(
            {
                "event": "load_start",
                "model_path": args.model_path,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "already_done": len(done_ids),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, use_fast=False
    )
    model = (
        AutoModel.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        .eval()
        .cuda()
    )
    model.tokenizer = tokenizer
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    batch_rows = max(1, args.batch_chats // 2)
    processed = 0
    errors = 0
    agree = 0
    reject = 0
    tie = 0
    margins = []
    pending = []

    def handle_outputs(outputs, out_handle):
        nonlocal processed, agree, reject, tie
        write_jsonl(out_handle, outputs)
        processed += len(outputs)
        for item in outputs:
            status = item.get("teacher_status")
            if status == "agree":
                agree += 1
            elif status == "reject":
                reject += 1
            else:
                tie += 1
            if "teacher_margin" in item:
                margins.append(float(item["teacher_margin"]))

    with open(args.output, "a", encoding="utf-8") as out_handle:
        for row in iter_rows(args.data, args.shard_index, args.num_shards, done_ids, args.limit):
            pending.append(row)
            if len(pending) < batch_rows:
                continue
            try:
                handle_outputs(score_rows(model, pending, args), out_handle)
            except Exception:
                traceback.print_exc()
                for single in pending:
                    try:
                        handle_outputs(score_rows(model, [single], args), out_handle)
                    except Exception as exc:
                        errors += 1
                        err_row = dict(single)
                        err_row["id"] = single.get("id", single.get("_sample_id"))
                        err_row["teacher_error"] = repr(exc)
                        err_row["teacher_traceback"] = traceback.format_exc(limit=5)
                        write_jsonl(out_handle, [err_row])
                        processed += 1
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
            pending = []
            if processed and processed % args.report_every < batch_rows:
                elapsed = time.time() - start
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "processed": processed,
                            "errors": errors,
                            "agree": agree,
                            "reject": reject,
                            "tie": tie,
                            "elapsed_sec": elapsed,
                            "rows_per_sec": processed / max(elapsed, 1e-6),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

        if pending:
            try:
                handle_outputs(score_rows(model, pending, args), out_handle)
            except Exception:
                traceback.print_exc()
                for single in pending:
                    try:
                        handle_outputs(score_rows(model, [single], args), out_handle)
                    except Exception as exc:
                        errors += 1
                        err_row = dict(single)
                        err_row["id"] = single.get("id", single.get("_sample_id"))
                        err_row["teacher_error"] = repr(exc)
                        err_row["teacher_traceback"] = traceback.format_exc(limit=5)
                        write_jsonl(out_handle, [err_row])
                        processed += 1
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

    elapsed = time.time() - start
    summary = {
        "data": args.data,
        "output": args.output,
        "model_path": args.model_path,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "processed_this_run": processed,
        "skipped_existing": len(done_ids),
        "errors_this_run": errors,
        "agree_this_run": agree,
        "reject_this_run": reject,
        "tie_this_run": tie,
        "mean_margin_this_run": sum(margins) / len(margins) if margins else None,
        "min_margin_this_run": min(margins) if margins else None,
        "max_margin_this_run": max(margins) if margins else None,
        "elapsed_sec": elapsed,
        "rows_per_sec": processed / max(elapsed, 1e-6),
        "max_memory_allocated_gb": (
            torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
        ),
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({"event": "done", **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
