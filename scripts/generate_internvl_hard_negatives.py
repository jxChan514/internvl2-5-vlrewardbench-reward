#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate InternVL2.5 base-model hard negatives.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--model-path", default="./models/InternVL2_5-2B")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=448)
    parser.add_argument("--max-tiles", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--prompt-style",
        choices=["original", "rationale"],
        default="original",
        help="Generation prompt style. `rationale` asks the model for a concise visual reasoning chain.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-every", type=int, default=50)
    return parser.parse_args()


def build_transform(input_size: int):
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=1, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def load_image(path: str, input_size: int, max_tiles: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    transform = build_transform(input_size)
    images = dynamic_preprocess(image, image_size=input_size, max_num=max_tiles, use_thumbnail=True)
    return torch.stack([transform(img) for img in images])


def load_done_ids(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("id") is not None:
                done.add(str(row["id"]))
    return done


def iter_rows(path: str, shard_index: int, num_shards: int, done_ids: set, limit: int) -> Iterable[Dict]:
    yielded = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_index, line in enumerate(f):
            if line_index % num_shards != shard_index:
                continue
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("id", f"line_{line_index}"))
            if sample_id in done_ids:
                continue
            row["_line_index"] = line_index
            row["id"] = sample_id
            yield row
            yielded += 1
            if limit and yielded >= limit:
                return


def normalize_query(query: str) -> str:
    query = str(query).strip()
    return query if "<image>" in query else "<image>\n" + query


def build_generation_query(query: str, prompt_style: str) -> str:
    query = normalize_query(query)
    if prompt_style == "rationale":
        return (
            query
            + "\n\nPlease answer with a concise explanation based only on the image. "
            + "State the visual evidence you used, then provide the final answer."
        )
    return query


def make_generation_config(args: argparse.Namespace) -> Dict:
    return {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_beams": 1,
    }


def write_rows(handle, rows: List[Dict]) -> None:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def main() -> None:
    args = parse_args()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, num_shards)")

    random.seed(args.seed + args.shard_index)
    torch.manual_seed(args.seed + args.shard_index)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs(os.path.dirname(args.summary), exist_ok=True)
    done_ids = load_done_ids(args.output)

    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True,
    ).eval().cuda()

    processed = 0
    errors = 0
    category_counts = Counter()
    pending = []
    generation_config = make_generation_config(args)

    def handle_batch(batch: List[Dict], out_handle) -> None:
        nonlocal processed, errors
        pixel_chunks = []
        num_patches_list = []
        questions = []
        valid_rows = []
        for row in batch:
            try:
                pixel = load_image(row["image"], args.input_size, args.max_tiles).to(torch.bfloat16)
            except Exception as exc:
                err = dict(row)
                err["generation_error"] = repr(exc)
                err["rejected"] = ""
                write_rows(out_handle, [err])
                processed += 1
                errors += 1
                continue
            pixel_chunks.append(pixel)
            num_patches_list.append(pixel.shape[0])
            questions.append(build_generation_query(row["query"], args.prompt_style))
            valid_rows.append(row)

        if not valid_rows:
            return

        pixel_values = torch.cat(pixel_chunks, dim=0).cuda()
        try:
            with torch.inference_mode():
                responses = model.batch_chat(
                    tokenizer,
                    pixel_values,
                    questions,
                    dict(generation_config),
                    num_patches_list=num_patches_list,
                )
        except Exception:
            torch.cuda.empty_cache()
            for row in valid_rows:
                handle_batch([row], out_handle)
            return

        out_rows = []
        for row, response in zip(valid_rows, responses):
            out = dict(row)
            out["original_rejected"] = row.get("rejected", "")
            out["rejected"] = response.strip()
            out["hard_negative_type"] = "internvl25_base_generated"
            out["generator_model"] = Path(args.model_path).name
            out["generation_max_new_tokens"] = args.max_new_tokens
            out["generation_temperature"] = args.temperature
            out["generation_top_p"] = args.top_p
            out["generation_prompt_style"] = args.prompt_style
            out["generated_len_chars"] = len(out["rejected"])
            out["chosen_len_chars"] = len(str(out.get("chosen", "")))
            out_rows.append(out)
            category_counts[str(row.get("balance_category", "unknown"))] += 1
        write_rows(out_handle, out_rows)
        processed += len(out_rows)

    with open(args.output, "a", encoding="utf-8") as out_handle:
        for row in iter_rows(args.input, args.shard_index, args.num_shards, done_ids, args.limit):
            pending.append(row)
            if len(pending) < args.batch_size:
                continue
            handle_batch(pending, out_handle)
            pending = []
            if processed and processed % args.report_every < args.batch_size:
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "shard": args.shard_index,
                            "processed": processed,
                            "errors": errors,
                            "elapsed_sec": time.time() - started,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        if pending:
            handle_batch(pending, out_handle)

    summary = {
        "input": args.input,
        "output": args.output,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "processed": processed,
        "errors": errors,
        "category_counts": dict(category_counts),
        "elapsed_sec": time.time() - started,
        "model_path": args.model_path,
        "max_tiles": args.max_tiles,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "prompt_style": args.prompt_style,
    }
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
