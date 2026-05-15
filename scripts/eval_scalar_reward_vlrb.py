import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


GROUPS = {
    "vlfeedback": "general",
    "povid": "hallucination",
    "reasoning_tasks": "reasoning",
    "rlhf-v": "hallucination",
    "rlaif-v": "hallucination",
    "wildvision-battle": "general",
}


@dataclass
class EncodedPair:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values: torch.Tensor
    image_flags: torch.Tensor
    response_mask: torch.Tensor


class ScalarRewardModel(torch.nn.Module):
    def __init__(self, base_model, dtype: torch.dtype, pooling_strategy: str = "last_token"):
        super().__init__()
        self.base_model = base_model
        self.pooling_strategy = pooling_strategy
        hidden_size = base_model.language_model.config.hidden_size
        self.reward_head = torch.nn.Linear(hidden_size, 1, bias=True).to(dtype=dtype)

    def _masked_mean(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(device=hidden.device, dtype=hidden.dtype)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom

    def pool_hidden(self, hidden: torch.Tensor, encoded: EncodedPair) -> torch.Tensor:
        if self.pooling_strategy == "last_token":
            last_idx = encoded.attention_mask.long().sum(dim=1).sub(1).clamp(min=0)
            return hidden[torch.arange(hidden.shape[0], device=hidden.device), last_idx]
        if self.pooling_strategy == "attention_mean":
            return self._masked_mean(hidden, encoded.attention_mask)
        if self.pooling_strategy == "response_mean":
            response_counts = encoded.response_mask.long().sum(dim=1)
            if int((response_counts == 0).sum().item()) > 0:
                encoded.response_mask = torch.where(
                    response_counts.view(-1, 1) > 0,
                    encoded.response_mask,
                    encoded.attention_mask,
                )
            return self._masked_mean(hidden, encoded.response_mask)
        raise ValueError(f"unknown pooling strategy: {self.pooling_strategy}")

    def forward(self, encoded: EncodedPair) -> torch.Tensor:
        outputs = self.base_model(
            pixel_values=encoded.pixel_values,
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            image_flags=encoded.image_flags,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        hidden = outputs.hidden_states[-1]
        pooled = self.pool_hidden(hidden, encoded)
        return self.reward_head(pooled).squeeze(-1).float()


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


def load_image(image_file: str, input_size: int, max_num: int) -> torch.Tensor:
    image = Image.open(image_file).convert("RGB")
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(img) for img in images])


def build_prompt(model, question: str, answer: str, num_patches: int) -> str:
    question = question.strip()
    if "<image>" not in question:
        question = "<image>\n" + question
    template = model.conv_template.copy()
    template.system_message = model.system_message
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], answer.strip())
    prompt = template.get_prompt()
    image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * model.num_image_token * num_patches + IMG_END_TOKEN
    return prompt.replace("<image>", image_tokens, 1)


def build_prompt_prefix(model, question: str, num_patches: int) -> str:
    return build_prompt(model, question, "", num_patches)


def encode_items(
    model,
    tokenizer,
    rows: List[Dict],
    input_size: int,
    max_tiles: int,
    max_length: int,
    device: torch.device,
    dtype: torch.dtype,
) -> EncodedPair:
    prompts = []
    response_start_lengths = []
    pixel_chunks = []
    image_flags = []
    for row in rows:
        pixel = load_image(row["image"], input_size=input_size, max_num=max_tiles).to(dtype=dtype)
        num_patches = pixel.shape[0]
        prefix = build_prompt_prefix(model, row["query"], num_patches)
        prefix_len = len(
            tokenizer(
                prefix,
                truncation=True,
                max_length=max_length,
            )["input_ids"]
        )
        for answer in row["response"]:
            prompts.append(build_prompt(model, row["query"], answer, num_patches))
            response_start_lengths.append(prefix_len)
            pixel_chunks.append(pixel)
            image_flags.extend([1] * num_patches)
    tokenizer.padding_side = "right"
    tokenized = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    response_mask = torch.zeros_like(tokenized["attention_mask"])
    for row_idx, start_idx in enumerate(response_start_lengths):
        seq_len = int(tokenized["attention_mask"][row_idx].sum().item())
        if seq_len <= 0:
            continue
        start_idx = max(0, min(int(start_idx), seq_len - 1))
        response_mask[row_idx, start_idx:seq_len] = 1
    return EncodedPair(
        input_ids=tokenized["input_ids"].to(device),
        attention_mask=tokenized["attention_mask"].to(device),
        pixel_values=torch.cat(pixel_chunks, dim=0).to(device=device, dtype=dtype),
        image_flags=torch.tensor(image_flags, dtype=torch.long, device=device).view(-1, 1),
        response_mask=response_mask.to(device),
    )


def read_jsonl(path: Path, limit: int = 0) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def load_reward_model(
    checkpoint: Path,
    device: torch.device,
    dtype: torch.dtype,
    use_flash_attn: bool,
    pooling_strategy: str = "auto",
):
    base_dir = checkpoint / "base_model"
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True, use_fast=False)
    base_model = AutoModel.from_pretrained(
        str(base_dir),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_flash_attn=use_flash_attn,
        trust_remote_code=True,
    ).to(device)
    base_model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    base_model.language_model.config.use_cache = False
    reward_state = torch.load(checkpoint / "reward_head.pt", map_location="cpu")
    checkpoint_config = reward_state.get("config", {})
    resolved_pooling = pooling_strategy
    if resolved_pooling == "auto":
        resolved_pooling = checkpoint_config.get("pooling_strategy", "last_token")
    reward_model = ScalarRewardModel(base_model, dtype=dtype, pooling_strategy=resolved_pooling).to(device)
    reward_model.reward_head.load_state_dict(reward_state["reward_head"])
    reward_model.eval()
    return tokenizer, reward_model


def summarize(rows: List[Dict]) -> Dict:
    counts = defaultdict(lambda: {"agree": 0, "reject": 0, "other": 0})
    group_correct = defaultdict(int)
    group_total = defaultdict(int)
    totals = {"agree": 0, "reject": 0, "other": 0}

    for row in rows:
        dataset = dataset_from_id(row["id"])
        flag = row["meta"]["flag_status"]
        counts[dataset][flag] += 1
        totals[flag] += 1
        if flag in {"agree", "reject"}:
            group = GROUPS[dataset]
            group_total[group] += 1
            if flag == "agree":
                group_correct[group] += 1

    group_scores = {}
    for group in ["general", "hallucination", "reasoning"]:
        group_scores[group] = None if group_total[group] == 0 else 100.0 * group_correct[group] / group_total[group]
    valid = [g for g in ["reasoning", "hallucination", "general"] if group_total[g] > 0]
    macro = None if not valid else sum(group_correct[g] / group_total[g] for g in valid) / len(valid) * 100.0
    overall_total = sum(group_total.values())
    overall = None if overall_total == 0 else sum(group_correct.values()) / overall_total * 100.0
    return {
        "unique_items": len(rows),
        "classify_counts": totals,
        "dataset_counts": {k: dict(v) for k, v in sorted(counts.items())},
        "group_scores": group_scores,
        "overall_accuracy": overall,
        "macro_average": macro,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("./checkpoints/scalar_reward_small_1k_0512"))
    parser.add_argument("--data", type=Path, default=Path("./data/VL-RewardBench/test_reward_eval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("./outputs/reward_eval/scalar_reward_small_1k_vlrb.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("./outputs/reward_eval/scalar_reward_small_1k_vlrb.summary.json"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=448)
    parser.add_argument("--max-tiles", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--pooling-strategy", choices=["auto", "last_token", "attention_mean", "response_mean"], default="auto")
    parser.add_argument("--use-flash-attn", action="store_true")
    args = parser.parse_args()

    started = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tokenizer, reward_model = load_reward_model(
        args.checkpoint,
        device,
        dtype,
        args.use_flash_attn,
        pooling_strategy=args.pooling_strategy,
    )
    rows = read_jsonl(args.data, args.limit)

    results = []
    max_memory = 0
    with args.output.open("w", encoding="utf-8") as f:
        for start in range(0, len(rows), args.batch_pairs):
            batch = rows[start: start + args.batch_pairs]
            encoded = encode_items(
                reward_model.base_model,
                tokenizer,
                batch,
                input_size=args.input_size,
                max_tiles=args.max_tiles,
                max_length=args.max_length,
                device=device,
                dtype=dtype,
            )
            scores = reward_model(encoded).detach().cpu().tolist()
            for offset, row in enumerate(batch):
                answer_scores = scores[2 * offset: 2 * offset + 2]
                if not all(math.isfinite(x) for x in answer_scores) or answer_scores[0] == answer_scores[1]:
                    selected = -1
                    flag = "other"
                else:
                    selected = 0 if answer_scores[0] > answer_scores[1] else 1
                    flag = "agree" if int(row["human_ranking"][selected]) == 0 else "reject"
                out = {
                    "id": row["id"],
                    "query": row["query"],
                    "response": row["response"],
                    "ranking": row["human_ranking"],
                    "models": row.get("models"),
                    "judge": row.get("judge"),
                    "rationale": row.get("rationale"),
                    "query_source": row.get("query_source"),
                    "meta": {
                        "flag_status": flag,
                        "selected_index": selected,
                        "selected_answer": None if selected < 0 else selected + 1,
                        "scores": answer_scores,
                        "score_margin_answer0_minus_answer1": answer_scores[0] - answer_scores[1],
                        "dataset": dataset_from_id(row["id"]),
                    },
                }
                results.append(out)
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if torch.cuda.is_available():
                max_memory = max(max_memory, torch.cuda.max_memory_allocated(device))
            if (start // args.batch_pairs + 1) % 20 == 0:
                print(json.dumps({"processed": min(start + args.batch_pairs, len(rows)), "elapsed_sec": time.time() - started}, ensure_ascii=False), flush=True)

    summary = summarize(results)
    summary.update(
        {
            "checkpoint": str(args.checkpoint),
            "data": str(args.data),
            "output": str(args.output),
            "elapsed_sec": time.time() - started,
            "max_memory_allocated_gb": max_memory / (1024 ** 3),
            "input_size": args.input_size,
            "max_tiles": args.max_tiles,
            "max_length": args.max_length,
            "batch_pairs": args.batch_pairs,
            "pooling_strategy": reward_model.pooling_strategy,
        }
    )
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
