import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception:
    LoraConfig = None
    TaskType = None
    get_peft_model = None


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int):
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@dataclass
class EncodedPair:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values: torch.Tensor
    image_flags: torch.Tensor
    response_mask: torch.Tensor


@dataclass
class TrainConfig:
    model_path: str
    data_path: str
    output_dir: str
    train_samples: int
    eval_samples: int
    batch_pairs: int
    grad_accum_steps: int
    max_steps: int
    max_epochs: int
    lr: float
    weight_decay: float
    warmup_ratio: float
    max_length: int
    input_size: int
    max_tiles: int
    seed: int
    train_mode: str
    pooling_strategy: str
    use_lora: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: str
    gradient_checkpointing: bool
    use_flash_attn: bool
    dtype: str
    teacher_margin_loss_weight: float
    teacher_margin_scale: float
    teacher_margin_clip: float


class RewardPairDataset(Dataset):
    def __init__(self, rows: List[Dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        return self.rows[idx]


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
                fallback = encoded.attention_mask.clone()
                encoded.response_mask = torch.where(
                    response_counts.view(-1, 1) > 0,
                    encoded.response_mask,
                    fallback,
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


def read_rows(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_rows(rows: List[Dict], train_samples: int, eval_samples: int, seed: int) -> tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    train_rows = shuffled[:train_samples]
    eval_rows = shuffled[train_samples: train_samples + eval_samples]
    return train_rows, eval_rows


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


def encode_pair_batch(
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
        for answer_key in ("chosen", "rejected"):
            prompts.append(build_prompt(model, row["query"], row[answer_key], num_patches))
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


def set_train_mode(model: ScalarRewardModel, mode: str) -> Dict[str, int]:
    for param in model.parameters():
        param.requires_grad_(False)

    lora_param_count = 0
    if mode == "head_only":
        modules = [model.reward_head]
    elif mode == "projector_head":
        modules = [model.base_model.mlp1, model.reward_head]
    elif mode == "llm_head":
        modules = [model.base_model.language_model, model.reward_head]
    elif mode == "llm_projector_head":
        modules = [model.base_model.language_model, model.base_model.mlp1, model.reward_head]
    elif mode == "lora_head":
        modules = [model.reward_head]
        for name, param in model.base_model.language_model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
                lora_param_count += param.numel()
        if lora_param_count == 0:
            raise ValueError("train_mode=lora_head requires --use-lora, but no LoRA parameters were found")
    else:
        raise ValueError(f"unknown train mode: {mode}")

    for module in modules:
        for param in module.parameters():
            param.requires_grad_(True)

    return {
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "lora_trainable_params": lora_param_count,
    }


def apply_lora_to_language_model(base_model, args) -> None:
    if not args.use_lora:
        return
    if LoraConfig is None or get_peft_model is None:
        raise ImportError("peft is required for --use-lora")
    target_modules = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
    if not target_modules:
        raise ValueError("--lora-target-modules must contain at least one module name")
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )
    base_model.language_model = get_peft_model(base_model.language_model, config)


def merge_lora_for_save(reward_model: ScalarRewardModel) -> None:
    language_model = getattr(reward_model.base_model, "language_model", None)
    if language_model is not None and hasattr(language_model, "merge_and_unload"):
        reward_model.base_model.language_model = language_model.merge_and_unload()


def bt_loss(chosen_scores: torch.Tensor, rejected_scores: torch.Tensor) -> torch.Tensor:
    return -F.logsigmoid(chosen_scores - rejected_scores).mean()


def get_teacher_margin_target(
    rows: List[Dict],
    device: torch.device,
    scale: float,
    clip: float,
) -> Optional[torch.Tensor]:
    values = []
    for row in rows:
        value = row.get("teacher_margin")
        if value is None:
            return None
        values.append(float(value))
    target = torch.tensor(values, dtype=torch.float32, device=device)
    if clip > 0:
        target = target.clamp(min=-clip, max=clip)
    return target * scale


def margin_distill_loss(
    student_margin: torch.Tensor,
    rows: List[Dict],
    device: torch.device,
    scale: float,
    clip: float,
) -> Optional[torch.Tensor]:
    target = get_teacher_margin_target(rows, device=device, scale=scale, clip=clip)
    if target is None:
        return None
    return F.smooth_l1_loss(student_margin.float(), target.float())


def pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


@torch.no_grad()
def evaluate(
    reward_model: ScalarRewardModel,
    tokenizer,
    rows: List[Dict],
    batch_pairs: int,
    input_size: int,
    max_tiles: int,
    max_length: int,
    device: torch.device,
    dtype: torch.dtype,
    teacher_margin_scale: float,
    teacher_margin_clip: float,
) -> Dict[str, float]:
    reward_model.eval()
    losses = []
    distill_losses = []
    correct = 0
    total = 0
    margins = []
    teacher_targets = []
    for start in range(0, len(rows), batch_pairs):
        batch = rows[start: start + batch_pairs]
        encoded = encode_pair_batch(
            reward_model.base_model,
            tokenizer,
            batch,
            input_size=input_size,
            max_tiles=max_tiles,
            max_length=max_length,
            device=device,
            dtype=dtype,
        )
        scores = reward_model(encoded)
        chosen_scores = scores[0::2]
        rejected_scores = scores[1::2]
        loss = bt_loss(chosen_scores, rejected_scores)
        margin = chosen_scores - rejected_scores
        distill = margin_distill_loss(
            margin,
            batch,
            device=device,
            scale=teacher_margin_scale,
            clip=teacher_margin_clip,
        )
        losses.append(float(loss.cpu()))
        if distill is not None:
            distill_losses.append(float(distill.cpu()))
            target = get_teacher_margin_target(
                batch,
                device=device,
                scale=teacher_margin_scale,
                clip=teacher_margin_clip,
            )
            teacher_targets.extend(float(x) for x in target.cpu())
        margins.extend(float(x) for x in margin.cpu())
        correct += int((margin > 0).sum().cpu())
        total += int(margin.numel())
    reward_model.train()
    return {
        "loss": sum(losses) / max(1, len(losses)),
        "accuracy": correct / max(1, total),
        "mean_margin": sum(margins) / max(1, len(margins)),
        "num_pairs": total,
        "teacher_margin_distill_loss": sum(distill_losses) / max(1, len(distill_losses)) if distill_losses else None,
        "student_teacher_margin_corr": pearson_corr(margins, teacher_targets) if teacher_targets else None,
    }


def save_checkpoint(
    reward_model: ScalarRewardModel,
    tokenizer,
    output_dir: Path,
    config: TrainConfig,
    metrics: Dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    merge_lora_for_save(reward_model)
    base_dir = output_dir / "base_model"
    reward_model.base_model.save_pretrained(str(base_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(base_dir))
    torch.save(
        {
            "reward_head": reward_model.reward_head.state_dict(),
            "reward_head_in_features": reward_model.reward_head.in_features,
            "reward_head_out_features": reward_model.reward_head.out_features,
            "config": asdict(config),
            "metrics": metrics,
        },
        output_dir / "reward_head.pt",
    )
    (output_dir / "train_config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_log(log_path: Path, item: Dict) -> None:
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(item, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("./models/InternVL2_5-2B"))
    parser.add_argument("--data", type=Path, default=Path("./data/reward_train/processed/reward_train_v0.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("./checkpoints/scalar_reward_small"))
    parser.add_argument("--train-samples", type=int, default=1024)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--batch-pairs", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--input-size", type=int, default=448)
    parser.add_argument("--max-tiles", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-mode", choices=["head_only", "projector_head", "llm_head", "llm_projector_head", "lora_head"], default="llm_projector_head")
    parser.add_argument("--pooling-strategy", choices=["last_token", "attention_mean", "response_mean"], default="last_token")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default="wqkv,wo,w1,w2,w3")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--use-flash-attn", action="store_true")
    parser.add_argument("--log-every", type=int, default=8)
    parser.add_argument("--eval-before", action="store_true")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--teacher-margin-loss-weight", type=float, default=0.0)
    parser.add_argument("--teacher-margin-scale", type=float, default=0.2)
    parser.add_argument("--teacher-margin-clip", type=float, default=10.0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    config = TrainConfig(
        model_path=str(args.model_path),
        data_path=str(args.data),
        output_dir=str(args.output_dir),
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        batch_pairs=args.batch_pairs,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        max_epochs=args.max_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_length=args.max_length,
        input_size=args.input_size,
        max_tiles=args.max_tiles,
        seed=args.seed,
        train_mode=args.train_mode,
        pooling_strategy=args.pooling_strategy,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        gradient_checkpointing=args.gradient_checkpointing,
        use_flash_attn=args.use_flash_attn,
        dtype=str(dtype),
        teacher_margin_loss_weight=args.teacher_margin_loss_weight,
        teacher_margin_scale=args.teacher_margin_scale,
        teacher_margin_clip=args.teacher_margin_clip,
    )

    started = time.time()
    all_rows = read_rows(args.data)
    train_rows, eval_rows = split_rows(all_rows, args.train_samples, args.eval_samples, args.seed)
    train_loader = DataLoader(
        RewardPairDataset(train_rows),
        batch_size=args.batch_pairs,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda batch: batch,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True, use_fast=False)
    base_model = AutoModel.from_pretrained(
        str(args.model_path),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_flash_attn=args.use_flash_attn,
        trust_remote_code=True,
    ).to(device)
    base_model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    base_model.language_model.config.use_cache = False
    apply_lora_to_language_model(base_model, args)
    if args.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()

    reward_model = ScalarRewardModel(base_model, dtype=dtype, pooling_strategy=args.pooling_strategy).to(device)
    param_stats = set_train_mode(reward_model, args.train_mode)
    reward_model.train()

    optimizer = torch.optim.AdamW(
        [p for p in reward_model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    num_update_steps = min(args.max_steps, math.ceil(len(train_loader) * args.max_epochs / args.grad_accum_steps))
    warmup_steps = max(1, int(num_update_steps * args.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, num_update_steps)

    metrics = {
        "config": asdict(config),
        "param_stats": param_stats,
        "num_total_rows": len(all_rows),
        "num_train_rows": len(train_rows),
        "num_eval_rows": len(eval_rows),
        "device": str(device),
    }
    write_log(log_path, {"event": "start", **metrics})

    if args.eval_before and eval_rows:
        metrics["eval_before"] = evaluate(
            reward_model,
            tokenizer,
            eval_rows,
            batch_pairs=args.batch_pairs,
            input_size=args.input_size,
            max_tiles=args.max_tiles,
            max_length=args.max_length,
            device=device,
            dtype=dtype,
            teacher_margin_scale=args.teacher_margin_scale,
            teacher_margin_clip=args.teacher_margin_clip,
        )
        write_log(log_path, {"event": "eval_before", **metrics["eval_before"]})

    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    running_bt_loss = 0.0
    running_distill_loss = 0.0
    running_margin = 0.0
    running_count = 0
    max_memory = 0

    for epoch in range(args.max_epochs):
        for batch in train_loader:
            encoded = encode_pair_batch(
                reward_model.base_model,
                tokenizer,
                batch,
                input_size=args.input_size,
                max_tiles=args.max_tiles,
                max_length=args.max_length,
                device=device,
                dtype=dtype,
            )
            scores = reward_model(encoded)
            chosen_scores = scores[0::2]
            rejected_scores = scores[1::2]
            margin_tensor = chosen_scores - rejected_scores
            bt = bt_loss(chosen_scores, rejected_scores)
            distill = margin_distill_loss(
                margin_tensor,
                batch,
                device=device,
                scale=args.teacher_margin_scale,
                clip=args.teacher_margin_clip,
            )
            if distill is not None and args.teacher_margin_loss_weight > 0:
                loss = bt + args.teacher_margin_loss_weight * distill
            else:
                distill = torch.zeros((), dtype=torch.float32, device=device)
                loss = bt
            (loss / args.grad_accum_steps).backward()

            margin = float(margin_tensor.detach().mean().cpu())
            running_loss += float(loss.detach().cpu())
            running_bt_loss += float(bt.detach().cpu())
            running_distill_loss += float(distill.detach().cpu())
            running_margin += margin
            running_count += 1
            micro_step += 1

            if micro_step % args.grad_accum_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in reward_model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if torch.cuda.is_available():
                    max_memory = max(max_memory, torch.cuda.max_memory_allocated(device))

                if global_step % args.log_every == 0 or global_step == 1:
                    denom = max(1, running_count)
                    write_log(
                        log_path,
                        {
                            "event": "train",
                            "epoch": epoch,
                            "global_step": global_step,
                            "micro_step": micro_step,
                            "loss": running_loss / denom,
                            "bt_loss": running_bt_loss / denom,
                            "teacher_margin_distill_loss": running_distill_loss / denom,
                            "mean_margin": running_margin / denom,
                            "lr": scheduler.get_last_lr()[0],
                            "grad_norm": float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm),
                            "max_memory_allocated_gb": max_memory / (1024 ** 3),
                            "elapsed_sec": time.time() - started,
                        },
                    )
                    running_loss = 0.0
                    running_bt_loss = 0.0
                    running_distill_loss = 0.0
                    running_margin = 0.0
                    running_count = 0

                if global_step >= args.max_steps:
                    break
        if global_step >= args.max_steps:
            break

    if eval_rows:
        metrics["eval_after"] = evaluate(
            reward_model,
            tokenizer,
            eval_rows,
            batch_pairs=args.batch_pairs,
            input_size=args.input_size,
            max_tiles=args.max_tiles,
            max_length=args.max_length,
            device=device,
            dtype=dtype,
            teacher_margin_scale=args.teacher_margin_scale,
            teacher_margin_clip=args.teacher_margin_clip,
        )
        write_log(log_path, {"event": "eval_after", **metrics["eval_after"]})

    metrics["train"] = {
        "global_step": global_step,
        "micro_step": micro_step,
        "max_memory_allocated_gb": max_memory / (1024 ** 3),
        "elapsed_sec": time.time() - started,
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_log(log_path, {"event": "finish", **metrics["train"], "metrics_path": str(metrics_path)})

    if args.save_checkpoint:
        save_checkpoint(reward_model, tokenizer, args.output_dir, config, metrics)
        write_log(log_path, {"event": "checkpoint_saved", "output_dir": str(args.output_dir)})


if __name__ == "__main__":
    main()
