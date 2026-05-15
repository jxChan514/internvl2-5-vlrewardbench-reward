# InternVL2.5-2B VLRewardBench Reward Model

This repository contains the training and evaluation code for a small multimodal reward model based on InternVL2.5-2B.

The model is trained as a discriminative scalar reward model:

```text
image + question + candidate response
        -> InternVL2.5-2B backbone
        -> last-token / mean pooling
        -> scalar reward head r(x, y)
```

The main training objective is Bradley-Terry pairwise ranking loss:

```text
L = -log sigmoid(r(x, chosen) - r(x, rejected))
```

## Contents

```text
scripts/        Training, data construction, leakage check, and evaluation scripts
configs/        Sanitized training configuration for the released checkpoint
results/        VLRewardBench result summaries
docs/           Experiment report PDF
VL_RewardBench/ Light wrappers used with the official benchmark workflow
```

Large model files and datasets are not stored in this GitHub repository. The released checkpoint should be hosted on Hugging Face.

## Main Result

All results below use the same official VLRewardBench evaluation protocol.

| Run | Overall | Macro | General | Hallucination | Reasoning |
|---|---:|---:|---:|---:|---:|
| Base prompt judge | 51.43 | 49.25 | 38.20 | 52.68 | 56.87 |
| R602, tiles=6, len=3072 | 58.09 | 56.53 | 59.44 | 61.90 | 48.25 |
| R202-t6 re-eval | 58.26 | 56.65 | 59.67 | 62.20 | 48.09 |
| R1002 diagnostic | 58.39 | 56.91 | 60.00 | 62.15 | 48.57 |

R602 is the recommended main checkpoint for reporting because it is the main stable configuration. R1002 is kept as a diagnostic result: it has the highest single Overall score, but the gain is very small and does not show a reliable reasoning improvement.

## Environment

The experiments were run with:

- Python 3.10+
- PyTorch with CUDA
- Transformers
- PEFT
- torchvision
- Pillow
- safetensors

Install the minimal Python dependencies:

```bash
pip install -r requirements.txt
```

For InternVL custom code, load the base model with `trust_remote_code=True`.

## Data

Training data is represented as JSONL preference pairs:

```json
{
  "image": "path/to/image.jpg",
  "query": "<image>\nQuestion text",
  "chosen": "preferred answer",
  "rejected": "less preferred answer"
}
```

Some versions also include teacher fields such as `teacher_margin`. VLRewardBench examples must not be used as training data.

The repository provides data construction and leakage-check scripts, but does not redistribute third-party raw datasets. Please follow each upstream dataset license.

## Train

Example command for the main scalar reward model:

```bash
python scripts/train_scalar_reward.py \
  --model-path ./models/InternVL2_5-2B \
  --data ./data/reward_train/processed/reward_train_v4_mix_7k.jsonl \
  --output-dir ./checkpoints/scalar_reward_r602_tiles6_len3072 \
  --train-samples 6500 \
  --eval-samples 500 \
  --batch-pairs 1 \
  --grad-accum-steps 8 \
  --max-steps 812 \
  --max-epochs 1 \
  --lr 1e-5 \
  --max-length 3072 \
  --max-tiles 6 \
  --train-mode lora_head \
  --pooling-strategy last_token \
  --use-lora \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --lora-target-modules wqkv,wo,w1,w2,w3 \
  --gradient-checkpointing \
  --use-flash-attn \
  --eval-before \
  --save-checkpoint
```

## Evaluate

Example VLRewardBench evaluation:

```bash
python scripts/eval_scalar_reward_vlrb.py \
  --checkpoint ./checkpoints/scalar_reward_r602_tiles6_len3072 \
  --data ./data/VL-RewardBench/test_reward_eval.jsonl \
  --output ./outputs/reward_eval/r602_tiles6_len3072_vlrb_len3072.jsonl \
  --max-tiles 6 \
  --max-length 3072 \
  --batch-pairs 1
```

## Notes

- The final scalar reward checkpoint was saved after merging LoRA weights into the backbone and saving a separate `reward_head.pt`.
- The model is intended for research evaluation, not production moderation or safety-critical decisions.
- Third-party base models, datasets, and benchmark code retain their original licenses.

