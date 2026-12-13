# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gemma4-26b-a4b-sft-ep2`
- Best-use tracks: `none`
- Team lead: `@kaizotrillhelm`
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

In `halo/kernels/gemma4_rope.py` and `halo/models/families/gemma4.py`, `apply_rotary_pos_emb` fuses Gemma 4's 256-dim and 512-dim full/proportional rotary passes into one Triton kernel directly on strided `[B, S, H, D]` tensors without transpose copies. In `halo/trainers/sft.py` and `halo/kernels/sft_head.py`, CUDA SFT forwards compact supervised (`labels != -100`) rows on a side stream before Gemma 4's 262,144-vocab softcapped `lm_head`. Tiled 4,096-row head chunks compute `tanh` softcapping (`softcap=30.0`), cross-entropy, accuracy, and entropy in one streaming Triton pass while `AdamWBF16` runs 256-tensor Hopper launches.

## Result

Warm-GPU 3-repeat interleaved `compare.py run gemma4-26b-a4b-sft-ep2` on 2× H200 (seed 42) gives a `1.1393×` geometric-mean speedup: `5494.2` → `6259.5` tokens/s/GPU, with the 8k/16k/32k points fitting on neither side.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Needs 2 NVIDIA H200 GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless 2× `H200` reference benchmark runs (`compare.py`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| HuggingFace | Static showcase writeup hosting (`KaizoTrillhelm/halo-competition-2026`) and sanitized agent session trajectories |

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Head compaction skips prompt (`-100`) positions and adds no projection reduction when every token is supervised; TP>1, CP>1, PP>1, DFT, and label-smoothed SFT keep the stock forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
