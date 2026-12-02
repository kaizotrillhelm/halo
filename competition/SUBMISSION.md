# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `qwen3-4b-sft-1gpu`
- Best-use tracks: `none`
- Team lead: `@kaizotrillhelm`
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

In `halo/trainers/sft.py`, `halo/model_loading/liger/cross_entropy.py`, and `halo/kernels/sft_head.py`, CUDA SFT forwards compact supervised (`labels != -100`) rows on a side stream overlapped with the decoder backbone. Tiled 512-row head chunks compute cross-entropy, token accuracy, and Shannon entropy in one streaming Triton pass with zero-copy in-place backward scaling. Single-GPU SFT defers L2 gradient clipping into `AdamWBF16`, and `halo/optimizers/adamw_bf16.py` enables 256-tensor fused launches on Ampere, Ada, and Hopper alongside Blackwell.

## Result

Pending full 12-point `compare.py run qwen3-4b-sft-1gpu` measurement on H200 (`final_review: false`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

Needs 1 NVIDIA H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Head compaction skips prompt (`-100`) positions and adds no projection reduction when every token is supervised; TP>1, CP>1, PP>1, DFT, and label-smoothed SFT keep the stock forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
