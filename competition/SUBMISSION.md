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

In `halo/trainers/sft.py`, `halo/model_loading/liger/cross_entropy.py`, and `halo/kernels/sft_head.py`, CUDA SFT forwards compact supervised (`labels != -100`) rows on a side stream before Gemma 4's 262,144-vocab softcapped `lm_head`. Tiled 512-row head chunks compute in-register `tanh` softcapping (`softcap=30.0`), cross-entropy, token accuracy, and Shannon entropy in one streaming Triton pass with zero-copy in-place backward scaling. This eliminates the unfused `[B*S, 262144]` fp32 logit and softcap allocations on `Gemma4ForConditionalGeneration`, while `halo/optimizers/adamw_bf16.py` enables 256-tensor fused launches on Hopper.

## Result

Pending full 12-point `compare.py run gemma4-26b-a4b-sft-ep2` measurement on 2× H200 (`final_review: false`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Needs 2 NVIDIA H200 GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Head compaction skips prompt (`-100`) positions and adds no projection reduction when every token is supervised; TP>1, CP>1, PP>1, DFT, and label-smoothed SFT keep the stock forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
