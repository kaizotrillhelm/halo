# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `none`
- Team lead: `@kaizotrillhelm`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

In `halo/models/families/muse_glimmer.py` and `halo/model_loading/model_preparation.py`, `MuseGlimmerTextCenteredRMSNorm` runs Liger's Gemma-mode `1 + w` Triton kernel, `MuseGlimmerRMSNorm` runs `F.rms_norm`, and `MuseGlimmerTextMLP` fuses its SwiGLU activation across all 52 decoder layers. In `halo/trainers/sft.py` and `halo/kernels/sft_head.py`, CUDA SFT forwards compact supervised (`labels != -100`) rows on a side stream before Muse-Glimmer's 202,048-vocab `lm_head`. Tiled 4,096-row head chunks fuse `output_multiplier` scaling, `tanh` softcapping, cross-entropy, accuracy, and entropy in one streaming Triton pass while `AdamWBF16` runs 256-tensor Hopper launches.

## Result

Pending full 12-point `compare.py run muse-glimmer-30b-sft-lora-1gpu` measurement on H200 (`final_review: false`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs 1 NVIDIA H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Head compaction skips prompt (`-100`) positions and adds no projection reduction when every token is supervised; TP>1, CP>1, PP>1, DFT, and label-smoothed SFT keep the stock forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
