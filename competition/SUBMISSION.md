# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal, lovable`
- Team lead: `@kaizotrillhelm`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

In `halo/kernels/lora_linear.py` and `halo/model_loading/parallel/peft_setup.py`, single-adapter LoRA projections run on 2D-flattened views with `aten.native_dropout` in `bf16` and in-place `addmm_` accumulation. In `halo/kernels/centered_rms_norm.py` and `halo/models/families/muse_glimmer.py`, centered `(1 + w)` RMSNorms use a dedicated Triton kernel that skips `dw` reductions when frozen, plain and weightless RMSNorms call `F.rms_norm`, `MuseGlimmerTextMLP` uses fused SwiGLU, and text-only batches skip `input_ids.clone()`. In `halo/trainers/sft.py`, `halo/model_loading/liger/cross_entropy.py`, and `halo/kernels/sft_head.py`, the scaled-softcapped `lm_head` runs zero-sync 4,096-row `bf16` tiles.

## Result

Warm-GPU 3-repeat interleaved `compare.py run` on 1× H200 (seed 42) gives a `1.3303×` geometric-mean speedup: `2342.0` → `3115.5` tokens/s/GPU over the reference row's fitted points, with the 32k points fitting only on the head.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Runs on 1 `H200` GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 4 minutes from a cold cache.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless `H200` reference benchmark runs (`compare.py`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Lovable | Interactive 3-mode verification and kernel telemetry studio mirrored to HuggingFace Spaces |
| HuggingFace | Static showcase hosting and sanitized agent session trajectories |

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

`FusedLoRALinear` targets single-adapter frozen-base `nn.Linear` LoRA layers; DoRA, multi-adapter, and TP>1 runs keep stock PEFT.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
