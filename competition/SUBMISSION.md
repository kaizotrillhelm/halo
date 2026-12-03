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

Geometric-mean throughput rose from 2,361.0 to 2,671.8 tokens/s/GPU (`1.1316x`, `+13.16%`, all 9 shared points outside noise) across `muse-glimmer-30b-sft-lora-1gpu` on 1 `H200` GPU over `HuggingFaceH4/ultrachat_200k` (`train_sft`, 25 steps, 3 interleaved repeats, seed 42). Peak allocated memory fell from 125.3 to 78.9 GiB at `seq 4k, batch 5`, allowing `seq 32k, batch 1` to fit on the head (`91.6 GiB`) while OOMing on the base, and `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` all passed (`728/728` stepped parameters).

- `seq 1k, batch 1`: `1651.5 -> 1402.9 tokens/s/GPU` (`61.1 -> 58.8 GiB`)
- `seq 1k, largest batch that fits (16)`: `2592.2 -> 3123.0 tokens/s/GPU` (`111.8 -> 74.6 GiB`)
- `seq 2k, batch 1`: `2182.1 -> 2381.3 tokens/s/GPU` (`64.4 -> 59.8 GiB`)
- `seq 2k, largest batch that fits (8)`: `2566.4 -> 3088.7 tokens/s/GPU` (`111.8 -> 74.6 GiB`)
- `seq 4k, batch 1`: `2404.5 -> 2717.9 tokens/s/GPU` (`71.2 -> 61.9 GiB`)
- `seq 4k, largest batch that fits (5)`: `2544.8 -> 3062.8 tokens/s/GPU` (`125.3 -> 78.9 GiB`)
- `seq 8k, batch 1`: `2475.6 -> 2900.5 tokens/s/GPU` (`84.7 -> 66.2 GiB`)
- `seq 8k, largest batch that fits (2)`: `2510.1 -> 3011.6 tokens/s/GPU` (`111.8 -> 74.7 GiB`)
- `seq 16k, batch 1` / `largest batch that fits (1)`: `2500.8 -> 2960.9 tokens/s/GPU` (`111.8 -> 74.7 GiB`)
- `seq 32k, batch 1` / `largest batch that fits (1)`: does not fit on base (`91.6 GiB` on head)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Runs on 1 `H200` GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 4 minutes from a cold cache.

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Head compaction skips prompt (`-100`) positions and adds no projection reduction when every token is supervised; TP>1, CP>1, PP>1, DFT, and label-smoothed SFT keep the stock forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
