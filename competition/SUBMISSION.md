# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `none`
- Team lead: `@kaizotrillhelm`
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

In `halo/kernels/inkling2_swiglu.py` and `halo/models/families/inkling2.py`, `Inkling2SoftcappedSwiGLU` and `Inkling2LoopSoftcappedSwiGLU` run a fused forward and backward Triton kernel directly over strided `[gate | up]` expert projections across all 48 looped MoE calls per step. In `halo/trainers/sft.py`, `halo/model_loading/liger/cross_entropy.py`, and `halo/kernels/sft_head.py`, CUDA SFT forwards compact supervised (`labels != -100`) rows on a side stream before Inkling 2's truncated 200,058-vocab softcapped `lm_head`. Tiled 4,096-row head chunks compute `softcap=30.0`, cross-entropy, accuracy, and entropy in one streaming Triton pass while `AdamWBF16` enables 256-tensor Hopper launches.

## Result

Geometric-mean throughput rose from 2,440.3 to 2,601.9 tokens/s/GPU (`1.0662x`, `+6.62%`, 8 of 9 shared points outside noise) across `inkling2-mini-sft-lora-1gpu` on 1 `H200` GPU over `HuggingFaceH4/ultrachat_200k` (`train_sft`, 25 steps, 3 interleaved repeats, seed 42). Peak allocated memory fell from 136.6 to 102.4 GiB at `seq 4k, batch 5`, allowing `seq 32k, batch 1` to fit on the head (`134.2 GiB`) while OOMing on the base, and `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` all passed (`240/240` stepped parameters).

- `seq 1k, batch 1`: `1139.1 -> 1092.8 tokens/s/GPU` (`53.6 -> 51.9 GiB`)
- `seq 1k, largest batch that fits (16)`: `2706.4 -> 2976.1 tokens/s/GPU` (`119.2 -> 91.8 GiB`)
- `seq 2k, batch 1`: `2217.6 -> 2192.2 tokens/s/GPU` (`58.0 -> 54.6 GiB`, within noise)
- `seq 2k, largest batch that fits (8)`: `2867.5 -> 3170.9 tokens/s/GPU` (`119.2 -> 91.8 GiB`)
- `seq 4k, batch 1`: `2675.3 -> 2813.0 tokens/s/GPU` (`66.7 -> 59.9 GiB`)
- `seq 4k, largest batch that fits (5)`: `2902.6 -> 3218.9 tokens/s/GPU` (`136.6 -> 102.4 GiB`)
- `seq 8k, batch 1`: `2741.4 -> 2971.0 tokens/s/GPU` (`84.2 -> 70.5 GiB`)
- `seq 8k, largest batch that fits (2)`: `2815.6 -> 3106.8 tokens/s/GPU` (`119.2 -> 91.8 GiB`)
- `seq 16k, batch 1` / `largest batch that fits (1)`: `2611.8 -> 2859.8 tokens/s/GPU` (`119.2 -> 91.8 GiB`)
- `seq 32k, batch 1` / `largest batch that fits (1)`: does not fit on base (`134.2 GiB` on head)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Runs on 1 `H200` GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 4 minutes from a cold cache.

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Head compaction skips prompt (`-100`) positions and adds no projection reduction when every token is supervised; TP>1, CP>1, PP>1, DFT, and label-smoothed SFT keep the stock forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
