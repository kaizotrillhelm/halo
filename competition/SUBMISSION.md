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

In `halo/model_loading/liger/cross_entropy.py` and `halo/kernels/sft_head.py`, `Inkling-2-Mini`'s sliced `200,058`-row `lm_head` weight pads to `200,064` (`% 8 == 0`) for Tensor Core alignment while the Triton softcapped (`30.0 * tanh(z / 30.0)`) cross-entropy kernel masks columns `>= 200,058` in softmax and zeroes them before backward GEMMs. `halo/trainers/sft.py` removes `.nonzero()` host syncs via 0-D GPU token counters. `halo/kernels/lora_linear.py` folds attention LoRA projections onto 2D cuBLASLt GEMMs, and `halo/kernels/inkling2_swiglu.py` fuses looped MoE softcapped SwiGLU.

## Result

Warm-GPU 3-repeat interleaved `compare.py run` on 1× H200 (seed 42) gives a `1.0768×` geometric-mean speedup: `2378.7` → `2561.4` tokens/s/GPU, with the 32k points fitting only on the head.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Runs on 1 `H200` GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 4 minutes from a cold cache.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless 1× `H200` reference benchmark runs (`compare.py`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| HuggingFace | Static showcase writeup hosting (`KaizoTrillhelm/halo-competition-2026`) and sanitized agent session trajectories |

## What it builds on

- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Zero-sync 4,096-row head fusion applies to single-stage CUDA causal SFT; TP>1, CP>1, and PP>1 keep the stock forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
