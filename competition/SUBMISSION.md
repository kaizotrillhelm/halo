# Submission

- **Model**: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `async-rl`
- Reference row (optimization tracks): `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: `modal, lovable`
- Team lead: `@kaizotrillhelm`
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

In `halo/models/families/nemotron_h.py`, `_grouped_chunk_scan` replaces four intra-chunk `fp32` `einsum` calls and `8x` `G.repeat_interleave(heads_per_group)` expansion with grouped `bf16` Tensor-Core `torch.bmm` contractions while keeping `A_cumsum`, `segment_sum`, and inter-chunk state propagation in `fp32` across packed `seq_idx` documents. In `halo/kernels/head_logprobs.py`, CUDA `chunked_head_logprobs` widens `>= 65,536`-vocabulary tiles to `32,768` columns, halving tile passes on `Nemotron`'s `131,072` head.

## Result

Warm-GPU 3-repeat interleaved `compare.py run` on 8× H200 (seed 42) gives a `1.0690×` geometric-mean speedup: `4.47` → `4.78` samples/s/GPU on the seq 6k, batch 8 point.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 1024x1
```

Runs on 8 `H200` GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 5 minutes from a cold cache.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless `H200` reference benchmark runs (`compare.py`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Lovable | Interactive 3-mode verification and kernel telemetry studio mirrored to HuggingFace Spaces |
| HuggingFace | Static showcase hosting and sanitized agent session trajectories |

## What it builds on

- None

## Limits

Grouped `bf16` `bmm` chunk scan targets CUDA `bf16`/`fp16` Mamba-2 forwards; CPU runs execute the same grouped `bmm` layout in `fp32`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
