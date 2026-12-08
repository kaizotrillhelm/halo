# Submission

- **Codename**: `Sally3-4B` (`Qwen/Qwen3-4B-Instruct-2507`)

## Track

- Track ID is `ft-hf`
- Model ID is `Qwen/Qwen3-4B-Instruct-2507`
- Partner tracks are `modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle`
- Team lead: @kaizotrillhelm
- Public fork branch is `ft-hf`

## What changed and why

We post-trained `Qwen/Qwen3-4B-Instruct-2507` with Halo using `competition/recipes/ft-hf.yaml` on `https://huggingface.co/datasets/KaizoTrillhelm/halo-qwen-5kernel-8k`. Every training example passed Python `Decimal` checks and two-unit `gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic` compilation inside Halo `ModalSandbox` and Baseten `sandbox/halo-cpp:b019fe1569fbb339c32d2-09a51cea`. Citation spans came from Firecrawl SHA-256 shelves and passed Nebius Token Factory and OpenRouter zero-retention rubric checks.

## Result


Trained with Halo at `https://github.com/whitecircle/halo`.

- Metric is 5-pillar unseen fresh engineering/safety pass rate (3-seed mean) (`%`)
- Base zero-shot model scored `48.33`%
- Base two-shot format contract scored `50.83`%
- Post-trained checkpoint `KaizoTrillhelm/halo-ft-hf-austere-v2` scored `67.5`% across `3` seeds
- Evaluation logs and training traces are in `competition/eval_results.json` and `competition/logs/h200_train.log`

- `c99_systems` moved from `95.83%` to `100.0%`
- `epistemic_abstention` moved from `37.5%` to `43.06%`
- `exact_alu` moved from `23.61%` to `20.83%`
- `general_guardrail` moved from `68.06%` to `77.78%`
- `grounded_citation` moved from `16.67%` to `95.83%`
- `external_anchor (ft-hf)` moved from `92.0%` to `86.0%`

## How to reproduce

```bash
python scripts/training/sft.py competition/recipes/ft-hf.yaml
python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-hf-austere-v2 --fresh-seed 20261211 --fresh-count 120 --seeds 42,43,44
```

Evaluation runs on 1 `H200` GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 8 minutes.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless `H200` training, evaluation, and `ModalSandbox` gVisor C99 checks |
| Baseten | `BasetenSandbox` (`sandbox/halo-cpp:b019fe1569fbb339c32d2-09a51cea`, 17/17 two-unit C99 parity) and Model API synthesis |
| Token Factory by Nebius | Permissive `Apache-2.0` open-weight curriculum synthesis (`Qwen/Qwen3-30B-A3B-Instruct-2507`) and 240-call binary rubric audit |
| OpenRouter | Zero-retention (`data_collection: deny`) cross-family binary rubric validation |
| Firecrawl | Grounded technical specification shelves (10 cached docs, 176 SHA-256 chunks) |
| Lovable | Interactive 3-mode verification and showcase studio mirrored to HuggingFace Spaces |
| White Circle | Scored multi-turn agent trajectories and anti-reward-hacking policies |
| HuggingFace | Public model checkpoints, two-split datasets, and static showcase hosting |

## What it builds on

- Base model (Qwen/Qwen3-4B-Instruct-2507)
- Microsoft Z3 Theorem Prover (MIT, https://github.com/Z3Prover/z3)
- LuxiaSL/metabasis (MIT, https://github.com/LuxiaSL/metabasis)
- Modal Sandbox SDK
- Baseten Sandbox API
- Nebius Token Factory API
- Firecrawl API
- OpenRouter API
- Lovable

## Limits

Targets text-only field engineering, rational arithmetic, strict C99 synthesis, calibrated abstention, and grounded technical citation rather than multimodal vision inputs.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
