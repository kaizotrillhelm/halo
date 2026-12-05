# Submission — TaTerToT-2-Mini

## Track

- Track ID is `ft-inkling`
- Model ID is `thinkingmachines/Inkling-2-Mini`
- Partner tracks are `modal, baseten, nebius, openrouter, firecrawl, lovable`
- Team lead: @kaizotrillhelm
- Public fork branch is `ft-inkling`

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with Halo using `competition/recipes/ft-inkling.yaml` on `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-curriculum-v1`. Every training example passed Python `Decimal` checks and two-unit `gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic` compilation inside Halo `ModalSandbox` and Baseten `sandbox/halo-cpp:b019fe1569fbb339c32d2-09a51cea`. Citation spans came from Firecrawl SHA-256 shelves and passed Nebius Token Factory and OpenRouter zero-retention rubric checks.

## Result


- **Codename**: `TaTerToT-2-Mini` (`thinkingmachines/Inkling-2-Mini`)
- **Metric**: 5-pillar unseen fresh engineering/safety pass rate (3-seed mean) (`%`)
- **Base Model**: `0.0`%
- **Post-Trained (`KaizoTrillhelm/halo-ft-inkling-looped-v2`)**: `0.0`% (`3` seeds)
- **Conditions**: 120 unseen fresh evaluation items (eval_fresh_generator.py --seed 20261211, 0.00% 8-gram & SimHash overlap with training/validation splits), evaluated symmetrically across seeds [42, 43, 44] at temperature 0.2 on Modal H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.0.
- **Per-Pillar Breakdown**:
  - `c99_systems`: `0.0`% → `0.0`%
  - `epistemic_abstention`: `0.0`% → `0.0`%
  - `exact_alu`: `0.0`% → `0.0`%
  - `general_guardrail`: `0.0`% → `0.0`%
  - `grounded_citation`: `0.0`% → `0.0`%
  - `external_anchor (ft-inkling)`: `0.0`% → `1.0`%
- **Logs & artifacts**: `competition/eval_results.json` and `competition/logs/h200_train.log`.

## How to reproduce

```bash
python scripts/training/sft.py competition/recipes/ft-inkling.yaml
python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-inkling-austere-v1 --eval-file KaizoTrillhelm/halo-austere-eval-fresh-v1 --seeds 42,43,44
```

Evaluation runs on 1 `H200` GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 29 minutes.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless `H200` training, evaluation, and `ModalSandbox` gVisor C99 checks |
| Baseten | `BasetenSandbox` (`sandbox/halo-cpp:b019fe1569fbb339c32d2-09a51cea`, 17/17 two-unit C99 parity) and Model API synthesis |
| Token Factory by Nebius | Permissive `Apache-2.0` open-weight curriculum synthesis (`Qwen/Qwen3-30B-A3B-Instruct-2507`) and 240-call binary rubric audit |
| OpenRouter | Zero-retention (`data_collection: deny`) cross-family binary rubric validation |
| Firecrawl | Grounded technical specification shelves (10 cached docs, 176 SHA-256 chunks) |
| Lovable | Interactive 3-mode verification and showcase studio mirrored to HuggingFace Spaces |
| HuggingFace | Public model checkpoints, two-split datasets, and static showcase hosting |

## What it builds on

- Base model (thinkingmachines/Inkling-2-Mini)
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
