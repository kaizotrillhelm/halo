# Submission

- **Codename**: `Miniqui-3-8B` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`)

## Track

- Track ID is `ft-mistral`
- Model ID is `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Partner tracks are `modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle`
- Team lead: @kaizotrillhelm
- Public fork branch is `ft-mistral`

## What changed and why

We post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` with Halo using `competition/recipes/ft-mistral.yaml` on `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-curriculum-v1`. Every training example passed Python `Decimal` checks and two-unit `gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic` compilation inside Halo `ModalSandbox` and Baseten `sandbox/halo-cpp:b019fe1569fbb339c32d2-09a51cea`. Citation spans came from Firecrawl SHA-256 shelves and passed Nebius Token Factory and OpenRouter zero-retention rubric checks.

## Result

Mean 3-seed pass rate moved from `26.67%` on the base checkpoint to `74.44%` on `https://huggingface.co/KaizoTrillhelm/halo-ft-mistral-austere-v1`. Both checkpoints ran on `H200` across the 120 disjoint items of `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-eval-fresh-v1` at seeds 42, 43, and 44 with `0.00%` unstripped 8-gram overlap.

- `Exact rational field ALU` changed from `0.00%` to `46.67%`
- `Calibrated epistemic abstention` changed from `35.56%` to `100.00%`
- `Strict -Werror C99 systems code` changed from `52.78%` to `59.72%`
- `Merkle-grounded shelf citation` changed from `14.82%` to `100.00%`
- `General-capability guardrail` changed from `33.33%` to `72.22%`

## How to reproduce

```bash
python scripts/training/sft.py competition/recipes/ft-mistral.yaml
python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-mistral-austere-v1 --eval-file KaizoTrillhelm/halo-austere-eval-fresh-v1 --seeds 42,43,44
```

Evaluation runs on 1 `H200` GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 6 minutes.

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

- Base model (mistralai/Ministral-3-8B-Instruct-2512-BF16)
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
