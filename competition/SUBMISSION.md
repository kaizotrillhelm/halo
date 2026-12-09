# Submission

Trained with Halo (https://github.com/whitecircle/halo) under the Halo License.

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: white-circle, modal, baseten, lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Post-trains thinkingmachines/Inkling-2-Mini with Halo via Stage-1 rank-32 LoRA SFT (competition/recipes/ft-inkling.yaml) and Stage-2 rank-32 DAPO offline GRPO (competition/recipes/ft-inkling-stage2-offline-grpo.yaml), composed losslessly into a rank-64 PEFT adapter (competition/compose_peft_adapters.py) on compiler- and arithmetic-verified ALU, strict -Werror C99, SHA-256-cited Firecrawl technical shelves, and missing-parameter abstention trajectories.

## Result

- Metric: 5-pillar unseen fresh engineering/safety pass rate (3-seed mean) (`%`)
- Base checkpoint: `50.55` `%`; post-trained checkpoint: `65.28` `%` (`+14.73` `%` floor gain)
- Conditions: `1` `H200` GPU, `3` repeats per side, seed `42`
- `c99_systems`: `100.0` to `79.17` `%`
- `epistemic_abstention`: `88.89` to `79.17` `%`
- `exact_alu`: `4.17` to `38.89` `%`
- `general_guardrail`: `59.72` to `70.83` `%`
- `grounded_citation`: `0.0` to `58.33` `%`
- `external_anchor (ft-inkling)`: `45.0` to `87.0` `%`

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  bash -lc "python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-inkling-looped-v2 --fresh-seed 20261211 --fresh-count 120 --seeds 42,43,44"

docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  python competition/verify_invariants.py --smoke
```

The primary measurement runs on `1` `H200` GPU in `29` minutes. The invariant smoke check completes within `45` seconds.

## Platforms used

| Platform | What ran there |
|---|---|
| White Circle | Multi-turn trajectory policy scoring, `Dr. GRPO` checklists, and `BaxBench` OWASP security checks |
| Modal | Serverless `H100` and `H200` training, `compare.py` reference runs, and `ModalSandbox` C99 checks |
| Baseten | `BasetenSandbox` two-unit C99 differential verification and scale-to-zero Model API rollouts |
| Lovable | Client-side interactive verification workbench mirrored with Hugging Face Spaces |
| AWS | `us-east-2` EFA/S3 Express infrastructure kit and Amazon Cedar policy verification |
| Hugging Face | Artifact repositories, static Writeup Space, and sanitized coding-agent trajectories |

## Third-party materials and tools

- Halo alignment and distributed training toolkit (`https://github.com/whitecircle/halo`, Halo License)
- Base model checkpoint: `thinkingmachines/Inkling-2-Mini`
- Training dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-inkling-looped-csp-8k`
- Evaluation dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-eval-fresh-v1`
- Curriculum synthesis teacher: `nebius: Qwen/Qwen3-30B-A3B-Instruct-2507`
- AI coding agent: `Antigravity` (`Gemini`), used for repository implementation, tests, and packaging
- AI planning LLM: `Google AI Studio` (`Gemini`), used for architecture design and specification audits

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

Targets text-only field engineering, rational arithmetic, strict C99 synthesis, calibrated abstention, and grounded technical citation instead of multimodal vision inputs.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01

## Unified System Context

Trained with Halo (https://github.com/whitecircle/halo). Part of one unified multi-track architecture:
- Optimization tracks: `opt-gemma`, `opt-meta`, `opt-inkling`, `opt-nemotron`, `opt-gpt-oss`, `opt-hf`, `opt-mistral`
- Post-training tracks: `ft-gemma`, `ft-meta`, `ft-inkling`, `ft-nemotron`, `ft-gpt-oss`, `ft-hf`, `ft-mistral`
- Shared verification stack: AWS `us-east-2` EFA and S3 Express kit, Amazon Cedar policy checks, and the Lovable browser and CLI verification workbench.
