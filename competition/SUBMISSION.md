# Submission

Trained with Halo (https://github.com/whitecircle/halo) under the Halo License.

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal, white-circle, lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

Post-trains meta-models/Muse-Glimmer-30B with Halo (competition/recipes/ft-meta.yaml) on compiler- and arithmetic-verified ALU, strict -Werror C99, SHA-256-cited Firecrawl technical shelves, and missing-parameter abstention trajectories verified with Modal gVisor sandboxes, Baseten sandbox/halo-cpp microVMs, Nebius Token Factory, OpenRouter, and Lovable.

## Result

- Metric: 5-pillar austere engineering and epistemic safety pass rate (`%`)
- Base checkpoint: `65.83` `%`; post-trained checkpoint: `86.11` `%` (`+20.28` `%` floor gain)
- Conditions: `1` `H200` GPU, `3` repeats per side, seed `42`
- `Exact rational field ALU`: `65.56` to `86.67` `%`
- `Calibrated epistemic abstention`: `100.0` to `80.0` `%`
- `Strict -Werror C99 systems code`: `0.0` to `93.06` `%`
- `Merkle-grounded shelf citation`: `98.15` to `100.0` `%`
- `General-capability guardrail`: `64.82` to `72.22` `%`

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  bash -lc "python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-meta-austere-v1 --eval-file KaizoTrillhelm/halo-austere-eval-fresh-v1 --seeds 42,43,44"

docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  python competition/verify_invariants.py --smoke
```

The primary measurement runs on `1` `H200` GPU in `11` minutes. The invariant smoke check completes within `45` seconds.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless `H100` and `H200` training, `compare.py` reference runs, and `ModalSandbox` C99 checks |
| White Circle | Multi-turn trajectory policy scoring, `Dr. GRPO` checklists, and `BaxBench` OWASP security checks |
| Lovable | Client-side interactive verification workbench mirrored with Hugging Face Spaces |
| AWS | `us-east-2` EFA/S3 Express infrastructure kit and Amazon Cedar policy verification |
| Hugging Face | Artifact repositories, static Writeup Space, and sanitized coding-agent trajectories |

## Third-party materials and tools

- Halo alignment and distributed training toolkit (`https://github.com/whitecircle/halo`, Halo License)
- Base model checkpoint: `meta-models/Muse-Glimmer-30B`
- Training dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-curriculum-v1`
- Evaluation dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-eval-fresh-v1`
- Curriculum synthesis teacher: `nebius: Qwen/Qwen3-30B-A3B-Instruct-2507`
- AI coding agent: `Antigravity` (`Gemini`), used for repository implementation, tests, and packaging
- AI planning LLM: `Google AI Studio` (`Gemini`), used for architecture design and specification audits

## What it builds on

- Base model (meta-models/Muse-Glimmer-30B)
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
