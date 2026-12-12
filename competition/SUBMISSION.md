# Submission

Trained with Halo (https://github.com/whitecircle/halo) under the Halo License.

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Best-use tracks: white-circle, firecrawl, nebius, lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

Post-trains nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 with Halo (competition/recipes/ft-nemotron.yaml) on compiler- and arithmetic-verified ALU, strict -Werror C99, SHA-256-cited Firecrawl technical shelves, and missing-parameter abstention trajectories verified with Modal gVisor sandboxes, Baseten sandbox/halo-cpp microVMs, Nebius Token Factory, OpenRouter, and Lovable.

## Result

- Metric: 5-pillar unseen fresh engineering/safety pass rate (3-seed mean) (`%`)
- Base checkpoint: `5.55` `%`; post-trained checkpoint: `36.94` `%` (`+31.38` `%` floor gain)
- Conditions: `2` `H200` GPU, `3` repeats per side, seed `42`
- `c99_systems`: `1.39` to `20.83` `%`
- `epistemic_abstention`: `0.0` to `12.5` `%`
- `exact_alu`: `0.0` to `41.67` `%`
- `general_guardrail`: `26.39` to `50.0` `%`
- `grounded_citation`: `0.0` to `59.72` `%`

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  bash -lc "python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-nemotron-longctx-v2 --fresh-seed 20261211 --fresh-count 120 --seeds 42,43,44"

docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  python competition/verify_invariants.py --smoke
```

The primary measurement runs on `2` `H200` GPU in `12` minutes. The invariant smoke check completes within `45` seconds.

## Platforms used

| Platform | What ran there |
|---|---|
| White Circle | Multi-turn trajectory policy scoring, `Dr. GRPO` checklists, `BaxBench` OWASP security checks, and live `20/20` (`F1 = 1.0000`) `halo-grpo` calibration gate |
| Firecrawl | Technical and statutory specification scraping into SHA-256 Merkle byte-span citation shelves |
| Nebius Token Factory | Permissive open-weight curriculum synthesis, multi-teacher binary rubric evaluation, and separate `44`-domain SFT pilot runs (`ftjob-bd85d4bfee60412e8b9f74c1cdb0878c`, `ftjob-8cffae971a89445bbc0fa0da0768fbea`); submitted weights were trained natively in Halo |
| Lovable | Client-side interactive verification workbench mirrored with Hugging Face Spaces |
| AWS | `us-east-2` selected Region `c7i.4xlarge` + `c8g.4xlarge` Graviton4 `0`-bit parity (`b64b9c10bb16b9af`), S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`), and Bedrock `ApplyGuardrail` (`fbtig6wiwf5t` v1) |
| Hugging Face | Artifact repositories, static Writeup Space, and sanitized coding-agent trajectories |

## Third-party materials and tools

- Halo alignment and distributed training toolkit (`https://github.com/whitecircle/halo`, Halo License)
- Base model checkpoint: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Training dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-nemotron-longctx-8k`
- Evaluation dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-eval-fresh-v1`
- Curriculum synthesis teacher: `nebius: Qwen/Qwen3-30B-A3B-Instruct-2507`
- AI coding agent: `Antigravity` (`Gemini`), used for repository implementation, tests, and packaging
- AI planning LLM: `Google AI Studio` (`Gemini`), used for architecture design and specification audits

## What it builds on

- Base model (nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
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

## Remaining Failure Modes

While the tuned checkpoint improves overall pass rate by `+31.38 pp` (`5.55% -> 36.94%`), two measured pillars still show clear failure headroom on the 120 unseen fresh tasks:
1. **`epistemic_abstention` (`0.0% -> 12.5%`):** Under ambiguous or missing-parameter prompts, the model still over-commits to plausible parameter assumptions rather than abstaining on `87.5%` of abstention probes.
2. **`c99_systems` (`1.39% -> 20.83%`):** Under strict `-Werror` compilation and memory/UB sanitizer harnesses, pointer-lifetime and signed-overflow edge cases account for the majority of remaining compile/runtime rejections.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01

## Unified System Context

Trained with Halo (https://github.com/whitecircle/halo). Part of one unified multi-track architecture:
- Optimization tracks: `opt-gemma`, `opt-meta`, `opt-inkling`, `opt-nemotron`, `opt-gpt-oss`, `opt-hf`, `opt-mistral`
- Post-training tracks: `ft-gemma`, `ft-meta`, `ft-inkling`, `ft-nemotron`, `ft-gpt-oss`, `ft-hf`, `ft-mistral`
- Shared verification stack: AWS `us-east-2` `c7i`/`c8g` Graviton4 `0`-bit parity, S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`), Bedrock `ApplyGuardrail` (`fbtig6wiwf5t`), live `20/20` (`F1 = 1.0000`) White Circle `halo-grpo` policies, and the Lovable browser and CLI verification workbench.
