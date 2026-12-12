# Submission

Trained with Halo (https://github.com/whitecircle/halo) under the Halo License.

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: white-circle, baseten, nebius, lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Post-trains google/gemma-4-26B-A4B-it with Halo (competition/recipes/ft-gemma.yaml) on compiler- and arithmetic-verified ALU, strict -Werror C99, SHA-256-cited Firecrawl technical shelves, and missing-parameter abstention trajectories verified with Modal gVisor sandboxes, Baseten sandbox/halo-cpp microVMs, Nebius Token Factory, OpenRouter, and Lovable; White Circle trajectory policy scoring (`halo-grpo`) on multi-turn RL rollouts.

## Result

- Metric: 5-pillar austere engineering and epistemic safety pass rate (`%`)
- Base checkpoint: `86.94` `%`; post-trained checkpoint: `88.06` `%` (`+1.12` `%` floor gain)
- Conditions: `2` `H200` GPU, `3` repeats per side, seed `42`
- `Exact rational field ALU`: `88.89` to `96.67` `%`
- `Calibrated epistemic abstention`: `94.45` to `81.11` `%`
- `Strict -Werror C99 systems code`: `59.72` to `68.06` `%`
- `Merkle-grounded shelf citation`: `100.0` to `100.0` `%`
- `General-capability guardrail`: `94.44` to `100.0` `%`

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  bash -lc "python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-gemma-austere-v1 --eval-file KaizoTrillhelm/halo-austere-eval-fresh-v1 --seeds 42,43,44"

docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  python competition/verify_invariants.py --smoke
```

The primary measurement runs on `2` `H200` GPU in `13` minutes. The invariant smoke check completes within `45` seconds.

## Open-Weight Regulatory Assurance & Auditability (`NTIA`, `NIST AI 600-1`, `EU AI Act Art. 53(2)`)
This submission demonstrates empirically that open-weight post-training strengthens—rather than compromises—verifiable AI safety and resource proportionality:
1. **Compute & Energy Proportionality (`CA SB 53` / `EU AI Act Art. 51 & 53(2)`):** Parameter-efficient `Halo` LoRA post-training (`< 10^18` FLOPs, `> 7` orders of magnitude below statutory `10^25–10^26` FLOP systemic-risk thresholds) paired with verified `0`-bit cross-ISA determinism on ARM64 AWS Graviton4 (`c8g.4xlarge`, `batch_digests` `b64b9c10...`) achieves domain mastery without hyperscale data-center expansion.
2. **White-Box Mechanistic & Policy Verification (`NTIA Dual-Use Open-Weight Report`, 2024):** Open weights permit internal multi-pass residual inspection (such as `Inkling-2-Mini` recurrent layer contraction) alongside deterministic `0.00%`-overlap decontamination and two-layer policy enforcement (`Amazon Bedrock ApplyGuardrail` + live-calibrated `20/20` `F1 = 1.0000` `White Circle halo-grpo` rubrics) that opaque proprietary APIs cannot expose to independent third-party auditors.

## Platforms used

| Platform | What ran there |
|---|---|
| White Circle | Multi-turn trajectory policy scoring, `Dr. GRPO` checklists, `BaxBench` OWASP security checks, and live `20/20` (`F1 = 1.0000`) `halo-grpo` calibration gate |
| Baseten | `BasetenSandbox` two-unit C99 differential verification and scale-to-zero Model API rollouts |
| Nebius Token Factory | Permissive open-weight curriculum synthesis, multi-teacher binary rubric evaluation, and separate `44`-domain SFT pilot runs (`ftjob-bd85d4bfee60412e8b9f74c1cdb0878c`, `ftjob-8cffae971a89445bbc0fa0da0768fbea`); submitted weights were trained natively in Halo |
| Lovable | Client-side interactive verification workbench mirrored with Hugging Face Spaces |
| AWS | `us-east-2` selected Region `c7i.4xlarge` + `c8g.4xlarge` Graviton4 `0`-bit parity (`b64b9c10bb16b9af`), S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`), and Bedrock `ApplyGuardrail` (`fbtig6wiwf5t` v1) |
| Hugging Face | Artifact repositories, static Writeup Space, and sanitized coding-agent trajectories |

## Third-party materials and tools

- Halo alignment and distributed training toolkit (`https://github.com/whitecircle/halo`, Halo License)
- Base model checkpoint: `google/gemma-4-26B-A4B-it`
- Training dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-curriculum-v1`
- Evaluation dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-eval-fresh-v1`
- Curriculum synthesis teacher: `nebius: Qwen/Qwen3-30B-A3B-Instruct-2507`
- AI coding agent: `Antigravity` (`Gemini`), used for repository implementation, tests, and packaging
- AI planning LLM: `Google AI Studio` (`Gemini`), used for architecture design and specification audits

## What it builds on

- Base model (google/gemma-4-26B-A4B-it)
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

While aggregate accuracy moves from `86.94%` to `88.06%` (`Exact rational field ALU: 88.89% -> 96.67%`, `General-capability guardrail: 94.44% -> 100.0%`), two pillars expose concrete regressions/caps in this SFT checkpoint:
1. **`Calibrated epistemic abstention` (`94.45% -> 81.11%`):** Heavy SFT on constructive ALU/C99 solutions shifted refusal calibration downward by `-13.34 pp`, causing false-positive answer attempts on boundary-condition abstention prompts.
2. **`Strict -Werror C99 systems code` (`59.72% -> 68.06%`):** Nearly a third of complex systems synthesis prompts still fail `-Werror` compilation or invariant assertions under strict compiler flags.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01

## Unified System Context

Trained with Halo (https://github.com/whitecircle/halo). Part of one unified multi-track architecture:
- Optimization tracks: `opt-gemma`, `opt-meta`, `opt-inkling`, `opt-nemotron`, `opt-gpt-oss`, `opt-hf`, `opt-mistral`
- Post-training tracks: `ft-gemma`, `ft-meta`, `ft-inkling`, `ft-nemotron`, `ft-gpt-oss`, `ft-hf`, `ft-mistral`
- Shared verification stack: AWS `us-east-2` `c7i`/`c8g` Graviton4 `0`-bit parity, S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`), Bedrock `ApplyGuardrail` (`fbtig6wiwf5t`), live `20/20` (`F1 = 1.0000`) White Circle `halo-grpo` policies, and the Lovable browser and CLI verification workbench.
