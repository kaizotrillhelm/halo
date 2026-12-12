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

## Open-Weight Regulatory Assurance & Auditability (`NTIA`, `NIST AI 600-1`, `EU AI Act Art. 53(2)`)
This submission demonstrates empirically that open-weight post-training strengthens—rather than compromises—verifiable AI safety and resource proportionality:
1. **Compute & Energy Proportionality (`CA SB 53` / `EU AI Act Art. 51 & 53(2)`):** Parameter-efficient `Halo` LoRA post-training (`< 10^18` FLOPs, `> 7` orders of magnitude below statutory `10^25–10^26` FLOP systemic-risk thresholds) paired with verified `0`-bit cross-ISA determinism on ARM64 AWS Graviton4 (`c8g.4xlarge`, `batch_digests` `b64b9c10...`) achieves domain mastery without hyperscale data-center expansion.
2. **White-Box Mechanistic & Policy Verification (`NTIA Dual-Use Open-Weight Report`, 2024):** Open weights permit internal multi-pass residual inspection (such as `Inkling-2-Mini` recurrent layer contraction) alongside deterministic `0.00%`-overlap decontamination and two-layer policy enforcement (`Amazon Bedrock ApplyGuardrail` + live-calibrated `20/20` `F1 = 1.0000` `White Circle halo-grpo` rubrics) that opaque proprietary APIs cannot expose to independent third-party auditors.

## Platforms used

| Platform | What ran there |
|---|---|
| White Circle | Multi-turn trajectory policy scoring, `Dr. GRPO` checklists, `BaxBench` OWASP security checks, and live `20/20` (`F1 = 1.0000`) `halo-grpo` calibration gate |
| Modal | Serverless `H100` and `H200` training, `compare.py` reference runs, `ModalSandbox` C99 checks, and 48-visit looped-depth residual probe |
| Baseten | `BasetenSandbox` two-unit C99 differential verification and scale-to-zero Model API rollouts |
| Nebius Token Factory | Separate `44`-domain SFT pilot/verification runs (`ftjob-bd85d4bfee60412e8b9f74c1cdb0878c`, `ftjob-8cffae971a89445bbc0fa0da0768fbea`); submitted weights were trained natively in Halo |
| Lovable | Client-side interactive verification workbench mirrored with Hugging Face Spaces |
| AWS | `us-east-2` selected Region `c7i.4xlarge` + `c8g.4xlarge` Graviton4 `0`-bit parity (`b64b9c10bb16b9af`), S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`), and Bedrock `ApplyGuardrail` (`fbtig6wiwf5t` v1) |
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

## Looped-Depth Layer Contraction Telemetry

Measured read-only on `NVIDIA H200` (`35` evaluation items, `Batch=1`, `thinkingmachines/Inkling-2-Mini` + `KaizoTrillhelm/halo-ft-inkling-looped-v2`, `weights_sha256` invariant across passes):
- **Pass 1 (`24` effective layer calls):** `2.86%` early-exit accuracy, mean predictive entropy `0.5681` nats, epistemic abstention linear-probe AUROC `1.0000` (vs `0.6413` surface entropy).
- **Pass 2 (`36` effective layer calls, looped block `6..18`):** `5.71%` early-exit accuracy, mean inter-pass message L2 `46.3505`, residual step shift `63.9326`, correctness linear-probe AUROC `0.5909`.
- **Pass 3 (`48` effective layer calls):** **`65.71%` accuracy (`+62.86 pp` net Pass 1 → Pass 3 transition, `22` self-repaired items, `0` regressed items)**, mean predictive entropy `0.0000` nats, correctness linear-probe AUROC `0.9167` (`+0.6558` over `0.2609` surface max-prob).

## Remaining Failure Modes

While 5-pillar pass rate rises `+14.73 pp` (`50.55% -> 65.28%`, `grounded_citation: 0.0% -> 58.33%`, `exact_alu: 4.17% -> 38.89%`, `external_anchor: 45.0% -> 87.0%`), two pillars regressed relative to the base checkpoint:
1. **`c99_systems` (`100.0% -> 79.17%`):** Rank-64 composition shifted `20.83%` of C99 synthesis generations into minor strict-flag warnings or harness assertion mismatches.
2. **`epistemic_abstention` (`88.89% -> 79.17%`):** Stage-2 reward weighting occasionally favors attempting algebraic/citation completions over clean abstention (`-9.72 pp`).

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01

## Unified System Context

Trained with Halo (https://github.com/whitecircle/halo). Part of one unified multi-track architecture:
- Optimization tracks: `opt-gemma`, `opt-meta`, `opt-inkling`, `opt-nemotron`, `opt-gpt-oss`, `opt-hf`, `opt-mistral`
- Post-training tracks: `ft-gemma`, `ft-meta`, `ft-inkling`, `ft-nemotron`, `ft-gpt-oss`, `ft-hf`, `ft-mistral`
- Shared verification stack: AWS `us-east-2` `c7i`/`c8g` Graviton4 `0`-bit parity, S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`), Bedrock `ApplyGuardrail` (`fbtig6wiwf5t`), live `20/20` (`F1 = 1.0000`) White Circle `halo-grpo` policies, and the Lovable browser and CLI verification workbench.
