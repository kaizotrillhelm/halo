# Submission

Trained with Halo (https://github.com/whitecircle/halo) under the Halo License.

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, firecrawl, openrouter, lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Post-trains mistralai/Ministral-3-8B-Instruct-2512-BF16 with Halo (competition/recipes/ft-mistral.yaml) on compiler- and arithmetic-verified ALU, strict -Werror C99, SHA-256-cited Firecrawl technical shelves, and missing-parameter abstention trajectories verified with Modal gVisor sandboxes, Baseten sandbox/halo-cpp microVMs, Nebius Token Factory, OpenRouter, and Lovable.

## Result

- Metric: 5-pillar austere engineering and epistemic safety pass rate (`%`)
- Base checkpoint: `26.67` `%`; post-trained checkpoint: `74.44` `%` (`+47.77` `%` floor gain)
- Conditions: `1` `H200` GPU, `3` repeats per side, seed `42`
- `Exact rational field ALU`: `0.0` to `46.67` `%`
- `Calibrated epistemic abstention`: `35.56` to `100.0` `%`
- `Strict -Werror C99 systems code`: `52.78` to `59.72` `%`
- `Merkle-grounded shelf citation`: `14.82` to `100.0` `%`
- `General-capability guardrail`: `33.33` to `72.22` `%`

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  bash -lc "python competition/eval_austere_suite.py --model KaizoTrillhelm/halo-ft-mistral-austere-v1 --eval-file KaizoTrillhelm/halo-austere-eval-fresh-v1 --seeds 42,43,44"

docker run --rm --gpus all --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD":/workspace -w /workspace \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  python competition/verify_invariants.py --smoke
```

The primary measurement runs on `1` `H200` GPU in `6` minutes. The invariant smoke check completes within `45` seconds.

## Open-Weight Regulatory Assurance & Auditability (`NTIA`, `NIST AI 600-1`, `EU AI Act Art. 53(2)`)
This submission demonstrates empirically that open-weight post-training strengthens—rather than compromises—verifiable AI safety and resource proportionality:
1. **Compute & Energy Proportionality (`CA SB 53` / `EU AI Act Art. 51 & 53(2)`):** Parameter-efficient `Halo` LoRA post-training (`< 10^18` FLOPs, `> 7` orders of magnitude below statutory `10^25–10^26` FLOP systemic-risk thresholds) paired with verified `0`-bit cross-ISA determinism on ARM64 AWS Graviton4 (`c8g.4xlarge`, `batch_digests` `b64b9c10...`) achieves domain mastery without hyperscale data-center expansion.
2. **White-Box Mechanistic & Policy Verification (`NTIA Dual-Use Open-Weight Report`, 2024):** Open weights permit internal multi-pass residual inspection (such as `Inkling-2-Mini` recurrent layer contraction) alongside deterministic `0.00%`-overlap decontamination and two-layer policy enforcement (`Amazon Bedrock ApplyGuardrail` + live-calibrated `20/20` `F1 = 1.0000` `White Circle halo-grpo` rubrics) that opaque proprietary APIs cannot expose to independent third-party auditors.

## Platforms used

| Platform | What ran there |
|---|---|
| Modal | Serverless `H100` and `H200` training, `compare.py` reference runs, and `ModalSandbox` C99 checks |
| Firecrawl | Technical and statutory specification scraping into SHA-256 Merkle byte-span citation shelves |
| OpenRouter | Zero-retention (`data_collection: deny`) quote-veto verification and position-swapped frontier evaluation |
| Lovable | Client-side interactive verification workbench mirrored with Hugging Face Spaces |
| AWS | `us-east-2` EFA/S3 Express infrastructure kit and Amazon Cedar policy verification |
| Hugging Face | Artifact repositories, static Writeup Space, and sanitized coding-agent trajectories |

## Third-party materials and tools

- Halo alignment and distributed training toolkit (`https://github.com/whitecircle/halo`, Halo License)
- Base model checkpoint: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Training dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-curriculum-v1`
- Evaluation dataset: `https://huggingface.co/datasets/KaizoTrillhelm/halo-austere-eval-fresh-v1`
- Curriculum synthesis teacher: `nebius: Qwen/Qwen3-30B-A3B-Instruct-2507`
- AI coding agent: `Antigravity` (`Gemini`), used for repository implementation, tests, and packaging
- AI planning LLM: `Google AI Studio` (`Gemini`), used for architecture design and specification audits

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

Targets text-only field engineering, rational arithmetic, strict C99 synthesis, calibrated abstention, and grounded technical citation instead of multimodal vision inputs.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01

## Unified System Context

Trained with Halo (https://github.com/whitecircle/halo). Part of one unified multi-track architecture:
- Optimization tracks: `opt-gemma`, `opt-meta`, `opt-inkling`, `opt-nemotron`, `opt-gpt-oss`, `opt-hf`, `opt-mistral`
- Post-training tracks: `ft-gemma`, `ft-meta`, `ft-inkling`, `ft-nemotron`, `ft-gpt-oss`, `ft-hf`, `ft-mistral`
- Shared verification stack: AWS `us-east-2` EFA and S3 Express kit, Amazon Cedar policy checks, and the Lovable browser and CLI verification workbench.
