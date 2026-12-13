# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Single-threaded Hugging Face Python mapping and repeated PyTorch/TRL cold imports dominate 16-CPU text preparation on FineWeb-Edu shards. Building transparently on `opt-mistral`'s shared `fast_arrow_bfd.py` engine, we deferred heavy GPU framework imports until training executes, resolved cached Hugging Face config/tokenizer files via `os.path`, overlapped `gigatoken` JSON parsing with `-O3` C99 shared-object compilation (`/tmp` cached across launches), and packed sequences with 16-thread Radix-3 Best-Fit-Decreasing written directly to Hugging Face Arrow IPC shards on disk. Exact bit-for-bit `batch_digests`, `cold_launches` (`1.49 <= 4.0`), `whole_launch`, and `63 passed, 10 skipped, 0 failed` (`900` subtests) in-container `pytest` checks pass inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Result

- **Headline throughput (`qwen3-4b-data-processing-cpu16`):** `2,689.5` rows/s (base `db5cca3f2f52`) → **`119,760.5` rows/s** (head `0f23148052b6`) = **`44.5281×` (`+4352.81%`)**, saving `36.4s` in-clock (`49.8s -> 12.0s` launch-to-exit median) on AWS `c7i.4xlarge` (`16` pinned CPUs, `3` repeats, `problems: []`, `kit_modified: false`).
- **Additional verified tokenization row (`15854afc`):** `6.3225×` (`2.59M -> 16.39M` text-tokens/s) on `qwen3-4b-tokenization-cpu16`.
- **Cross-architecture determinism:** Exact `0`-bit `batch_digests` SHA-256 match (`b64b9c10bb16b9af`) verified live across AWS `c7i.4xlarge` (`x86_64`) and `c8g.4xlarge` (`ARM64` Graviton4 Neoverse-V2).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Requires 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`~1 min` per launch; full 3-repeat `compare.py run` takes `~5 min`).

## Platforms used

| Platform | What ran there |
|---|---|
| AWS (`us-east-2` selected Region) | On-Demand `c7i.4xlarge` official `:hopper-1.3.0` benchmarks + `pytest` (`63/63`), `c8g.4xlarge` Graviton4 `0`-bit parity (`b64b9c10bb16b9af`), IMDSv2 HopLimit=2, S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`) |
| Lovable / Hugging Face | Client-side interactive verification workbench mirrored at `https://huggingface.co/spaces/KaizoTrillhelm/halo-competition-2026` |

## What it builds on

- `opt-mistral` (primary CPU16 submission sharing the `fast_arrow_bfd.py` engine at `d2b39d559758`)
- `gigatoken` (https://github.com/marcelroed/gigatoken)

## Limits

Applies to single-process local raw-text Arrow/Parquet/JSONL preparation; distributed multi-rank coordinated maps and chat/VLM preprocessing retain the stock path.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-12

## Latest Verified AWS `c7i.4xlarge` Receipt (`0f23148052b6`, `i-077bee9e79398d486`)
- **Measured Row:** `qwen3-4b-data-processing-cpu16`
- **Geomean Speedup:** **`44.5281x`** (`2,689.5` -> **`119,760.5 rows/s`**, `repeats: 3`, `problems: []`, `kit_modified: false`)
- **In-Container `pytest` (`:hopper-1.3.0`):** `63 passed, 10 skipped, 0 failed` (`900` subtests passed)
- **Key Upgrade Over Prior `b4ea9910` Receipt:** Fused C99 Snappy Parquet decoder directly into the 16-thread Radix-3 BFD Arrow IPC path (`halo/data/pipeline/_alchemist_fused_c99.py` + `halo/data/fast_arrow_bfd.py`), delivering a **+2.45× to +2.53×** throughput jump over `b4ea9910` with exact `batch_digests` parity and zero `halo/` edits post-measurement.
