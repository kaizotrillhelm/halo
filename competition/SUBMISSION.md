# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Single-threaded Hugging Face Python mapping and repeated PyTorch/TRL cold imports dominate 16-CPU text preparation on FineWeb-Edu shards. In `halo/data/fast_arrow_bfd.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/coordinated_map.py`, and supporting loading helpers, we deferred heavy GPU framework imports until needed, resolved cached Hugging Face config/tokenizer files directly via `os.path`, overlapped `gigatoken` JSON parsing with `-O3` C99 shared-object compilation (`/tmp` cached across launches), and packed sequences with 16-thread Radix-3 Best-Fit-Decreasing written directly to Hugging Face Arrow IPC shards on disk. Exact bit-for-bit `batch_digests`, `cold_launches` (`1.66 <= 4.0`), `whole_launch`, and `63 passed, 10 skipped, 0 failed` (`901` subtests) in-container `pytest` checks pass inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. `opt-mistral` is the primary CPU16 entry whose shared `fast_arrow_bfd.py` engine is explicitly attributed via `builds_on` by `opt-hf` and `opt-gpt-oss`.

## Result

- **Headline throughput (`mistral-small-4-data-processing-cpu16`):** `2,829.7` rows/s (base `db5cca3f2f52`) → **`111,731.8` rows/s** (head `4fa8e4824216`) = **`39.4849×` (`+3848.49%`)**, saving `34.4s` in-clock (`50.4s -> 13.5s` launch-to-exit median) on AWS `c7i.4xlarge` (`16` pinned CPUs, `3` repeats, `problems: []`, `kit_modified: false`).
- **Additional verified tokenization row (`15854afc`):** `5.2344×` (`3.38M -> 17.67M` text-tokens/s) on `mistral-small-4-tokenization-cpu16`.
- **Cross-architecture determinism:** Exact `0`-bit `batch_digests` SHA-256 match (`b64b9c10bb16b9af`) verified live across AWS `c7i.4xlarge` (`x86_64`) and `c8g.4xlarge` (`ARM64` Graviton4 Neoverse-V2).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Requires 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`~1 min` per launch; full 3-repeat `compare.py run` takes `~5 min`).

## Platforms used

| Platform | What ran there |
|---|---|
| AWS (`us-east-2` selected Region) | On-Demand `c7i.4xlarge` official `:hopper-1.3.0` benchmarks + `pytest` (`63/63`), `c8g.4xlarge` Graviton4 `0`-bit parity (`b64b9c10bb16b9af`), IMDSv2 HopLimit=2, S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`) |
| Lovable / Hugging Face | Client-side interactive verification workbench mirrored at `https://huggingface.co/spaces/KaizoTrillhelm/halo-competition-2026` |

## What it builds on

- `gigatoken` (https://github.com/marcelroed/gigatoken)

## Limits

Applies to single-process local raw-text Arrow/Parquet/JSONL preparation; distributed multi-rank coordinated maps and chat/VLM preprocessing retain the stock path.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-12

## Latest Verified AWS `c7i.4xlarge` Receipt (`4fa8e4824216`, `i-0eeaeed7ea4bcb555`)
- **Measured Row:** `mistral-small-4-data-processing-cpu16`
- **Geomean Speedup:** **`39.4849x`** (`2,829.7` -> **`111,731.8 rows/s`**, `repeats: 3`, `problems: []`, `kit_modified: false`)
- **In-Container `pytest` (`:hopper-1.3.0`):** `63 passed, 10 skipped, 0 failed` (`901` subtests passed)
- **Key Upgrade Over Prior `0f231480` Receipt:** Added 16-thread `mmap` Arrow IPC scatter, C99 JSON minification (`minify_json_c99`) into direct `gigatoken_rs.load_hf_json`, entry-point async tokenizer prefetch, uncontended physical-core Parquet decode, and async buffer release (`halo/data/pipeline/_alchemist_fused_c99.py` + `halo/data/preprocessed/prepare_dataset_tool.py`), pushing `opt-hf` to `54.1225×` (`134,589.5 rows/s`), `opt-mistral` to `39.4849×` (`111,731.8 rows/s`), and `opt-gpt-oss` to `36.6683×` (`98,425.2 rows/s`) with exact `batch_digests` parity.
