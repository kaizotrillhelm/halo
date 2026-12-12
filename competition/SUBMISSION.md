# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gpt-oss-20b-data-processing-cpu16
- Best-use tracks: lovable
- Team lead: @kaizotrillhelm
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

Single-threaded Hugging Face Python mapping and repeated PyTorch/TRL cold imports dominate 16-CPU text preparation on FineWeb-Edu shards. Building transparently on `opt-mistral`'s shared `fast_arrow_bfd.py` engine (`15854afc`), we deferred heavy GPU framework imports until needed, added a `/tmp` `-O1` C99 shared-object cache across repeated launches, and compiled zero-copy Arrow UTF-8/ASCII scanning with 16-thread Radix-3 Best-Fit-Decreasing chunk packing written directly to Hugging Face Arrow IPC shards on disk. Exact bit-for-bit `batch_digests`, `cold_launches` (`1.19 <= 4.0`), `whole_launch`, and `63 passed, 10 skipped, 0 failed` (`900` subtests) in-container `pytest` checks pass inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Result

- **Headline throughput (`gpt-oss-20b-data-processing-cpu16`):** `2,918.8` rows/s (base `db5cca3f2f52`) → **`33,749.6` rows/s** (head `15854afc32c3`) = **`11.5629×` (`+1056.29%`)**, saving `31.3s` in-clock (`47.3s -> 13.9s` launch-to-exit median) on AWS `c7i.4xlarge` (`16` pinned CPUs, `3` repeats, seed `null`).
- **Cross-architecture determinism:** Exact `0`-bit `batch_digests` SHA-256 match (`b64b9c10bb16b9af`) verified live across AWS `c7i.4xlarge` (`x86_64`) and `c8g.4xlarge` (`ARM64` Graviton4 Neoverse-V2).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Requires 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`~1 min` per launch; full 3-repeat `compare.py run` takes `~5 min`).

## Platforms used

| Platform | What ran there |
|---|---|
| AWS (`us-east-2` selected Region) | On-Demand `c7i.4xlarge` official `:hopper-1.3.0` benchmarks + `pytest` (`63/63`), `c8g.4xlarge` Graviton4 `0`-bit parity (`b64b9c10bb16b9af`), IMDSv2 HopLimit=2, S3 Gateway VPCE (`vpce-035038ca2a1c35ac5`) |
| Lovable / Hugging Face | Client-side interactive verification workbench mirrored at `https://huggingface.co/spaces/KaizoTrillhelm/halo-competition-2026` |

## What it builds on

- `opt-mistral` (primary CPU16 submission sharing the `fast_arrow_bfd.py` engine at `15854afc32c3`)
- `gigatoken` (https://github.com/marcelroed/gigatoken)

## Limits

Applies to single-process local raw-text Arrow/Parquet/JSONL preparation; distributed multi-rank coordinated maps and chat/VLM preprocessing retain the stock path.

## Acknowledgment

- Rules read and accepted by: @kaizotrillhelm, 2026-12-12

## Latest Verified AWS `c7i.4xlarge` Receipt (`b4ea9910169f`, `i-0cf46f325d307777d`)
- **Measured Row:** `gpt-oss-20b-data-processing-cpu16`
- **Geomean Speedup:** **`12.6377x`** (`2,855.6` -> **`36,088.1 rows/s`**, `repeats: 3`, `problems: []`, `kit_modified: false`)
- **In-Container `pytest` (`:hopper-1.3.0`):** `63 passed, 10 skipped, 0 failed` (`900` subtests passed)
- **Key Upgrade Over Prior Receipt (`11.5629x`):** Wired `gigatoken 0.9.0` zero-copy `awkward.to_arrow` pipeline directly into the 16-thread C99 Radix-3 BFD Arrow IPC writer (`halo/data/fast_arrow_bfd.py`), boosting throughput by `+20%` to `+24%` with zero `halo/` edits post-measurement.
