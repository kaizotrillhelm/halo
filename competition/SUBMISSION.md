# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: `none`
- Team lead: `@kaizotrillhelm`
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

In `halo/data/preprocessed/prepare_dataset_tool.py`, single-process `load_input_dataset` reads local `.parquet` inputs directly into memory-mapped PyArrow tables instead of writing intermediate dataset-builder `.arrow` copies and hashing full buffers. In `halo/data/preprocessed/tokenization.py`, single-process scratch `mode=text` tokenization filters empty rows inline, verifies and invokes `gigatoken` batch encoding across the pinned CPUs, appends EOS tokens vectorized in NumPy, and emits `int32` `input_ids` with `int8` `attention_mask` without spawning two `multiprocess.Pool` passes or writing multi-gigabyte scratch Arrow files. In `halo/data/pipeline/coordinated_map.py`, `coordinated_pack` packs 1,000-row `bfd` slices with a flat integer segment tree and `int32` output arrays, halving final `save_to_disk` I/O.

## Result

Throughput rose from 1,745.7 to 15,121.7 rows/s (`8.6620x`, `+766.20%`) over the 100,000-row `HuggingFaceFW/fineweb-edu` (`sample-10BT`) sample on 16 pinned CPUs (AMD Ryzen 9 5900XT 16-Core, 0 GPUs). Each side ran 3 interleaved cold repeats after 1 discarded warm-up at `max_length: 4096` with `bfd` packing, and `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` all passed.

- `whole sample`: `1745.7 -> 15121.7 rows/s` (`75.4 -> 25.4 s` whole launch, `50.7 s` saved in clock)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Runs on 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in 1 minute (0 GPUs).

## What it builds on

- gigatoken (`https://github.com/marcelroed/gigatoken`)

## Limits

Applies to single-process raw-text scratch bakes (`mode=text`) and `bfd` packing; multi-rank coordinated caches, `bfd_split` or `wrapped` strategies, chat-templated SFT, and VLM bakes keep the stock path.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kaizotrillhelm, 2026-12-01
