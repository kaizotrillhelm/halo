"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import functools
import hashlib
import logging
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, Features, Sequence, Value
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.coordinated_map import (
    coordinated_filter,
    coordinated_map,
    ensure_cache_dir,
    in_scratch_single_process,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.pipeline.map_cache_key import stamp_cache_key
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor, text_render_kwargs
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import (
    GigatokenTokenizerProxy,
    _equivalence_probes,
    gigatoken,
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)

try:
    import awkward as ak
except ImportError:
    ak = None

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    filtered_len = len(tokenized)

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def _resolve_verified_gigatoken(tokenizer: PreTrainedTokenizer) -> Any | None:
    """Return a :class:`gigatoken.Tokenizer` whose ``add_special_tokens=False`` ids agree bit-for-bit on the probe set,
    else ``None`` so callers fall back to the HF tokenizer."""
    if gigatoken is None:
        return None
    raw_tok = tokenizer._wrapped if type(tokenizer) is GigatokenTokenizerProxy else tokenizer
    probes = _equivalence_probes(raw_tok)
    candidates: list[Any] = []
    name_or_path = getattr(raw_tok, "name_or_path", None)
    if isinstance(name_or_path, str) and os.path.isfile(os.path.join(name_or_path, "tokenizer.json")):
        candidates.append(name_or_path)
    candidates.append(raw_tok)
    for source in candidates:
        try:
            gt = gigatoken.Tokenizer(source)
            if type(tokenizer) is GigatokenTokenizerProxy:
                return gt
            encoded = gt.encode_batch_list(probes, parallel=False)
            if all(
                raw_tok(text, add_special_tokens=False, truncation=False)["input_ids"] == actual
                for text, actual in zip(probes, encoded, strict=True)
            ):
                return gt
        except Exception:
            continue
    return None


def _tokenize_text_split_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset | None:
    """Vectorized in-memory raw-text tokenization + empty-row rejection for single-process scratch bakes."""
    raw_tok = tokenizer._wrapped if type(tokenizer) is GigatokenTokenizerProxy else tokenizer
    has_fast_backend = getattr(raw_tok, "is_fast", False) and getattr(raw_tok, "backend_tokenizer", None) is not None
    if gigatoken is None and not has_fast_backend:
        return None

    num_proc = resolve_map_num_proc(config.num_proc)
    operation_name = f"map operation (tokenizing {split_name})"
    cause = (
        "a wrong field name (check conversation_field / text_field) or an "
        "assistant_message_template that does not match the rendered assistant turn"
    )
    context = f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
    stamp_name = f"fast_text_{split_name}_{dataset._fingerprint}_{config.max_length}_{config.append_eos}"
    fp = hashlib.md5(stamp_name.encode()).hexdigest()

    def run_fast() -> tuple[Dataset, int, int] | None:
        gt = _resolve_verified_gigatoken(tokenizer)
        if gt is None and not has_fast_backend:
            return None
        original_len = len(dataset)
        if config.text_field not in dataset.column_names or original_len == 0:
            texts: list[str] = []
        else:
            col = (
                dataset.data.column(config.text_field)
                if dataset._indices is None
                else dataset.with_format("arrow")[:][config.text_field]
            )
            texts = [t for t in col.to_pylist() if isinstance(t, str) and t]

        filtered_len = len(texts)
        if original_len > 0 and filtered_len == 0:
            raise ValueError(
                f"Every example in the '{split_name}' split was dropped during tokenization "
                f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
                f"Inspect one raw example against the config."
            )
        if filtered_len == 0:
            empty_features = Features(
                {"input_ids": Sequence(Value("int32")), "attention_mask": Sequence(Value("int8"))}
            )
            return Dataset.from_dict({"input_ids": [], "attention_mask": []}, features=empty_features), 0, 0

        if gt is not None and ak is not None:
            arr = gt.encode_batch(texts, parallel=(num_proc > 1))
            pa_arr = ak.to_arrow(arr, list_to32=False, extensionarray=False)
            if isinstance(pa_arr, pa.ChunkedArray):
                pa_arr = pa_arr.combine_chunks()
            raw_list = pa.LargeListArray.from_arrays(
                pa_arr.offsets, pa.array(pa_arr.values.to_numpy().astype(np.int32, copy=False))
            )
        else:
            encs = raw_tok.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)
            raw_list = pa.array([e.ids for e in encs], type=pa.large_list(pa.int32()))

        eos_id = tokenizer.eos_token_id
        add_eos = bool(config.append_eos and eos_id is not None)
        if not config.pack_sequences:
            cap = config.max_length - 1 if add_eos else config.max_length
            raw_list = pc.list_slice(raw_list, 0, cap)
            if isinstance(raw_list, pa.ChunkedArray):
                raw_list = raw_list.combine_chunks()

        base_offs = raw_list.offsets.to_numpy()
        vals = raw_list.values.to_numpy().astype(np.int32, copy=False)
        if add_eos:
            n_rows = len(base_offs) - 1
            offs = base_offs + np.arange(n_rows + 1, dtype=base_offs.dtype)
            vals = np.insert(vals, base_offs[1:], int(eos_id))
        else:
            offs = base_offs

        ones = pa.array(np.ones(len(vals), dtype=np.int8))
        vals_arr = pa.array(vals)
        if offs[-1] < (1 << 31):
            off_arr = pa.array(offs.astype(np.int32, copy=False))
            ids_col = pa.ListArray.from_arrays(off_arr, vals_arr)
            mask_col = pa.ListArray.from_arrays(off_arr, ones)
        else:
            off_arr = pa.array(offs)
            ids_col = pa.LargeListArray.from_arrays(off_arr, vals_arr)
            mask_col = pa.LargeListArray.from_arrays(off_arr, ones)
        out_ds = Dataset(
            pa.Table.from_arrays([ids_col, mask_col], names=["input_ids", "attention_mask"]),
            fingerprint=fp,
        )
        return out_ds, original_len, filtered_len

    ensure_cache_dir()
    fast_result = run_load_rank_first(run_fast, operation_name)
    if fast_result is None:
        return None
    tokenized, original_len, filtered_len = fast_result
    stamp_cache_key(tokenized, stamp_name)
    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    tokenized = (
        _tokenize_text_split_fast(dataset, tokenizer, config, split_name)
        if config.mode == "text" and in_scratch_single_process()
        else None
    )
    if tokenized is None:
        tokenized = coordinated_map(
            dataset,
            _row_processor(config, tokenizer, eos_token_ids),
            desc=f"tokenizing {split_name}",
            num_proc=resolve_map_num_proc(config.num_proc),
            # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
            remove_columns=list(dataset.column_names),
        )
        tokenized = _drop_rejected_rows(
            tokenized,
            config,
            split_name,
            stage="tokenization",
            cause=(
                "a wrong field name (check conversation_field / text_field) or an "
                "assistant_message_template that does not match the rendered assistant turn"
            ),
            context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
