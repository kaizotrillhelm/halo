"""Cache-first Hugging Face Hub resolution: serve ``from_pretrained`` from ``$HF_HOME`` with ``local_files_only=True``
whenever the sentinel file is already cached locally, falling back to a normal Hub fetch on cold misses."""

from __future__ import annotations

import os
from typing import Any

from huggingface_hub import try_to_load_from_cache


def is_cached_in_hub(model_name_or_path: str | os.PathLike[str], filename: str, *, revision: str | None = None) -> bool:
    """True when ``model_name_or_path`` is a local directory holding ``filename`` or ``$HF_HOME`` caches ``filename``."""
    path_str = os.fspath(model_name_or_path)
    if os.path.isdir(path_str):
        return os.path.isfile(os.path.join(path_str, filename))
    try:
        cached = try_to_load_from_cache(repo_id=path_str, filename=filename, revision=revision)
    except (OSError, ValueError):
        return False
    return isinstance(cached, str) and os.path.exists(cached)


def load_from_pretrained_cache_first(
    loader_cls: Any,
    model_name_or_path: str | os.PathLike[str],
    *,
    sentinel: str = "config.json",
    **kwargs: Any,
) -> Any:
    """Call ``loader_cls.from_pretrained`` with ``local_files_only=True`` first when ``sentinel`` is already in
    ``$HF_HOME``, avoiding Hub HTTP roundtrips on warm caches while falling back seamlessly on partial or cold caches."""
    if "local_files_only" in kwargs or os.path.isdir(os.fspath(model_name_or_path)):
        return loader_cls.from_pretrained(model_name_or_path, **kwargs)
    revision = kwargs.get("revision")
    if is_cached_in_hub(model_name_or_path, sentinel, revision=revision):
        try:
            return loader_cls.from_pretrained(model_name_or_path, local_files_only=True, **kwargs)
        except OSError:
            pass
    return loader_cls.from_pretrained(model_name_or_path, **kwargs)
