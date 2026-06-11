# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Model source selection helpers for export workflows."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import huggingface_hub

ModelSource = Literal["huggingface", "modelscope"]

DEFAULT_MODEL_SOURCE: ModelSource = "huggingface"


def source_from_environment(default: ModelSource = DEFAULT_MODEL_SOURCE) -> ModelSource:
    raw_source = os.environ.get("COREAI_MODELS_DOWNLOAD_SOURCE", default).strip().lower()
    if raw_source in {"hf", "huggingface", "hugging-face"}:
        return "huggingface"
    if raw_source in {"modelscope", "model-scope", "ms"}:
        return "modelscope"
    raise ValueError(
        "COREAI_MODELS_DOWNLOAD_SOURCE must be 'huggingface' or 'modelscope' "
        f"(got {raw_source!r})"
    )


def local_files_only_from_environment(default: bool = False) -> bool:
    raw_value = os.environ.get("COREAI_MODELS_LOCAL_FILES_ONLY")
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def resolve_model_source(
    model_id: str,
    *,
    source: ModelSource | None = None,
    cache_dir: str | None = None,
    local_files_only: bool | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    """Return a local directory for a model from the selected source."""

    model_path = Path(model_id).expanduser()
    if model_path.exists():
        return model_path

    selected_source = source or source_from_environment()
    offline = (
        local_files_only
        if local_files_only is not None
        else local_files_only_from_environment(default=False)
    )

    if selected_source == "huggingface":
        return Path(
            huggingface_hub.snapshot_download(
                model_id,
                allow_patterns=allow_patterns,
                cache_dir=cache_dir,
                local_files_only=offline,
            )
        )
    if selected_source == "modelscope":
        return _download_from_modelscope(
            model_id,
            cache_dir=cache_dir,
            local_files_only=offline,
            allow_patterns=allow_patterns,
        )

    raise ValueError(f"Unsupported model source: {selected_source}")


def _download_from_modelscope(
    model_id: str,
    *,
    cache_dir: str | None,
    local_files_only: bool,
    allow_patterns: list[str] | None,
) -> Path:
    try:
        from modelscope.hub.snapshot_download import snapshot_download as modelscope_download
    except ModuleNotFoundError:
        try:
            from modelscope import snapshot_download as modelscope_download
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "ModelScope support requires the 'modelscope' Python package. "
                "Install it with: uv pip install modelscope"
            ) from exc

    kwargs: dict[str, object] = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if local_files_only:
        kwargs["local_files_only"] = True
    if allow_patterns:
        kwargs["allow_file_pattern"] = allow_patterns

    try:
        return Path(str(modelscope_download(model_id, **kwargs)))
    except TypeError:
        # Older ModelScope releases have accepted fewer keyword arguments.
        kwargs.pop("allow_file_pattern", None)
        try:
            return Path(str(modelscope_download(model_id, **kwargs)))
        except TypeError:
            kwargs.pop("local_files_only", None)
            return Path(str(modelscope_download(model_id, **kwargs)))
