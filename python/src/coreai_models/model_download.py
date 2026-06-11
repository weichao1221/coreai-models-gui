# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Download or check model files for the GUI and command-line users."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

from coreai_models.model_registry import (
    lookup_utility_model,
    try_lookup_preset,
    try_lookup_preset_by_hf_id,
)
from coreai_models.model_sources import resolve_model_source


@dataclass
class DownloadResult:
    model: str
    resolved_model_id: str
    source: str
    path: str
    local_files_only: bool


def _resolve_model_id(model: str, model_type: str | None, platform: str | None) -> str:
    if "/" in model:
        preset = try_lookup_preset_by_hf_id(model, model_type=model_type, variant=platform)
        return preset.hf_id if preset else model

    search_types = [model_type] if model_type else ["llm", "diffusion", "utility"]
    for candidate_type in search_types:
        if candidate_type == "utility":
            utility = lookup_utility_model(model)
            if utility is not None:
                return utility.hf_id
            continue
        preset = try_lookup_preset(model, model_type=candidate_type, variant=platform)
        if preset is not None:
            return preset.hf_id
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coreai.model.download",
        description="Download or check model files from HuggingFace or ModelScope.",
    )
    parser.add_argument("model", help="Registry short-name, HuggingFace ID, or local path")
    parser.add_argument("--type", choices=["llm", "diffusion", "utility"], default=None)
    parser.add_argument("--platform", choices=["macOS", "iOS"], default=None)
    parser.add_argument("--source", choices=["huggingface", "modelscope"], default="huggingface")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print machine-readable output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_id = _resolve_model_id(args.model, args.type, args.platform)
    try:
        path = resolve_model_source(
            model_id,
            source=args.source,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    result = DownloadResult(
        model=args.model,
        resolved_model_id=model_id,
        source=args.source,
        path=str(path),
        local_files_only=args.local_files_only,
    )
    if args.json:
        print(json.dumps({"ok": True, **asdict(result)}, indent=2))
    else:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
