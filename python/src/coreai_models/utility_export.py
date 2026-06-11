# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export utility models through their standalone recipes."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from coreai_models.model_registry import lookup_utility_model
from coreai_models.model_sources import resolve_model_source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coreai.utility.export",
        description="Export a utility model with its standalone models/<name>/export.py recipe.",
    )
    parser.add_argument("model", help="Utility short-name, HuggingFace ID, or local path")
    parser.add_argument(
        "--model-source",
        choices=["huggingface", "modelscope"],
        default="huggingface",
    )
    parser.add_argument("--model-cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        help="Arguments passed through to the standalone export.py recipe.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    utility = lookup_utility_model(args.model)
    if utility is None:
        raise SystemExit(
            f"Error: '{args.model}' is not a registered utility short-name. "
            "Run `uv run coreai.model.registry --list-models --type utility` to see options."
        )

    try:
        model_reference = resolve_model_source(
            utility.hf_id,
            source=args.model_source,
            cache_dir=args.model_cache_dir,
            local_files_only=args.local_files_only,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    command = [
        "uv",
        "run",
        utility.export_script,
        "--model",
        str(model_reference),
    ]
    if args.output_dir:
        command.extend(["--output-dir", args.output_dir])
    if args.dtype:
        command.extend(["--dtype", args.dtype])
    if args.overwrite:
        command.append("--overwrite")
    if args.dynamic:
        command.append("--dynamic")
    if args.extra_args:
        command.extend(args.extra_args)

    print(" ".join(command), flush=True)
    return subprocess.call(command, cwd=Path(__file__).resolve().parents[3])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
