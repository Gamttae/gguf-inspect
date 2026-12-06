"""Command-line interface for gguf-inspect."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

from . import __version__
from .diff import diff_models
from .errors import GgufError
from .reader import read_file
from .render import (
    InspectOptions,
    diff_json,
    inspect_json,
    render_diff,
    render_inspect,
)
from .summary import summarize

COMMANDS = ("inspect", "diff")

EPILOG = """examples:
  gguf-inspect model.Q4_K_M.gguf
  gguf-inspect model.gguf --tensors --tensor-filter 'blk.0.*'
  gguf-inspect model.gguf --kv --kv-filter tokenizer
  gguf-inspect model.gguf --check-template          # CI gate for chat templates
  gguf-inspect model.gguf --json > model.json
  gguf-inspect diff a.Q4_K_M.gguf b.Q8_0.gguf

exit codes for inspect:
  0  report produced
  1  --check-template: tokenizer.chat_template is missing or empty
  2  unreadable/invalid GGUF file, bad arguments, or --check-template found an unbalanced template
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gguf-inspect",
        description=(
            "Inspect and diff GGUF v2/v3 model files without loading weights: header, metadata, "
            "chat template and per-tensor quantization breakdown."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="{inspect,diff}")

    inspect_parser = subparsers.add_parser(
        "inspect", help="print a model/quantization summary (default command)"
    )
    inspect_parser.add_argument("path", help="path to a .gguf file")
    inspect_parser.add_argument("--kv", action="store_true", help="list metadata key/value pairs")
    inspect_parser.add_argument(
        "--kv-filter",
        metavar="PREFIX",
        help="only show metadata keys with this prefix (or an fnmatch pattern); implies --kv",
    )
    inspect_parser.add_argument(
        "--full-arrays",
        action="store_true",
        help="print long metadata arrays (tokenizer tokens, merges, ...) in full",
    )
    inspect_parser.add_argument("--tensors", action="store_true", help="list every tensor")
    inspect_parser.add_argument(
        "--tensor-filter",
        metavar="PATTERN",
        help="only show tensor names containing PATTERN or matching an fnmatch pattern",
    )
    inspect_parser.add_argument(
        "--limit",
        type=int,
        default=40,
        metavar="N",
        help="maximum rows in the tensor listing; 0 lists all (default: 40)",
    )
    inspect_parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    inspect_parser.add_argument(
        "--check-template",
        action="store_true",
        help="exit 1 when the chat template is missing/empty, 2 when it looks unbalanced",
    )

    diff_parser = subparsers.add_parser(
        "diff", help="compare two GGUF files (metadata, quantization, tensors)"
    )
    diff_parser.add_argument("before", help="baseline .gguf file")
    diff_parser.add_argument("after", help="new .gguf file")
    diff_parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    return parser


def _print_error(message: str) -> None:
    sys.stderr.write(f"gguf-inspect: error: {message}\n")


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        gguf = read_file(args.path)
    except GgufError as exc:
        _print_error(str(exc))
        return 2
    summary = summarize(gguf)
    options = InspectOptions(
        show_kv=args.kv or args.kv_filter is not None,
        kv_filter=args.kv_filter,
        full_arrays=args.full_arrays,
        show_tensors=args.tensors or args.tensor_filter is not None,
        tensor_filter=args.tensor_filter,
        limit=args.limit,
    )
    if args.json:
        payload = inspect_json(gguf, summary, options, version=__version__)
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(render_inspect(gguf, summary, options) + "\n")

    if args.check_template:
        template = summary.chat_template
        if not template.present or template.status == "empty":
            _print_error(
                f"--check-template: tokenizer.chat_template is missing or empty in {args.path}"
            )
            return 1
        if template.status != "ok":
            _print_error(
                f"--check-template: tokenizer.chat_template looks unbalanced ({template.detail})"
            )
            return 2
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    try:
        before = read_file(args.before)
        after = read_file(args.after)
    except GgufError as exc:
        _print_error(str(exc))
        return 2
    diff = diff_models(before, after)
    if args.json:
        sys.stdout.write(
            json.dumps(diff_json(diff, version=__version__), indent=2, ensure_ascii=False) + "\n"
        )
    else:
        sys.stdout.write(render_diff(diff) + "\n")
    return 0


def _normalized_argv(argv: List[str]) -> List[str]:
    """Treat ``gguf-inspect model.gguf`` as ``gguf-inspect inspect model.gguf``."""
    if not argv:
        return argv
    first = argv[0]
    if first in COMMANDS or first in ("-h", "--help", "--version"):
        return argv
    if first.startswith("-"):
        return argv
    return ["inspect"] + argv


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_normalized_argv(argv))
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "diff":
        return _cmd_diff(args)
    parser.print_help(sys.stderr)
    return 2
