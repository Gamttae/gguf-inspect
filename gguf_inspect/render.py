"""Text and JSON rendering for ``inspect`` and ``diff``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .reader import KV, GgufFile
from .summary import (
    ModelSummary,
    kv_prefix_matches,
    summarize_kv_value,
)

TOOL = "gguf-inspect"


def commas(value: int) -> str:
    return f"{value:,}"


def human_count(value: int) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 10_000:
        return f"{value / 1_000:.1f}K"
    return commas(value)


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            if unit == "B":
                return f"{size:.0f} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TiB"


def _table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], aligns: Sequence[str]
) -> List[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def fmt(cells: Sequence[str]) -> str:
        out = []
        for index, cell in enumerate(cells):
            if aligns[index] == "right":
                out.append(cell.rjust(widths[index]))
            else:
                out.append(cell.ljust(widths[index]))
        return "  ".join(out).rstrip()

    lines = [fmt(headers)]
    for row in rows:
        lines.append(fmt(row))
    return lines


@dataclass
class InspectOptions:
    show_kv: bool = False
    kv_filter: Optional[str] = None
    full_arrays: bool = False
    show_tensors: bool = False
    tensor_filter: Optional[str] = None
    limit: int = 40


def _field(lines: List[str], label: str, value: str) -> None:
    lines.append(f"  {label:<19} {value}")


def _render_shards(lines: List[str], summary: ModelSummary) -> None:
    """The Shards table for a merged split GGUF series."""
    if not summary.is_sharded:
        return
    total = summary.shard_total or len(summary.shards)
    present = len(summary.present_shards)
    lines.append("")
    lines.append(f"Shards  ({present} of {total} present)")
    rows: List[Sequence[str]] = []
    for shard in summary.shards:
        name = os.path.basename(shard.path)
        if shard.present:
            rows.append(
                [
                    str(shard.index),
                    name,
                    human_bytes(shard.size),
                    commas(shard.tensor_count),
                    commas(shard.parameters),
                ]
            )
        else:
            rows.append([str(shard.index), name, "(missing)", "-", "-"])
    rows.append(
        [
            "",
            "total",
            human_bytes(summary.file_size),
            commas(summary.tensor_count),
            commas(summary.parameters),
        ]
    )
    lines.extend(
        _table(
            ["#", "file", "size", "tensors", "parameters"],
            rows,
            ["right", "left", "right", "right", "right"],
        )
    )
    missing = summary.missing_shards
    if missing:
        listed = ", ".join(str(index) for index in missing)
        lines.append(f"  ! shard(s) {listed} missing; totals cover the present shards only")


def _head_value(head: Any, head_kv: Any) -> str:
    if head is None and head_kv is None:
        return ""
    if isinstance(head, int) and isinstance(head_kv, int):
        suffix = "" if head_kv == head else f" (kv {head_kv})"
        return f"{head}{suffix}"
    if isinstance(head, int):
        return str(head)
    if isinstance(head, tuple):
        return f"{min(head)}..{max(head)} per layer"
    return str(head_kv)


def render_inspect(
    gguf: GgufFile, summary: ModelSummary, options: Optional[InspectOptions] = None
) -> str:
    options = options or InspectOptions()
    lines: List[str] = []
    lines.append(f"{summary.path}  (GGUF v{summary.version})")
    lines.append("")

    lines.append("Model")
    if summary.architecture:
        _field(lines, "architecture", summary.architecture)
    if summary.name:
        _field(lines, "name", summary.name)
    _field(
        lines,
        "parameters",
        f"{commas(summary.parameters)}  (~{human_count(summary.parameters)})",
    )
    if summary.context_length is not None:
        _field(lines, "context length", commas(summary.context_length))
    if summary.embedding_length is not None:
        _field(lines, "embedding length", commas(summary.embedding_length))
    if summary.feed_forward_length is not None:
        _field(lines, "feed-forward", commas(summary.feed_forward_length))
    if summary.block_count is not None:
        _field(lines, "blocks", commas(summary.block_count))
    heads = _head_value(summary.head_count, summary.head_count_kv)
    if heads:
        _field(lines, "attention heads", heads)
    if summary.rope_freq_base is not None:
        _field(lines, "rope freq base", f"{summary.rope_freq_base:g}")
    if summary.vocab_size is not None:
        _field(lines, "vocab size", commas(summary.vocab_size))
    if summary.tokenizer_model:
        _field(lines, "tokenizer", summary.tokenizer_model)
    lines.append("")

    lines.append("File")
    _field(lines, "size", human_bytes(summary.file_size))
    _field(
        lines,
        "tensor payload",
        f"{human_bytes(summary.payload_bytes)} ({summary.tensor_count} tensors)",
    )
    header_line = f"{human_bytes(summary.header_bytes)} ({summary.alignment}-byte alignment)"
    if summary.payload_available < summary.payload_bytes:
        header_line += (
            f"; only {human_bytes(summary.payload_available)} of "
            f"{human_bytes(summary.payload_bytes)} payload bytes present"
        )
    _field(lines, "header + table", header_line)
    _field(lines, "metadata keys", commas(summary.kv_count))
    _render_shards(lines, summary)
    lines.append("")

    lines.append("Quantization")
    if summary.quant_groups:
        total_bytes = sum(group.nbytes for group in summary.quant_groups)
        total_tensors = sum(group.tensors for group in summary.quant_groups)
        rows: List[Sequence[str]] = []
        for group in summary.quant_groups:
            rows.append(
                [
                    group.type_name,
                    commas(group.tensors),
                    commas(group.elements),
                    human_bytes(group.nbytes),
                    f"{group.byte_share * 100.0:.1f}%",
                ]
            )
        rows.append(
            [
                "total",
                commas(total_tensors),
                commas(sum(t.element_count for t in gguf.tensors)),
                human_bytes(total_bytes),
                "100.0%" if total_bytes else "-",
            ]
        )
        lines.extend(
            _table(
                ["type", "tensors", "elements", "bytes", "byte share"],
                rows,
                ["left", "right", "right", "right", "right"],
            )
        )
    if summary.bits_per_weight is not None:
        lines.append(f"  weighted average: {summary.bits_per_weight:.2f} bits per weight")
    if summary.unknown_types:
        lines.append(
            "  ! unknown GGML type(s): {} - byte counts for those tensors are unknown".format(
                ", ".join(summary.unknown_types)
            )
        )
    lines.append("")

    template = summary.chat_template
    lines.append("Chat template")
    if not template.present:
        lines.append(
            "  missing  ({})".format(template.detail or "tokenizer.chat_template is not set")
        )
    elif template.status == "empty":
        lines.append("  empty    (tokenizer.chat_template is set but has no content)")
    else:
        status = "ok" if template.ok else "PROBLEM"
        lines.append(
            "  {}  ({} lines, {} chars){}".format(
                status,
                template.lines,
                commas(template.chars),
                "" if template.ok else " - " + template.detail,
            )
        )
        traits = []
        if template.has_messages:
            traits.append("uses messages")
        else:
            traits.append("no 'messages' variable")
        if template.has_generation_prompt:
            traits.append("add_generation_prompt")
        if template.has_tools:
            traits.append("tools")
        lines.append("  " + ", ".join(traits))
        if template.first_line:
            lines.append(f"  first line: {template.first_line}")

    if summary.warnings:
        lines.append("")
        lines.append("Warnings")
        for warning in summary.warnings:
            lines.append(f"  ! {warning}")

    if options.show_kv:
        filtered = [
            kv
            for kv in gguf.kvs
            if options.kv_filter is None or kv_prefix_matches(options.kv_filter, kv.key)
        ]
        lines.append("")
        title = f"Metadata ({len(filtered)} of {len(gguf.kvs)} keys)"
        if options.kv_filter:
            title += f", filter {options.kv_filter!r}"
        lines.append(title)
        if not filtered:
            lines.append("  (no metadata key matches the filter)")
        else:
            rows = [
                [kv.key, kv.display_type(), summarize_kv_value(kv, options.full_arrays)]
                for kv in filtered
            ]
            lines.extend(_table(["key", "type", "value"], rows, ["left", "left", "left"]))

    if options.show_tensors:
        lines.append("")
        tensors = [
            t
            for t in gguf.tensors
            if options.tensor_filter is None or _match(options.tensor_filter, t.name)
        ]
        title = f"Tensors ({len(tensors)} of {len(gguf.tensors)}, row-major shapes)"
        lines.append(title)
        if not tensors:
            lines.append("  (no tensor matches the filter)")
        else:
            shown = tensors if options.limit <= 0 else tensors[: options.limit]
            rows = []
            for tensor in shown:
                size = human_bytes(tensor.nbytes) if tensor.nbytes is not None else "?"
                rows.append(
                    [
                        tensor.name,
                        "[" + ", ".join(commas(d) for d in tensor.shape) + "]",
                        tensor.type_name,
                        commas(tensor.element_count),
                        size,
                    ]
                )
            lines.extend(
                _table(
                    ["name", "shape", "type", "elements", "bytes"],
                    rows,
                    ["left", "left", "left", "right", "right"],
                )
            )
            if options.limit > 0 and len(tensors) > options.limit:
                lines.append(
                    f"  ... {len(tensors) - options.limit} more tensor(s); "
                    "use --limit 0 to list all"
                )
    return "\n".join(lines)


def _match(pattern: str, name: str) -> bool:
    import fnmatch

    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatchcase(name, pattern)
    return pattern in name


def kv_to_json(kv: KV, full_arrays: bool = False) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"key": kv.key, "type": kv.type_name}
    if kv.type_id == 9:
        entry["element_type"] = kv.elem_type_name
        entry["count"] = kv.count
        if full_arrays or (kv.count is not None and kv.count <= 32):
            entry["value"] = list(kv.value)
        else:
            entry["value"] = None
            entry["preview"] = list(kv.value[:8])
    else:
        entry["value"] = kv.value
    return entry


def tensor_to_json(tensor) -> Dict[str, Any]:
    return {
        "name": tensor.name,
        "type": tensor.type_name,
        "type_id": tensor.type_id,
        "dims": list(tensor.dims),
        "shape": list(tensor.shape),
        "elements": tensor.element_count,
        "bytes": tensor.nbytes,
        "offset": tensor.offset,
    }


def summary_to_json(summary: ModelSummary) -> Dict[str, Any]:
    return {
        "architecture": summary.architecture,
        "name": summary.name,
        "parameters": summary.parameters,
        "context_length": summary.context_length,
        "embedding_length": summary.embedding_length,
        "feed_forward_length": summary.feed_forward_length,
        "block_count": summary.block_count,
        "head_count": summary.head_count,
        "head_count_kv": summary.head_count_kv,
        "rope_freq_base": summary.rope_freq_base,
        "vocab_size": summary.vocab_size,
        "tokenizer_model": summary.tokenizer_model,
        "bits_per_weight": summary.bits_per_weight,
    }


def template_to_json(template) -> Dict[str, Any]:
    return {
        "present": template.present,
        "status": template.status,
        "ok": template.ok,
        "chars": template.chars,
        "lines": template.lines,
        "first_line": template.first_line,
        "detail": template.detail,
        "uses_messages": template.has_messages,
        "uses_add_generation_prompt": template.has_generation_prompt,
        "uses_tools": template.has_tools,
        "expression_open": template.expression_open,
        "expression_close": template.expression_close,
        "statement_open": template.statement_open,
        "statement_close": template.statement_close,
    }


def shards_to_json(summary: ModelSummary) -> Optional[Dict[str, Any]]:
    if not summary.is_sharded:
        return None
    return {
        "total": summary.shard_total,
        "present": len(summary.present_shards),
        "missing": summary.missing_shards,
        "files": [
            {
                "index": shard.index,
                "path": shard.path,
                "present": shard.present,
                "size": shard.size,
                "tensors": shard.tensor_count,
                "parameters": shard.parameters,
                "payload_bytes": shard.payload_bytes,
                "payload_available": shard.payload_available,
            }
            for shard in summary.shards
        ],
    }


def inspect_json(
    gguf: GgufFile,
    summary: ModelSummary,
    options: Optional[InspectOptions] = None,
    version: str = "0.0.0",
) -> Dict[str, Any]:
    options = options or InspectOptions()
    return {
        "tool": TOOL,
        "version": version,
        "path": gguf.path,
        "gguf_version": gguf.version,
        "file_size": gguf.file_size,
        "header": {
            "tensor_count": len(gguf.tensors),
            "metadata_count": len(gguf.kvs),
            "data_offset": gguf.data_offset,
            "alignment": gguf.alignment,
        },
        "model": summary_to_json(summary),
        "shards": shards_to_json(summary),
        "quantization": {
            "bits_per_weight": summary.bits_per_weight,
            "payload_bytes": summary.payload_bytes,
            "groups": [
                {
                    "type": group.type_name,
                    "type_id": group.type_id,
                    "tensors": group.tensors,
                    "elements": group.elements,
                    "bytes": group.nbytes,
                    "byte_share": round(group.byte_share, 6),
                }
                for group in summary.quant_groups
            ],
        },
        "chat_template": template_to_json(summary.chat_template),
        "kvs": [kv_to_json(kv, options.full_arrays) for kv in gguf.kvs],
        "tensors": [tensor_to_json(tensor) for tensor in gguf.tensors],
        "warnings": list(summary.warnings),
    }


def render_diff(diff) -> str:
    lines: List[str] = []
    before = diff.before
    after = diff.after
    lines.append(f"{before.path}  ->  {after.path}")
    lines.append("")

    lines.append("Model")
    arch_a = before.architecture or "?"
    arch_b = after.architecture or "?"
    _field(
        lines,
        "architecture",
        f"{arch_a} -> {arch_b}" + ("  (changed)" if diff.architecture_changed else ""),
    )
    _field(
        lines,
        "parameters",
        f"{commas(before.parameters)} -> {commas(after.parameters)}",
    )
    _field(
        lines,
        "file size",
        f"{human_bytes(before.file_size)} -> {human_bytes(after.file_size)}",
    )
    bpw_a = f"{before.bits_per_weight:.2f}" if before.bits_per_weight else "?"
    bpw_b = f"{after.bits_per_weight:.2f}" if after.bits_per_weight else "?"
    _field(lines, "bits per weight", f"{bpw_a} -> {bpw_b}")
    if before.is_sharded or after.is_sharded:
        before_total = before.shard_total or len(before.shards) or 1
        after_total = after.shard_total or len(after.shards) or 1
        _field(
            lines,
            "shards",
            f"{len(before.present_shards) or 1}/{before_total} -> "
            f"{len(after.present_shards) or 1}/{after_total}",
        )
    lines.append("")

    counts = [len(diff.changed_kv), len(diff.added_kv), len(diff.removed_kv)]
    lines.append(f"Metadata  ({counts[0]} changed, {counts[1]} added, {counts[2]} removed)")
    if not diff.kv_changes:
        lines.append("  (identical)")
    else:
        rows = []
        for change in diff.kv_changes[:40]:
            marker = {"changed": "~", "added": "+", "removed": "-"}[change.kind]
            if change.kind == "changed":
                rows.append([marker, change.key, f"{change.before}  ->  {change.after}"])
            elif change.kind == "added":
                rows.append([marker, change.key, change.after or ""])
            else:
                rows.append([marker, change.key, change.before or ""])
        lines.extend(_table(["", "key", "value"], rows, ["left", "left", "left"]))
        if len(diff.kv_changes) > 40:
            lines.append(f"  ... {len(diff.kv_changes) - 40} more change(s)")
    lines.append("")

    lines.append("Quantization")
    rows = []
    for delta in diff.quant_deltas:
        rows.append(
            [
                delta.type_name,
                f"{human_bytes(delta.before_bytes)} {delta.before_share * 100.0:.1f}%",
                f"{human_bytes(delta.after_bytes)} {delta.after_share * 100.0:.1f}%",
            ]
        )
    rows.append(
        [
            "total",
            human_bytes(before.payload_bytes),
            human_bytes(after.payload_bytes),
        ]
    )
    lines.extend(_table(["type", "before", "after"], rows, ["left", "right", "right"]))
    lines.append("")

    added = [c for c in diff.tensor_changes if c.kind == "added"]
    removed = [c for c in diff.tensor_changes if c.kind == "removed"]
    changed = [c for c in diff.tensor_changes if c.kind in ("retyped", "reshaped")]
    lines.append(f"Tensors  ({len(added)} added, {len(removed)} removed, {len(changed)} changed)")
    if not diff.tensor_changes:
        lines.append("  (identical tensor table)")
    else:
        rows = []
        for change in diff.tensor_changes[:40]:
            if change.kind == "added":
                rows.append(["+", change.name, f"{change.after_type} {change.after_shape}"])
            elif change.kind == "removed":
                rows.append(["-", change.name, f"{change.before_type} {change.before_shape}"])
            else:
                detail = f"{change.before_type} {change.before_shape}"
                if change.after_type != change.before_type:
                    detail += " -> " + change.after_type
                if change.after_shape != change.before_shape:
                    detail += " -> " + str(change.after_shape)
                rows.append(["~", change.name, detail])
        lines.extend(_table(["", "tensor", "change"], rows, ["left", "left", "left"]))
        if len(diff.tensor_changes) > 40:
            lines.append(f"  ... {len(diff.tensor_changes) - 40} more tensor change(s)")
    if diff.warnings:
        lines.append("")
        lines.append("Warnings")
        for warning in diff.warnings:
            lines.append(f"  ! {warning}")
    return "\n".join(lines)


def diff_json(diff, version: str = "0.0.0") -> Dict[str, Any]:
    return {
        "tool": TOOL,
        "version": version,
        "before": {
            "path": diff.before.path,
            "gguf_version": diff.before.version,
            "file_size": diff.before.file_size,
            "model": summary_to_json(diff.before),
            "shards": shards_to_json(diff.before),
        },
        "after": {
            "path": diff.after.path,
            "gguf_version": diff.after.version,
            "file_size": diff.after.file_size,
            "model": summary_to_json(diff.after),
            "shards": shards_to_json(diff.after),
        },
        "architecture_changed": diff.architecture_changed,
        "kv_changes": [
            {"key": c.key, "kind": c.kind, "before": c.before, "after": c.after}
            for c in diff.kv_changes
        ],
        "tensor_changes": [
            {
                "name": c.name,
                "kind": c.kind,
                "before_type": c.before_type,
                "after_type": c.after_type,
                "before_shape": c.before_shape,
                "after_shape": c.after_shape,
            }
            for c in diff.tensor_changes
        ],
        "quantization": [
            {
                "type": d.type_name,
                "before_bytes": d.before_bytes,
                "after_bytes": d.after_bytes,
                "before_share": round(d.before_share, 6),
                "after_share": round(d.after_share, 6),
            }
            for d in diff.quant_deltas
        ],
        "warnings": list(diff.warnings),
    }
