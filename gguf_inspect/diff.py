"""Compare two GGUF files: metadata, quantization mix and tensor table."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .reader import KV, GgufFile
from .summary import ModelSummary, summarize, summarize_kv_value


@dataclass
class ValueChange:
    key: str
    kind: str  # "added" | "removed" | "changed"
    before: Optional[str] = None
    after: Optional[str] = None


@dataclass
class TensorChange:
    name: str
    kind: str  # "added" | "removed" | "retyped" | "reshaped"
    before_type: Optional[str] = None
    after_type: Optional[str] = None
    before_shape: Optional[str] = None
    after_shape: Optional[str] = None


@dataclass
class QuantDelta:
    type_name: str
    before_bytes: int
    after_bytes: int
    before_share: float
    after_share: float


@dataclass
class GgufDiff:
    before: ModelSummary
    after: ModelSummary
    architecture_changed: bool = False
    kv_changes: List[ValueChange] = field(default_factory=list)
    tensor_changes: List[TensorChange] = field(default_factory=list)
    quant_deltas: List[QuantDelta] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def changed_kv(self) -> List[ValueChange]:
        return [c for c in self.kv_changes if c.kind == "changed"]

    @property
    def added_kv(self) -> List[ValueChange]:
        return [c for c in self.kv_changes if c.kind == "added"]

    @property
    def removed_kv(self) -> List[ValueChange]:
        return [c for c in self.kv_changes if c.kind == "removed"]

    @property
    def retyped_tensors(self) -> List[TensorChange]:
        return [c for c in self.tensor_changes if c.kind in ("retyped", "reshaped")]

    def has_differences(self) -> bool:
        return bool(self.kv_changes or self.tensor_changes or self.architecture_changed)


def _shape_text(shape) -> str:
    return "[" + ", ".join(f"{d:,}" for d in shape) + "]"


def diff_models(before: GgufFile, after: GgufFile) -> GgufDiff:
    summary_a = summarize(before)
    summary_b = summarize(after)
    diff = GgufDiff(before=summary_a, after=summary_b)
    diff.architecture_changed = summary_a.architecture != summary_b.architecture
    if summary_a.version != summary_b.version:
        diff.warnings.append(f"GGUF versions differ: v{summary_a.version} vs v{summary_b.version}")
    if summary_a.is_sharded or summary_b.is_sharded:
        if summary_a.shard_total != summary_b.shard_total:
            diff.warnings.append(
                "shard counts differ: {} vs {}".format(
                    summary_a.shard_total or "single file", summary_b.shard_total or "single file"
                )
            )
        if summary_a.missing_shards:
            diff.warnings.append(
                "before: shard(s) {} missing".format(
                    ", ".join(str(index) for index in summary_a.missing_shards)
                )
            )
        if summary_b.missing_shards:
            diff.warnings.append(
                "after: shard(s) {} missing".format(
                    ", ".join(str(index) for index in summary_b.missing_shards)
                )
            )

    keys = sorted(set(before.kv_map) | set(after.kv_map))
    for key in keys:
        kv_a = before.kv_map.get(key)
        kv_b = after.kv_map.get(key)
        if kv_a is None and kv_b is not None:
            diff.kv_changes.append(
                ValueChange(key=key, kind="added", after=summarize_kv_value(kv_b))
            )
        elif kv_a is not None and kv_b is None:
            diff.kv_changes.append(
                ValueChange(key=key, kind="removed", before=summarize_kv_value(kv_a))
            )
        elif kv_a is not None and kv_b is not None and not _same_value(kv_a, kv_b):
            diff.kv_changes.append(
                ValueChange(
                    key=key,
                    kind="changed",
                    before=summarize_kv_value(kv_a),
                    after=summarize_kv_value(kv_b),
                )
            )

    names = sorted(set(before.tensor_map) | set(after.tensor_map))
    for name in names:
        tensor_a = before.tensor_map.get(name)
        tensor_b = after.tensor_map.get(name)
        if tensor_a is None and tensor_b is not None:
            diff.tensor_changes.append(
                TensorChange(
                    name=name,
                    kind="added",
                    after_type=tensor_b.type_name,
                    after_shape=_shape_text(tensor_b.shape),
                )
            )
        elif tensor_a is not None and tensor_b is None:
            diff.tensor_changes.append(
                TensorChange(
                    name=name,
                    kind="removed",
                    before_type=tensor_a.type_name,
                    before_shape=_shape_text(tensor_a.shape),
                )
            )
        elif tensor_a is not None and tensor_b is not None:
            retyped = tensor_a.type_id != tensor_b.type_id
            reshaped = tensor_a.dims != tensor_b.dims
            if retyped or reshaped:
                diff.tensor_changes.append(
                    TensorChange(
                        name=name,
                        kind="reshaped" if reshaped and not retyped else "retyped",
                        before_type=tensor_a.type_name,
                        after_type=tensor_b.type_name,
                        before_shape=_shape_text(tensor_a.shape),
                        after_shape=_shape_text(tensor_b.shape),
                    )
                )

    groups_a: Dict[str, QuantDelta] = {}
    for group in summary_a.quant_groups:
        groups_a[group.type_name] = QuantDelta(
            type_name=group.type_name,
            before_bytes=group.nbytes,
            after_bytes=0,
            before_share=group.byte_share,
            after_share=0.0,
        )
    for group in summary_b.quant_groups:
        delta = groups_a.get(group.type_name)
        if delta is None:
            delta = QuantDelta(
                type_name=group.type_name,
                before_bytes=0,
                after_bytes=0,
                before_share=0.0,
                after_share=0.0,
            )
            groups_a[group.type_name] = delta
        delta.after_bytes = group.nbytes
        delta.after_share = group.byte_share
    diff.quant_deltas = sorted(
        groups_a.values(), key=lambda d: (-max(d.before_bytes, d.after_bytes), d.type_name)
    )
    diff.warnings.extend(summary_a.warnings)
    diff.warnings.extend(w for w in summary_b.warnings if w not in diff.warnings)
    return diff


def _same_value(a: KV, b: KV) -> bool:
    if a.type_id != b.type_id:
        return False
    try:
        return a.value == b.value
    except Exception:  # pragma: no cover - defensive for exotic values
        return False
