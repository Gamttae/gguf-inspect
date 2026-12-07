"""Split-GGUF awareness.

llama.cpp's ``gguf-split`` writes a model as N files named
``<stem>-00001-of-0000N.gguf``. Each shard is a valid GGUF container of its own, holding
only its share of the tensor table, so inspecting one shard alone reports a fraction of the
model (and looks incomplete). :func:`read_model` finds the sibling shards, parses each
header and returns one merged view, so parameter counts, quantization shares and diffs cover
the whole model.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .errors import GgufError
from .reader import KV, GgufFile, ShardInfo, read_file

SPLIT_PATTERN = re.compile(
    r"^(?P<stem>.+)-(?P<index>\d{3,6})-of-(?P<total>\d{3,6})(?P<suffix>\.gguf)$",
    re.IGNORECASE,
)

SPLIT_COUNT_KEY = "split.count"
SPLIT_NO_KEY = "split.no"
SPLIT_TENSORS_KEY = "split.tensors.count"


@dataclass
class ShardSet:
    """The files that make up one split GGUF series, present or not."""

    given: str
    stem: str
    total: int
    suffix: str
    width: int
    shards: List[ShardInfo] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def present(self) -> List[ShardInfo]:
        return [shard for shard in self.shards if shard.present]

    @property
    def missing(self) -> List[ShardInfo]:
        return [shard for shard in self.shards if not shard.present]

    @property
    def present_count(self) -> int:
        return len(self.present)

    @property
    def is_complete(self) -> bool:
        return not self.missing

    def path_for(self, index: int) -> str:
        return f"{self.stem}-{index:0{self.width}d}-of-{self.total:0{self.width}d}{self.suffix}"


def split_name(path: str) -> Optional[Tuple[str, int, int, str, int]]:
    """Parse ``...-00001-of-00002.gguf`` into (stem, index, total, suffix, digit width)."""

    base = os.path.basename(path)
    match = SPLIT_PATTERN.match(base)
    if match is None:
        return None
    index_text = match.group("index")
    total_text = match.group("total")
    return (
        os.path.join(os.path.dirname(path), match.group("stem")),
        int(index_text),
        int(total_text),
        match.group("suffix"),
        len(index_text),
    )


def discover_shards(path: str) -> Optional[ShardSet]:
    """Locate every shard of the split series ``path`` belongs to.

    Returns ``None`` when the file name does not follow the llama.cpp split pattern.
    Missing shards are reported rather than raising, so a partial download can still be
    inspected (with a warning).
    """

    parsed = split_name(path)
    if parsed is None:
        return None
    stem, index, total, suffix, width = parsed
    shard_set = ShardSet(given=path, stem=stem, total=total, suffix=suffix, width=width)
    if total < 1:
        shard_set.warnings.append(
            f"{os.path.basename(path)}: split index claims {total} shard(s); expected at least 1"
        )
        total = max(total, 1)
        shard_set.total = total
    if index > total:
        shard_set.warnings.append(
            f"{os.path.basename(path)}: shard index {index} is larger than the declared total "
            f"{total}; treating {index} as the expected number of shards"
        )
        shard_set.total = index
        total = index

    for number in range(1, total + 1):
        candidate = shard_set.path_for(number)
        exists = os.path.isfile(candidate)
        try:
            size = os.path.getsize(candidate) if exists else 0
        except OSError:
            exists = False
            size = 0
        shard_set.shards.append(
            ShardInfo(index=number, total=total, path=candidate, present=exists, size=size)
        )
    return shard_set


def _same_kv(a: KV, b: KV) -> bool:
    if a.type_id != b.type_id or a.elem_type_id != b.elem_type_id:
        return False
    try:
        return a.value == b.value
    except Exception:  # pragma: no cover - defensive for exotic values
        return False


def _split_metadata_warnings(shard: GgufFile, index: int, total: int) -> List[str]:
    label = f"shard {index} ({os.path.basename(shard.path)})"
    warnings: List[str] = []
    raw_count = shard.get(SPLIT_COUNT_KEY)
    if raw_count is not None:
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            warnings.append(f"{label}: {SPLIT_COUNT_KEY} is {raw_count!r}, not an integer")
        elif raw_count != total:
            warnings.append(
                f"{label}: {SPLIT_COUNT_KEY}={raw_count} but the file name declares "
                f"{total} shard(s)"
            )
    raw_no = shard.get(SPLIT_NO_KEY)
    if raw_no is not None:
        if isinstance(raw_no, bool) or not isinstance(raw_no, int):
            warnings.append(f"{label}: {SPLIT_NO_KEY} is {raw_no!r}, not an integer")
        elif raw_no != index - 1:
            warnings.append(
                f"{label}: {SPLIT_NO_KEY}={raw_no} but this is shard {index} "
                f"(llama.cpp numbers shards from 0, so {index - 1} was expected)"
            )
    return warnings


def _merge_metadata_warnings(
    first: GgufFile, other: GgufFile, index: int
) -> List[str]:
    label = f"shard {index} ({os.path.basename(other.path)})"
    warnings: List[str] = []
    # split.no differs by design between shards and is validated separately.
    ignored = {SPLIT_NO_KEY}
    for key, kv in other.kv_map.items():
        if key in ignored:
            continue
        reference = first.kv_map.get(key)
        if reference is None:
            warnings.append(f"{label}: metadata key {key!r} is not present in shard 1")
        elif not _same_kv(reference, kv):
            warnings.append(f"{label}: metadata key {key!r} differs from shard 1")
    for key in first.kv_map:
        if key not in ignored and key not in other.kv_map:
            warnings.append(f"{label}: metadata key {key!r} from shard 1 is missing")
    return warnings


def merge_shard_set(shard_set: ShardSet) -> GgufFile:
    """Parse every present shard and merge the containers into one :class:`GgufFile`."""

    parsed: List[Tuple[ShardInfo, GgufFile]] = []
    for shard in shard_set.present:
        gguf = read_file(shard.path)
        shard.size = gguf.file_size
        shard.tensor_count = len(gguf.tensors)
        shard.parameters = gguf.parameters
        shard.payload_bytes = gguf.payload_bytes
        shard.payload_available = gguf.payload_available
        parsed.append((shard, gguf))

    if not parsed:
        missing = ", ".join(f"{shard.index:0{shard_set.width}d}" for shard in shard_set.missing)
        raise GgufError(
            f"{shard_set.given}: none of the {shard_set.total} shard(s) exist (missing {missing})"
        )

    first = parsed[0][1]
    warnings: List[str] = list(shard_set.warnings)
    tensors: List[Any] = []
    seen_names: Dict[str, int] = {}
    kvs: List[KV] = list(first.kvs)
    header_bytes = 0
    payload_available = 0
    file_size = 0

    for position, (shard, gguf) in enumerate(parsed):
        label = f"shard {shard.index} ({os.path.basename(shard.path)})"
        header_bytes += gguf.data_offset
        payload_available += gguf.payload_available
        file_size += gguf.file_size
        for warning in gguf.warnings:
            warnings.append(f"{label}: {warning}")
        warnings.extend(_split_metadata_warnings(gguf, shard.index, shard_set.total))
        if position > 0:
            if gguf.version != first.version:
                warnings.append(
                    f"{label}: GGUF version v{gguf.version} differs from shard 1 (v{first.version})"
                )
            warnings.extend(_merge_metadata_warnings(first, gguf, shard.index))
        for tensor in gguf.tensors:
            previous = seen_names.get(tensor.name)
            if previous is not None:
                warnings.append(
                    f"{label}: tensor {tensor.name!r} also appears in shard {previous}; "
                    "counting it twice"
                )
            else:
                seen_names[tensor.name] = shard.index
            tensors.append(tensor)

    missing_indices = [shard.index for shard in shard_set.missing]
    if missing_indices:
        listed = ", ".join(f"{index:0{shard_set.width}d}" for index in missing_indices)
        warnings.append(
            f"{len(missing_indices)} of {shard_set.total} shard(s) are missing ({listed}); "
            f"totals cover the {len(parsed)} present shard(s) only"
        )
        warnings.append(
            "the model is incomplete: a missing shard usually means an interrupted "
            "download or a partial copy"
        )

    raw_tensor_count = first.get(SPLIT_TENSORS_KEY)
    if isinstance(raw_tensor_count, int) and not isinstance(raw_tensor_count, bool):
        actual = len(tensors)
        if shard_set.is_complete and raw_tensor_count != actual:
            warnings.append(
                f"{SPLIT_TENSORS_KEY}={raw_tensor_count} but the merged tensor tables hold "
                f"{actual} tensor(s)"
            )

    return GgufFile(
        path=shard_set.given,
        file_size=file_size,
        version=first.version,
        tensor_count=len(tensors),
        kv_count=len(kvs),
        kvs=kvs,
        tensors=tensors,
        data_offset=header_bytes,
        alignment=first.alignment,
        warnings=warnings,
        shards=list(shard_set.shards),
        shard_total=shard_set.total,
        payload_available_override=payload_available,
    )


def read_model(path: str, follow_shards: Optional[bool] = None) -> GgufFile:
    """Read ``path``, merging its split GGUF siblings unless ``follow_shards`` is False.

    ``follow_shards=None`` is automatic: a file whose name matches the llama.cpp split
    pattern is merged with the shards found beside it, anything else is read on its own.
    """

    if follow_shards is False:
        return read_file(path)
    shard_set = discover_shards(path)
    if shard_set is None:
        gguf = read_file(path)
        raw_count = gguf.get(SPLIT_COUNT_KEY)
        if follow_shards is True:
            if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count > 1:
                gguf.warnings.append(
                    f"the file declares {SPLIT_COUNT_KEY}={raw_count} but its name is not in "
                    "-0000X-of-0000Y.gguf form, so its shards could not be located"
                )
        return gguf
    if shard_set.total <= 1:
        return read_file(path)
    return merge_shard_set(shard_set)
