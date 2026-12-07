"""Pure-``struct`` parser for the GGUF v2/v3 container.

Only the header, the metadata key/value table and the tensor info table are read. Tensor
payloads are never touched, so a multi-gigabyte model file is inspected in milliseconds.
"""

from __future__ import annotations

import io
import os
import struct
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from .errors import GgufError, NotGgufError, TruncatedFileError, UnsupportedVersionError
from .ggml import GgmlType, lookup, nbytes_for

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
MAX_DIMS = 8
MAX_COUNTS = 10_000_000
MAX_ARRAY_ELEMENTS = 100_000_000
DEFAULT_ALIGNMENT = 32

# gguf_type enum from llama.cpp (gguf.h), ids 0..12.
VALUE_TYPE_NAMES = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}

_SCALAR_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_SCALAR_SIZES = {key: struct.calcsize(fmt) for key, fmt in _SCALAR_FORMATS.items()}


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to the next multiple of ``alignment`` (power of two or not)."""
    if alignment <= 1:
        return value
    remainder = value % alignment
    return value if remainder == 0 else value + (alignment - remainder)


class _BinReader:
    """Bounds-checked sequential reader over a binary file object."""

    __slots__ = ("_fh", "_size", "_pos", "_label")

    def __init__(self, fh: BinaryIO, size: int, label: str) -> None:
        self._fh = fh
        self._size = size
        self._pos = 0
        self._label = label

    def tell(self) -> int:
        return self._pos

    def remaining(self) -> int:
        return self._size - self._pos

    def _read_exact(self, count: int) -> bytes:
        if count < 0:
            raise GgufError(f"{self._label}: internal error, negative read")
        if count > self.remaining():
            raise TruncatedFileError(
                f"{self._label}: unexpected end of file at byte {self._pos}: "
                f"needed {count} more byte(s), {self.remaining()} left "
                "(truncated or incomplete download)"
            )
        pieces: List[bytes] = []
        left = count
        while left:
            chunk = self._fh.read(left)
            if not chunk:
                raise TruncatedFileError(
                    f"{self._label}: file ended at byte {self._pos} while reading {count} byte(s)"
                )
            pieces.append(chunk)
            left -= len(chunk)
        self._pos += count
        return pieces[0] if len(pieces) == 1 else b"".join(pieces)

    def u32(self) -> int:
        return self.unpack("<I")

    def u64(self) -> int:
        return self.unpack("<Q")

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self._read_exact(size))[0]

    def string(self) -> str:
        length = self.u64()
        if length > self.remaining():
            raise TruncatedFileError(
                f"{self._label}: string at byte {self._pos - 8} claims {length} bytes "
                f"but only {self.remaining()} remain"
            )
        if length == 0:
            return ""
        start = self._pos
        raw = self._read_exact(length)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GgufError(
                f"{self._label}: string at byte {start} is not valid UTF-8 ({exc.reason})"
            ) from None


@dataclass
class KV:
    """One metadata key/value pair, flattened from the GGUF type encoding."""

    key: str
    type_id: int
    value: Any
    elem_type_id: Optional[int] = None
    count: Optional[int] = None

    @property
    def type_name(self) -> str:
        return VALUE_TYPE_NAMES.get(self.type_id, f"type_{self.type_id}")

    @property
    def elem_type_name(self) -> Optional[str]:
        if self.elem_type_id is None:
            return None
        return VALUE_TYPE_NAMES.get(self.elem_type_id, f"type_{self.elem_type_id}")

    def display_type(self) -> str:
        if self.type_id == 9:
            return f"array<{self.elem_type_name}>[{self.count}]"
        return self.type_name


@dataclass(frozen=True)
class TensorInfo:
    """One row of the GGUF tensor info table.

    ``dims`` are kept in file order (GGML order: dim 0 is the innermost/contiguous
    dimension). ``shape`` reverses them into the row-major shape PyTorch would print.
    """

    name: str
    dims: Tuple[int, ...]
    type_id: int
    offset: int

    @property
    def ggml_type(self) -> Optional[GgmlType]:
        return lookup(self.type_id)

    @property
    def type_name(self) -> str:
        entry = self.ggml_type
        return entry.name if entry is not None else f"UNKNOWN_{self.type_id}"

    @property
    def element_count(self) -> int:
        total = 1
        for dim in self.dims:
            total *= dim
        return total

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(reversed(self.dims))

    @property
    def nbytes(self) -> Optional[int]:
        return nbytes_for(self.element_count, self.type_id)


@dataclass
class ShardInfo:
    """One member of a split GGUF series (``model-00001-of-00002.gguf``)."""

    index: int
    total: int
    path: str
    present: bool = True
    size: int = 0
    tensor_count: int = 0
    parameters: int = 0
    payload_bytes: int = 0
    payload_available: int = 0


@dataclass
class GgufFile:
    """A parsed GGUF header, metadata table and tensor table.

    When ``shards`` is set the file is a *merged* view of a split GGUF series: the tensor
tables of every present shard are concatenated, ``file_size`` is the sum of the shard
sizes and ``data_offset`` the sum of their header sizes.
    """

    path: str
    file_size: int
    version: int
    tensor_count: int
    kv_count: int
    kvs: List[KV]
    tensors: List[TensorInfo]
    data_offset: int
    alignment: int
    warnings: List[str] = field(default_factory=list)
    shards: Optional[List[ShardInfo]] = None
    shard_total: Optional[int] = None
    payload_available_override: Optional[int] = None

    def __post_init__(self) -> None:
        self._kv_map: Dict[str, KV] = {}
        for kv in self.kvs:
            self._kv_map[kv.key] = kv
        self._tensor_map: Dict[str, TensorInfo] = {}
        for tensor in self.tensors:
            self._tensor_map.setdefault(tensor.name, tensor)

    @property
    def kv_map(self) -> Dict[str, KV]:
        return self._kv_map

    @property
    def tensor_map(self) -> Dict[str, TensorInfo]:
        return self._tensor_map

    def get(self, key: str, default: Any = None) -> Any:
        kv = self._kv_map.get(key)
        return default if kv is None else kv.value

    def get_int(self, key: str) -> Optional[int]:
        value = self.get(key)
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        return None

    @property
    def header_bytes(self) -> int:
        return self.data_offset

    @property
    def payload_bytes(self) -> int:
        """Sum of the sizes the tensor table implies (unknown types count as 0)."""
        return sum(t.nbytes or 0 for t in self.tensors)

    @property
    def payload_available(self) -> int:
        if self.payload_available_override is not None:
            return self.payload_available_override
        return max(0, self.file_size - self.data_offset)

    @property
    def is_sharded(self) -> bool:
        return bool(self.shards)

    @property
    def has_unknown_types(self) -> bool:
        return any(t.nbytes is None for t in self.tensors)

    @property
    def parameters(self) -> int:
        return sum(t.element_count for t in self.tensors)


def _read_value(reader: _BinReader, type_id: int, key: str) -> Any:
    if type_id == 8:
        return reader.string()
    if type_id == 9:
        raise GgufError(f"metadata {key!r}: array type used where a scalar was expected")
    if type_id == 7:
        raw = reader._read_exact(1)[0]
        if raw not in (0, 1):
            raise GgufError(f"metadata {key!r}: bool value is {raw}, expected 0 or 1")
        return bool(raw)
    fmt = _SCALAR_FORMATS.get(type_id)
    if fmt is None:
        raise GgufError(f"metadata {key!r}: unknown value type {type_id}")
    return reader.unpack(fmt)


def _read_kv(reader: _BinReader) -> KV:
    key = reader.string()
    type_id = reader.u32()
    if type_id not in VALUE_TYPE_NAMES:
        raise GgufError(f"metadata {key!r}: unknown value type {type_id}")
    if type_id == 9:
        elem_type_id = reader.u32()
        if elem_type_id not in VALUE_TYPE_NAMES:
            raise GgufError(f"metadata {key!r}: unknown array element type {elem_type_id}")
        if elem_type_id == 9:
            raise GgufError(f"metadata {key!r}: nested arrays are not allowed by the GGUF spec")
        count = reader.u64()
        if count > MAX_ARRAY_ELEMENTS:
            raise GgufError(f"metadata {key!r}: array length {count} is implausible")
        minimum = 8 if elem_type_id == 8 else _SCALAR_SIZES.get(elem_type_id, 1)
        if elem_type_id == 7:
            minimum = 1
        if count * minimum > reader.remaining():
            raise TruncatedFileError(
                f"metadata {key!r}: array of {count} element(s) needs at least "
                f"{count * minimum} bytes but only {reader.remaining()} remain"
            )
        value = [_read_value(reader, elem_type_id, key) for _ in range(count)]
        return KV(key=key, type_id=9, value=value, elem_type_id=elem_type_id, count=count)
    return KV(key=key, type_id=type_id, value=_read_value(reader, type_id, key))


def _magic_error(label: str, magic: bytes) -> GgufError:
    if magic[:2] == b"\x1f\x8b":
        return NotGgufError(
            f"{label}: this is a gzip stream, not a GGUF file - decompress it first (e.g. gunzip)."
        )
    if magic[:4] == b"PK\x03\x04":
        return NotGgufError(f"{label}: this is a ZIP archive, not a GGUF file - extract it first.")
    return NotGgufError(f"{label}: bad magic {magic!r} (expected b'GGUF'); this is not a GGUF file")


def _parse_stream(fh: BinaryIO, size: int, label: str) -> GgufFile:
    warnings: List[str] = []
    if size < 24:
        raise TruncatedFileError(
            f"{label}: file is {size} byte(s); a GGUF v2/v3 header alone is 24 bytes"
        )
    reader = _BinReader(fh, size, label)
    magic = reader._read_exact(4)
    if magic != GGUF_MAGIC:
        raise _magic_error(label, magic)

    version = reader.u32()
    if version not in SUPPORTED_VERSIONS:
        swapped = struct.unpack("<I", struct.pack(">I", version))[0]
        if swapped in SUPPORTED_VERSIONS:
            raise UnsupportedVersionError(
                f"{label}: version field 0x{version:08x} looks byte-swapped - "
                "GGUF is little-endian only"
            )
        if version == 1:
            raise UnsupportedVersionError(
                f"{label}: GGUF v1 is not supported (its header uses 32-bit counts and the format "
                "was retired); re-convert the model with a current llama.cpp"
            )
        raise UnsupportedVersionError(
            f"{label}: unsupported GGUF version {version} (this tool reads v2 and v3)"
        )

    tensor_count = reader.u64()
    kv_count = reader.u64()
    if tensor_count > MAX_COUNTS:
        raise GgufError(
            f"{label}: tensor_count {tensor_count} is implausible; the header is probably corrupt"
        )
    if kv_count > MAX_COUNTS:
        raise GgufError(
            f"{label}: metadata count {kv_count} is implausible; the header is probably corrupt"
        )

    kvs: List[KV] = []
    seen: Dict[str, int] = {}
    for _ in range(kv_count):
        kv = _read_kv(reader)
        seen[kv.key] = seen.get(kv.key, 0) + 1
        kvs.append(kv)
    for key, count in seen.items():
        if count > 1:
            warnings.append(f"metadata key {key!r} appears {count} times; the last value wins")

    alignment = DEFAULT_ALIGNMENT
    raw_alignment = None
    for kv in kvs:
        if kv.key == "general.alignment":
            raw_alignment = kv.value
    if raw_alignment is not None:
        if isinstance(raw_alignment, bool) or not isinstance(raw_alignment, int):
            warnings.append("general.alignment is not an integer; assuming 32")
        elif raw_alignment <= 0 or (raw_alignment & (raw_alignment - 1)) != 0:
            warnings.append(f"general.alignment={raw_alignment} is not a power of two; assuming 32")
        else:
            alignment = raw_alignment

    tensors: List[TensorInfo] = []
    tensor_names = set()
    for _ in range(tensor_count):
        name = reader.string()
        n_dims = reader.u32()
        if n_dims > MAX_DIMS:
            raise GgufError(
                f"{label}: tensor {name!r} declares {n_dims} dimensions "
                f"(max {MAX_DIMS}); header is corrupt"
            )
        dims = tuple(reader.u64() for _ in range(n_dims))
        type_id = reader.u32()
        offset = reader.u64()
        if name in tensor_names:
            warnings.append(f"tensor {name!r} appears more than once in the tensor table")
        tensor_names.add(name)
        tensors.append(TensorInfo(name=name, dims=dims, type_id=type_id, offset=offset))

    table_end = reader.tell()
    data_offset = align_up(table_end, alignment)

    gguf = GgufFile(
        path=label,
        file_size=size,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        kvs=kvs,
        tensors=tensors,
        data_offset=data_offset,
        alignment=alignment,
        warnings=warnings,
    )

    if data_offset > size:
        warnings.append(
            f"tensor data starts at byte {data_offset} but the file is only "
            f"{size} bytes: no tensor payload is present"
        )
    elif gguf.payload_available == 0 and tensors:
        warnings.append(
            "no tensor payload is present: the file ends exactly where the tensor data "
            f"would start (byte {data_offset})"
        )
    else:
        implied = gguf.payload_bytes
        available = gguf.payload_available
        if not gguf.has_unknown_types and implied > available:
            warnings.append(
                f"tensor table implies {implied} bytes of payload but only {available} are present "
                f"({implied - available} bytes short; truncated download?)"
            )
        else:
            ends = [t.offset + t.nbytes for t in tensors if t.nbytes is not None]
            if ends and max(ends) > available:
                warnings.append(
                    f"a tensor ends at payload byte {max(ends)} but only {available} "
                    "bytes follow the header"
                )
    return gguf


def parse_bytes(data: bytes, label: str = "<memory>") -> GgufFile:
    """Parse a GGUF file already held in memory (used by tests and ``--json`` pipelines)."""
    return _parse_stream(io.BytesIO(data), len(data), label)


def read_file(path: str) -> GgufFile:
    """Open ``path`` and parse only its header, metadata and tensor table."""
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise GgufError(f"{path}: cannot read file ({exc.strerror or exc})") from None
    if size == 0:
        raise TruncatedFileError(f"{path}: file is empty")
    try:
        with open(path, "rb") as fh:
            return _parse_stream(fh, size, path)
    except OSError as exc:
        raise GgufError(f"{path}: cannot read file ({exc.strerror or exc})") from None
