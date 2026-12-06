"""Synthetic GGUF fixtures: a tiny writer used by the test-suite.

The writer only models the container (header, metadata, tensor table and zero payload), which
is exactly the part gguf-inspect reads.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pytest

from gguf_inspect.ggml import nbytes_for


def s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


@dataclass
class Encoded:
    type_id: int
    data: bytes = field(default=b"")


def u8(value: int) -> Encoded:
    return Encoded(0, struct.pack("<B", value))


def i8(value: int) -> Encoded:
    return Encoded(1, struct.pack("<b", value))


def u16(value: int) -> Encoded:
    return Encoded(2, struct.pack("<H", value))


def i16(value: int) -> Encoded:
    return Encoded(3, struct.pack("<h", value))


def u32(value: int) -> Encoded:
    return Encoded(4, struct.pack("<I", value))


def i32(value: int) -> Encoded:
    return Encoded(5, struct.pack("<i", value))


def f32(value: float) -> Encoded:
    return Encoded(6, struct.pack("<f", value))


def boolean(value: bool) -> Encoded:
    return Encoded(7, struct.pack("<B", 1 if value else 0))


def string(value: str) -> Encoded:
    return Encoded(8, s(value))


def array(elem_type_id: int, items: Sequence[Encoded]) -> Encoded:
    body = struct.pack("<I", elem_type_id) + struct.pack("<Q", len(items))
    body += b"".join(item.data for item in items)
    return Encoded(9, body)


def u64(value: int) -> Encoded:
    return Encoded(10, struct.pack("<Q", value))


def i64(value: int) -> Encoded:
    return Encoded(11, struct.pack("<q", value))


def f64(value: float) -> Encoded:
    return Encoded(12, struct.pack("<d", value))


@dataclass
class Tensor:
    name: str
    dims: Tuple[int, ...]
    type_id: int
    data: Optional[bytes] = None
    offset: Optional[int] = None


def _payload(tensor: Tensor) -> bytes:
    if tensor.data is not None:
        return tensor.data
    size = nbytes_for(_elements(tensor.dims), tensor.type_id)
    if size is None:
        return b""
    return b"\x00" * size


def _elements(dims: Sequence[int]) -> int:
    total = 1
    for dim in dims:
        total *= dim
    return total


def build_gguf(
    kvs: Sequence[Tuple[str, Encoded]] = (),
    tensors: Sequence[Tensor] = (),
    version: int = 3,
    alignment: Optional[int] = None,
    magic: bytes = b"GGUF",
    declared_tensor_count: Optional[int] = None,
    declared_kv_count: Optional[int] = None,
    payload_pad: int = 0,
    truncate: Optional[int] = None,
    raw_tail: bytes = b"",
) -> bytes:
    """Serialize a GGUF v2/v3 header, metadata table and tensor table."""
    kvs = list(kvs)
    tensors = list(tensors)
    out = bytearray()
    out += magic
    out += struct.pack("<I", version)
    out += struct.pack(
        "<Q", len(tensors) if declared_tensor_count is None else declared_tensor_count
    )
    out += struct.pack("<Q", len(kvs) if declared_kv_count is None else declared_kv_count)

    for key, value in kvs:
        out += s(key)
        out += struct.pack("<I", value.type_id)
        out += value.data

    offsets: List[int] = []
    running = 0
    for tensor in tensors:
        payload = _payload(tensor)
        offset = running if tensor.offset is None else tensor.offset
        offsets.append(offset)
        out += s(tensor.name)
        out += struct.pack("<I", len(tensor.dims))
        for dim in tensor.dims:
            out += struct.pack("<Q", dim)
        out += struct.pack("<I", tensor.type_id)
        out += struct.pack("<Q", offset)
        running = max(running, offset + len(payload))

    effective_alignment = 32
    if alignment is not None:
        effective_alignment = alignment
    else:
        for key, value in kvs:
            if key == "general.alignment" and value.type_id in (4, 5, 10, 11):
                effective_alignment = struct.unpack("<I", value.data[:4])[0]
    if effective_alignment > 0:
        padding = (-len(out)) % effective_alignment
        out += b"\x00" * padding
    for tensor in tensors:
        out += _payload(tensor)
    out += b"\x00" * payload_pad
    out += raw_tail
    data = bytes(out)
    if truncate is not None:
        data = data[:truncate]
    return data


def tiny_model_kvs(
    align: Optional[Encoded] = None,
    template: Optional[Encoded] = None,
    name: str = "tiny-llama-demo",
    context: int = 2048,
    extra: Sequence[Tuple[str, Encoded]] = (),
) -> List[Tuple[str, Encoded]]:
    kvs: List[Tuple[str, Encoded]] = [
        ("general.architecture", string("llama")),
        ("general.name", string(name)),
        ("general.quantization_version", u32(2)),
        ("general.file_type", u32(15)),
    ]
    if align is not None:
        kvs.append(("general.alignment", align))
    tokens = array(8, [string("<unk>"), string("<s>"), string("</s>"), string("hello")])
    kvs.extend(
        [
            ("llama.context_length", u32(context)),
            ("llama.embedding_length", u32(8)),
            ("llama.feed_forward_length", u32(16)),
            ("llama.block_count", u32(2)),
            ("llama.attention.head_count", u32(4)),
            ("llama.attention.head_count_kv", u32(2)),
            ("llama.rope.freq_base", f32(10000.0)),
            ("tokenizer.ggml.model", string("llama")),
            ("tokenizer.ggml.tokens", tokens),
            (
                "tokenizer.ggml.scores",
                array(6, [f32(0.0), f32(-1.0), f32(-2.0), f32(-3.0)]),
            ),
            ("tokenizer.ggml.token_type", array(5, [i32(2), i32(3), i32(3), i32(1)])),
        ]
    )
    if template is not None:
        kvs.append(("tokenizer.chat_template", template))
    kvs.extend(extra)
    return kvs


DEFAULT_TEMPLATE = (
    "{% if messages %}"
    "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
    "{% endif %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)


def tiny_model_tensors() -> List[Tensor]:
    return [
        Tensor("token_embd.weight", (8, 4), 12),
        Tensor("blk.0.attn_q.weight", (8, 8), 12),
        Tensor("blk.0.attn_v.weight", (8, 8), 14),
        Tensor("blk.0.attn_norm.weight", (8,), 0),
    ]


def tiny_model_bytes(
    version: int = 3,
    template: Optional[Encoded] = None,
    extra: Sequence[Tuple[str, Encoded]] = (),
    **kwargs,
) -> bytes:
    if "kvs" not in kwargs:
        kwargs["kvs"] = tiny_model_kvs(
            template=template if template is not None else string(DEFAULT_TEMPLATE), extra=extra
        )
    if "tensors" not in kwargs:
        kwargs["tensors"] = tiny_model_tensors()
    kwargs.setdefault("version", version)
    return build_gguf(**kwargs)


@pytest.fixture()
def tiny_model() -> bytes:
    return tiny_model_bytes()


@pytest.fixture()
def kv_builder():
    return {
        "u8": u8,
        "i8": i8,
        "u16": u16,
        "i16": i16,
        "u32": u32,
        "i32": i32,
        "f32": f32,
        "bool": boolean,
        "string": string,
        "array": array,
        "u64": u64,
        "i64": i64,
        "f64": f64,
    }


@pytest.fixture()
def write_gguf(tmp_path):
    def _write(name: str, data: bytes) -> str:
        path = tmp_path / name
        path.write_bytes(data)
        return str(path)

    return _write


@pytest.fixture()
def info() -> Dict[str, int]:
    return {}
