from __future__ import annotations

import struct

import pytest
from conftest import (
    Encoded,
    Tensor,
    array,
    boolean,
    build_gguf,
    f32,
    i32,
    string,
    tiny_model_bytes,
    u32,
)

from gguf_inspect import parse_bytes
from gguf_inspect.errors import GgufError, NotGgufError, TruncatedFileError, UnsupportedVersionError
from gguf_inspect.ggml import nbytes_for
from gguf_inspect.reader import align_up, read_file


def test_header_counts_and_version(tiny_model):
    gguf = parse_bytes(tiny_model)
    assert gguf.version == 3
    assert gguf.tensor_count == 4
    assert len(gguf.tensors) == 4
    assert len(gguf.kvs) == gguf.kv_count
    assert gguf.get("general.architecture") == "llama"


def test_version_two_is_supported():
    gguf = parse_bytes(tiny_model_bytes(version=2))
    assert gguf.version == 2


@pytest.mark.parametrize("magic", [b"GUFX", b"GGML", b"\x00\x00\x00\x00"])
def test_bad_magic(magic):
    data = build_gguf(magic=magic)
    with pytest.raises(NotGgufError) as excinfo:
        parse_bytes(data, "bad.bin")
    assert "bad.bin" in str(excinfo.value)
    assert "not a GGUF" in str(excinfo.value)


def test_gzip_is_named_in_the_error():
    with pytest.raises(NotGgufError) as excinfo:
        parse_bytes(b"\x1f\x8b\x08\x00" + b"\x00" * 32)
    assert "gzip" in str(excinfo.value)


def test_zip_is_named_in_the_error():
    with pytest.raises(NotGgufError) as excinfo:
        parse_bytes(b"PK\x03\x04" + b"\x00" * 32)
    assert "ZIP" in str(excinfo.value)


def test_empty_input_is_truncated():
    with pytest.raises(TruncatedFileError) as excinfo:
        parse_bytes(b"")
    assert "24 bytes" in str(excinfo.value)


def test_short_input_is_truncated():
    with pytest.raises(TruncatedFileError):
        parse_bytes(b"GGUF\x03\x00\x00\x00")


def test_version_one_is_rejected_with_advice():
    data = b"GGUF" + struct.pack("<I", 1) + struct.pack("<Q", 0) + struct.pack("<Q", 0)
    with pytest.raises(UnsupportedVersionError) as excinfo:
        parse_bytes(data)
    assert "v1" in str(excinfo.value)


def test_future_version_is_rejected():
    data = b"GGUF" + struct.pack("<I", 4) + struct.pack("<Q", 0) + struct.pack("<Q", 0)
    with pytest.raises(UnsupportedVersionError) as excinfo:
        parse_bytes(data)
    assert "unsupported GGUF version 4" in str(excinfo.value)


def test_big_endian_version_is_diagnosed():
    data = b"GGUF" + struct.pack(">I", 3) + struct.pack(">Q", 0) + struct.pack(">Q", 0)
    with pytest.raises(UnsupportedVersionError) as excinfo:
        parse_bytes(data)
    assert "byte-swapped" in str(excinfo.value)


def test_implausible_tensor_count():
    data = build_gguf(declared_tensor_count=10_000_001)
    with pytest.raises(GgufError) as excinfo:
        parse_bytes(data)
    assert "implausible" in str(excinfo.value)


def test_implausible_kv_count():
    data = build_gguf(declared_kv_count=10_000_001)
    with pytest.raises(GgufError):
        parse_bytes(data)


def test_truncated_metadata_table():
    data = tiny_model_bytes(truncate=24)
    with pytest.raises(TruncatedFileError):
        parse_bytes(data)


def test_invalid_utf8_string_is_reported():
    data = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", 1)
        + struct.pack("<Q", 1)
        + b"\xff"
        + struct.pack("<I", 4)
        + struct.pack("<I", 7)
    )
    with pytest.raises(GgufError) as excinfo:
        parse_bytes(data)
    assert "UTF-8" in str(excinfo.value)


def test_unknown_value_type():
    data = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", 1)
        + struct.pack("<Q", 1)
        + b"k"
        + struct.pack("<I", 99)
    )
    with pytest.raises(GgufError) as excinfo:
        parse_bytes(data)
    assert "unknown value type 99" in str(excinfo.value)


def test_bool_value_must_be_zero_or_one():
    data = build_gguf(kvs=[("flag", Encoded(7, b"\x02"))])
    with pytest.raises(GgufError) as excinfo:
        parse_bytes(data)
    assert "bool value is 2" in str(excinfo.value)


def test_nested_arrays_are_rejected():
    nested = array(9, [])
    data = build_gguf(kvs=[("nested", nested)])
    with pytest.raises(GgufError) as excinfo:
        parse_bytes(data)
    assert "nested arrays" in str(excinfo.value)


def test_implausible_array_length():
    body = struct.pack("<I", 8) + struct.pack("<Q", 1_000_000_000)
    data = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", 1)
        + struct.pack("<Q", 1)
        + b"k"
        + struct.pack("<I", 9)
        + body
    )
    with pytest.raises(GgufError) as excinfo:
        parse_bytes(data)
    assert "implausible" in str(excinfo.value)


def test_array_running_past_eof_is_truncated():
    body = struct.pack("<I", 8) + struct.pack("<Q", 100)
    data = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", 1)
        + struct.pack("<Q", 1)
        + b"k"
        + struct.pack("<I", 9)
        + body
    )
    with pytest.raises(TruncatedFileError):
        parse_bytes(data)


def test_duplicate_keys_warn_and_last_wins():
    kvs = [("general.name", string("first")), ("general.name", string("second"))]
    gguf = parse_bytes(build_gguf(kvs=kvs))
    assert gguf.get("general.name") == "second"
    assert any("appears 2 times" in warning for warning in gguf.warnings)


def test_custom_alignment_is_honoured():
    kvs = [
        ("general.alignment", u32(64)),
        ("general.architecture", string("llama")),
    ]
    data = build_gguf(kvs=kvs, tensors=[Tensor("w", (2,), 0)])
    gguf = parse_bytes(data)
    assert gguf.alignment == 64
    assert gguf.data_offset % 64 == 0


def test_non_power_of_two_alignment_warns():
    kvs = [("general.alignment", u32(48))]
    gguf = parse_bytes(build_gguf(kvs=kvs))
    assert gguf.alignment == 32
    assert any("not a power of two" in warning for warning in gguf.warnings)


def test_non_integer_alignment_warns():
    kvs = [("general.alignment", string("big"))]
    gguf = parse_bytes(build_gguf(kvs=kvs))
    assert gguf.alignment == 32
    assert any("not an integer" in warning for warning in gguf.warnings)


def test_missing_payload_is_warned():
    data = tiny_model_bytes()
    gguf = parse_bytes(data)
    cut = data[: gguf.data_offset]
    truncated = parse_bytes(cut)
    assert any("no tensor payload" in warning for warning in truncated.warnings)


def test_short_payload_is_warned():
    data = tiny_model_bytes()
    full = parse_bytes(data)
    truncated = parse_bytes(data[: full.data_offset + 10])
    assert any("bytes short" in warning for warning in truncated.warnings)


def test_tensor_offset_past_eof_is_warned():
    tensors = [Tensor("far", (4,), 0, offset=1_000_000)]
    gguf = parse_bytes(build_gguf(tensors=tensors))
    assert any("ends at payload byte" in warning for warning in gguf.warnings)


def test_unknown_tensor_type():
    gguf = parse_bytes(build_gguf(tensors=[Tensor("mystery", (4,), 200)]))
    assert gguf.tensors[0].type_name == "UNKNOWN_200"
    assert gguf.tensors[0].nbytes is None
    assert gguf.has_unknown_types is True
    assert gguf.payload_bytes == 0


def test_too_many_dimensions_is_rejected():
    data = build_gguf(tensors=[Tensor("x", (1,) * 9, 0)])
    with pytest.raises(GgufError) as excinfo:
        parse_bytes(data)
    assert "9 dimensions" in str(excinfo.value)


def test_scalar_tensor_has_one_element():
    gguf = parse_bytes(build_gguf(tensors=[Tensor("scalar", (), 0)]))
    assert gguf.tensors[0].element_count == 1
    assert gguf.tensors[0].nbytes == 4


def test_shape_is_reversed_for_display():
    gguf = parse_bytes(build_gguf(tensors=[Tensor("w", (8, 4), 12)]))
    tensor = gguf.tensors[0]
    assert tensor.dims == (8, 4)
    assert tensor.shape == (4, 8)
    assert tensor.element_count == 32
    assert tensor.nbytes == nbytes_for(32, 12)


def test_tensor_offsets_are_preserved():
    tensors = [Tensor("a", (4,), 0), Tensor("b", (4,), 1, offset=1234)]
    gguf = parse_bytes(build_gguf(tensors=tensors))
    assert [t.offset for t in gguf.tensors] == [0, 1234]


def test_duplicate_tensor_names_warn():
    tensors = [Tensor("w", (4,), 0), Tensor("w", (4,), 0)]
    gguf = parse_bytes(build_gguf(tensors=tensors))
    assert any("more than once" in warning for warning in gguf.warnings)


def test_kv_accessors():
    gguf = parse_bytes(tiny_model_bytes())
    assert gguf.get("tokenizer.ggml.model") == "llama"
    assert gguf.get("missing.key", "fallback") == "fallback"
    assert gguf.get_int("llama.block_count") == 2
    assert gguf.get_int("missing.key") is None


def test_get_int_rejects_bool_values():
    gguf = parse_bytes(build_gguf(kvs=[("flag", boolean(True))]))
    assert gguf.get_int("flag") is None


def test_read_file_missing_path(tmp_path):
    with pytest.raises(GgufError) as excinfo:
        read_file(str(tmp_path / "nope.gguf"))
    assert "cannot read file" in str(excinfo.value)


def test_read_file_empty_file(tmp_path):
    path = tmp_path / "empty.gguf"
    path.write_bytes(b"")
    with pytest.raises(TruncatedFileError) as excinfo:
        read_file(str(path))
    assert "empty" in str(excinfo.value)


def test_read_file_parses_from_disk(tmp_path, tiny_model):
    path = tmp_path / "tiny.gguf"
    path.write_bytes(tiny_model)
    gguf = read_file(str(path))
    assert gguf.path == str(path)
    assert gguf.parameters > 0


def test_align_up():
    assert align_up(0, 32) == 0
    assert align_up(1, 32) == 32
    assert align_up(32, 32) == 32
    assert align_up(33, 32) == 64
    assert align_up(7, 1) == 7


def test_parameters_counts_every_element():
    tensors = [Tensor("a", (2, 3), 0), Tensor("b", (5,), 1)]
    gguf = parse_bytes(build_gguf(tensors=tensors))
    assert gguf.parameters == 6 + 5


def test_array_of_floats_survives_parsing():
    kvs = [("scores", array(6, [f32(1.5), f32(-2.5)]))]
    gguf = parse_bytes(build_gguf(kvs=kvs))
    assert gguf.get("scores") == [1.5, -2.5]


def test_array_of_ints_survives_parsing():
    kvs = [("types", array(5, [i32(1), i32(-2)]))]
    gguf = parse_bytes(build_gguf(kvs=kvs))
    assert gguf.get("types") == [1, -2]
