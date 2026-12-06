from __future__ import annotations

import pytest
from conftest import (
    Tensor,
    array,
    boolean,
    build_gguf,
    f32,
    f64,
    i8,
    i16,
    i32,
    i64,
    string,
    u8,
    u16,
    u32,
    u64,
)

from gguf_inspect import parse_bytes
from gguf_inspect.reader import VALUE_TYPE_NAMES


def test_every_scalar_value_type_round_trips():
    kvs = [
        ("t0", u8(200)),
        ("t1", i8(-100)),
        ("t2", u16(60000)),
        ("t3", i16(-30000)),
        ("t4", u32(4_000_000_000)),
        ("t5", i32(-2_000_000_000)),
        ("t6", f32(0.5)),
        ("t7", boolean(True)),
        ("t8", string("hello")),
        ("t10", u64(2**63 + 5)),
        ("t11", i64(-(2**62))),
        ("t12", f64(1.0 / 3.0)),
    ]
    gguf = parse_bytes(build_gguf(kvs=kvs))
    assert gguf.get("t0") == 200
    assert gguf.get("t1") == -100
    assert gguf.get("t2") == 60000
    assert gguf.get("t3") == -30000
    assert gguf.get("t4") == 4_000_000_000
    assert gguf.get("t5") == -2_000_000_000
    assert gguf.get("t6") == pytest.approx(0.5)
    assert gguf.get("t7") is True
    assert gguf.get("t8") == "hello"
    assert gguf.get("t10") == 2**63 + 5
    assert gguf.get("t11") == -(2**62)
    assert gguf.get("t12") == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_every_value_type_has_a_name():
    for type_id, name in VALUE_TYPE_NAMES.items():
        kv = parse_bytes(build_gguf(kvs=[("k", _sample(type_id))])).kvs[0]
        assert kv.type_name == name
        assert kv.type_id == type_id


def _sample(type_id: int):
    return {
        0: u8(1),
        1: i8(1),
        2: u16(1),
        3: i16(1),
        4: u32(1),
        5: i32(1),
        6: f32(1.0),
        7: boolean(False),
        8: string("x"),
        9: array(4, [u32(1), u32(2)]),
        10: u64(1),
        11: i64(1),
        12: f64(1.0),
    }[type_id]


def test_array_of_strings():
    gguf = parse_bytes(build_gguf(kvs=[("words", array(8, [string("a"), string("bb")]))]))
    kv = gguf.kv_map["words"]
    assert kv.value == ["a", "bb"]
    assert kv.count == 2
    assert kv.elem_type_id == 8
    assert kv.display_type() == "array<string>[2]"


def test_array_of_bools():
    gguf = parse_bytes(build_gguf(kvs=[("flags", array(7, [boolean(True), boolean(False)]))]))
    assert gguf.get("flags") == [True, False]


def test_array_of_uint64():
    gguf = parse_bytes(build_gguf(kvs=[("big", array(10, [u64(2**40), u64(1)]))]))
    assert gguf.get("big") == [2**40, 1]


def test_empty_array():
    gguf = parse_bytes(build_gguf(kvs=[("none", array(8, []))]))
    assert gguf.get("none") == []
    assert gguf.kv_map["none"].count == 0


def test_empty_string():
    gguf = parse_bytes(build_gguf(kvs=[("empty", string(""))]))
    assert gguf.get("empty") == ""


def test_unicode_key_and_value():
    gguf = parse_bytes(build_gguf(kvs=[("한글.키", string("값 ✓ 모델"))]))
    assert gguf.get("한글.키") == "값 ✓ 모델"


def test_long_string_survives():
    text = "x" * 100_000
    gguf = parse_bytes(build_gguf(kvs=[("long", string(text))]))
    assert gguf.get("long") == text


def test_kv_after_arrays_is_read_at_the_right_offset():
    kvs = [
        ("tokens", array(8, [string("aaa"), string("bbb")])),
        ("after", u32(42)),
    ]
    gguf = parse_bytes(build_gguf(kvs=kvs, tensors=[Tensor("w", (4,), 0)]))
    assert gguf.get("after") == 42
    assert gguf.tensors[0].name == "w"


def test_unknown_type_name_formatting():
    gguf = parse_bytes(build_gguf(tensors=[Tensor("w", (4,), 12345)]))
    assert gguf.tensors[0].type_name == "UNKNOWN_12345"


def test_display_type_for_scalar():
    gguf = parse_bytes(build_gguf(kvs=[("n", u32(7))]))
    assert gguf.kv_map["n"].display_type() == "uint32"


def test_kv_count_matches_list_length(tiny_model):
    gguf = parse_bytes(tiny_model)
    assert gguf.kv_count == len(gguf.kvs)


def test_tokens_array_count(tiny_model):
    gguf = parse_bytes(tiny_model)
    assert gguf.get("tokenizer.ggml.tokens") == ["<unk>", "<s>", "</s>", "hello"]
    assert gguf.kv_map["tokenizer.ggml.tokens"].count == 4


def test_array_element_type_names(tiny_model):
    gguf = parse_bytes(tiny_model)
    assert gguf.kv_map["tokenizer.ggml.scores"].elem_type_name == "float32"
    assert gguf.kv_map["tokenizer.ggml.token_type"].elem_type_name == "int32"
