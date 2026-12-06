from __future__ import annotations

import pytest
from conftest import Tensor, array, boolean, build_gguf, f32, i32, string, tiny_model_bytes, u32

from gguf_inspect import parse_bytes
from gguf_inspect.summary import (
    analyze_chat_template,
    kv_prefix_matches,
    quantization_groups,
    summarize,
    summarize_kv_value,
)


def test_summary_model_facts(tiny_model):
    gguf = parse_bytes(tiny_model)
    summary = summarize(gguf)
    assert summary.architecture == "llama"
    assert summary.name == "tiny-llama-demo"
    assert summary.context_length == 2048
    assert summary.embedding_length == 8
    assert summary.feed_forward_length == 16
    assert summary.block_count == 2
    assert summary.head_count == 4
    assert summary.head_count_kv == 2
    assert summary.rope_freq_base == pytest.approx(10000.0)
    assert summary.vocab_size == 4
    assert summary.tokenizer_model == "llama"
    assert summary.version == 3


def test_parameters_sum_every_element(tiny_model):
    gguf = parse_bytes(tiny_model)
    summary = summarize(gguf)
    assert summary.parameters == sum(t.element_count for t in gguf.tensors)


def test_head_count_kv_list_is_collapsed_when_uniform():
    extra = [("llama.attention.head_count_kv", array(5, [i32(2), i32(2)]))]
    gguf = parse_bytes(tiny_model_bytes(extra=extra))
    assert summarize(gguf).head_count_kv == 2


def test_head_count_kv_list_is_kept_when_varying():
    extra = [("llama.attention.head_count_kv", array(5, [i32(1), i32(2)]))]
    gguf = parse_bytes(tiny_model_bytes(extra=extra))
    assert summarize(gguf).head_count_kv == (1, 2)


def test_missing_architecture_leaves_fields_empty():
    gguf = parse_bytes(build_gguf(kvs=[("general.name", string("nameless"))]))
    summary = summarize(gguf)
    assert summary.architecture is None
    assert summary.context_length is None
    assert summary.head_count_kv is None
    assert summary.vocab_size is None


def test_quantization_groups_aggregate_by_type(tiny_model):
    gguf = parse_bytes(tiny_model)
    groups = {group.type_name: group for group in quantization_groups(gguf)}
    assert groups["Q4_K"].tensors == 2
    assert groups["Q6_K"].tensors == 1
    assert groups["F32"].tensors == 1
    assert groups["Q4_K"].elements == 8 * 4 + 8 * 8
    assert groups["Q4_K"].nbytes == 2 * (32 // 32 * 144)
    assert groups["F32"].nbytes == 8 * 4


def test_quantization_shares_sum_to_one(tiny_model):
    gguf = parse_bytes(tiny_model)
    groups = quantization_groups(gguf)
    assert sum(group.byte_share for group in groups) == pytest.approx(1.0)
    assert sum(group.tensor_share for group in groups) == pytest.approx(1.0)


def test_bits_per_weight_for_f32_only():
    gguf = parse_bytes(build_gguf(tensors=[Tensor("w", (100,), 0)]))
    summary = summarize(gguf)
    assert summary.bits_per_weight == pytest.approx(32.0)


def test_bits_per_weight_is_none_with_unknown_types():
    gguf = parse_bytes(build_gguf(tensors=[Tensor("w", (100,), 0), Tensor("u", (4,), 200)]))
    summary = summarize(gguf)
    assert summary.bits_per_weight is None
    assert summary.unknown_types == ["UNKNOWN_200"]


def test_warnings_are_carried_into_the_summary():
    kvs = [("general.alignment", u32(48))]
    gguf = parse_bytes(build_gguf(kvs=kvs))
    summary = summarize(gguf)
    assert any("not a power of two" in warning for warning in summary.warnings)


def test_chat_template_ok(tiny_model):
    template = analyze_chat_template(parse_bytes(tiny_model))
    assert template.present is True
    assert template.status == "ok"
    assert template.ok is True
    assert template.has_messages is True
    assert template.has_generation_prompt is True
    assert template.lines >= 1
    assert template.chars > 0


def test_chat_template_missing():
    gguf = parse_bytes(tiny_model_bytes(template=None, kvs=_kvs_without_template()))
    template = analyze_chat_template(gguf)
    assert template.present is False
    assert template.status == "missing"
    assert template.ok is False


def _kvs_without_template():
    from conftest import tiny_model_kvs

    return tiny_model_kvs()


def test_chat_template_empty():
    gguf = parse_bytes(tiny_model_bytes(template=string("   \n  ")))
    template = analyze_chat_template(gguf)
    assert template.present is True
    assert template.status == "empty"


def test_chat_template_non_string():
    gguf = parse_bytes(tiny_model_bytes(template=u32(7)))
    template = analyze_chat_template(gguf)
    assert template.present is False
    assert "not a string" in template.detail


def test_chat_template_unbalanced_expression():
    gguf = parse_bytes(tiny_model_bytes(template=string("{{ messages ")))
    template = analyze_chat_template(gguf)
    assert template.status == "unbalanced-expression"
    assert "1 '{{' vs 0 '}}'" in template.detail


def test_chat_template_unbalanced_statement():
    gguf = parse_bytes(tiny_model_bytes(template=string("{% if messages ")))
    template = analyze_chat_template(gguf)
    assert template.status == "unbalanced-statement"


def test_chat_template_first_line_is_shortened():
    long_line = "{{ " + "x" * 200 + " }}"
    gguf = parse_bytes(tiny_model_bytes(template=string(long_line)))
    template = analyze_chat_template(gguf)
    assert template.first_line.endswith("...")
    assert len(template.first_line) <= 72


def test_chat_template_flags(tiny_model):
    template = analyze_chat_template(parse_bytes(tiny_model))
    assert template.expression_open == template.expression_close
    assert template.statement_open == template.statement_close


@pytest.mark.parametrize(
    ("pattern", "key", "expected"),
    [
        ("general", "general.name", True),
        ("general.name", "general.name", True),
        ("general.name", "general.names", True),
        ("tokenizer.ggml", "general.name", False),
        ("*.context_length", "llama.context_length", True),
        ("llama.*.head_count", "llama.attention.head_count", True),
    ],
)
def test_kv_prefix_matches(pattern, key, expected):
    assert kv_prefix_matches(pattern, key) is expected


def test_summarize_short_string():
    kv = parse_bytes(build_gguf(kvs=[("k", string("plain"))])).kvs[0]
    assert summarize_kv_value(kv) == '"plain"'


def test_summarize_long_string():
    kv = parse_bytes(build_gguf(kvs=[("k", string("y" * 100))])).kvs[0]
    text = summarize_kv_value(kv)
    assert text.endswith("(100 chars)")
    assert len(text) < 100


def test_summarize_multiline_string():
    kv = parse_bytes(build_gguf(kvs=[("k", string("line one\nline two\nline three"))])).kvs[0]
    text = summarize_kv_value(kv)
    assert "3 lines" in text


def test_summarize_array_is_elided():
    kv = parse_bytes(
        build_gguf(kvs=[("k", array(8, [string(f"token{i}") for i in range(20)]))])
    ).kvs[0]
    text = summarize_kv_value(kv)
    assert "20 items" in text
    assert "--full-arrays" in text


def test_summarize_array_full():
    kv = parse_bytes(build_gguf(kvs=[("k", array(6, [f32(0.5), f32(1.5)]))])).kvs[0]
    text = summarize_kv_value(kv, full_arrays=True)
    assert "[0.5, 1.5]" in text


def test_summarize_bool_and_int():
    gguf = parse_bytes(build_gguf(kvs=[("b", boolean(True)), ("n", u32(7))]))
    assert summarize_kv_value(gguf.kv_map["b"]) == "true"
    assert summarize_kv_value(gguf.kv_map["n"]) == "7"
