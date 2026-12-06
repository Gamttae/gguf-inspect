from __future__ import annotations

import pytest
from conftest import (
    DEFAULT_TEMPLATE,
    Tensor,
    build_gguf,
    string,
    tiny_model_bytes,
    tiny_model_kvs,
    tiny_model_tensors,
    u32,
    u64,
)

from gguf_inspect import parse_bytes
from gguf_inspect.diff import diff_models


def test_identical_files_have_no_differences(tiny_model):
    gguf = parse_bytes(tiny_model)
    diff = diff_models(gguf, parse_bytes(tiny_model))
    assert diff.has_differences() is False
    assert diff.kv_changes == []
    assert diff.tensor_changes == []


def test_architecture_change(tiny_model):
    before = parse_bytes(tiny_model)
    after = parse_bytes(
        build_gguf(kvs=[("general.architecture", string("qwen2"))], tensors=tiny_model_tensors())
    )
    diff = diff_models(before, after)
    assert diff.architecture_changed is True


def test_metadata_added_and_removed(tiny_model):
    before = parse_bytes(tiny_model)
    after = parse_bytes(
        build_gguf(
            kvs=tiny_model_kvs(
                template=string(DEFAULT_TEMPLATE),
                extra=[("general.license", string("apache-2.0"))],
            ),
            tensors=tiny_model_tensors(),
        )
    )
    diff = diff_models(before, after)
    assert [c.key for c in diff.added_kv] == ["general.license"]
    assert diff.removed_kv == []

    reverse = diff_models(after, before)
    assert [c.key for c in reverse.removed_kv] == ["general.license"]


def test_metadata_value_change(tiny_model):
    before = parse_bytes(tiny_model)
    after = parse_bytes(
        build_gguf(kvs=tiny_model_kvs(name="renamed"), tensors=tiny_model_tensors())
    )
    diff = diff_models(before, after)
    changes = {c.key: c for c in diff.changed_kv}
    assert "general.name" in changes
    assert changes["general.name"].before == '"tiny-llama-demo"'
    assert changes["general.name"].after == '"renamed"'


def test_metadata_type_change_is_a_change(tiny_model):
    before = parse_bytes(tiny_model)
    after = parse_bytes(
        build_gguf(
            kvs=tiny_model_kvs(extra=[("llama.context_length", u64(4096))]),
            tensors=tiny_model_tensors(),
        )
    )
    diff = diff_models(before, after)
    assert "llama.context_length" in {c.key for c in diff.changed_kv}


def test_tensor_added_and_removed(tiny_model):
    before = parse_bytes(tiny_model)
    tensors = tiny_model_tensors() + [Tensor("output.weight", (8, 4), 14)]
    after = parse_bytes(build_gguf(kvs=tiny_model_kvs(), tensors=tensors))
    diff = diff_models(before, after)
    assert [c.name for c in diff.tensor_changes if c.kind == "added"] == ["output.weight"]

    reverse = diff_models(after, before)
    assert [c.name for c in reverse.tensor_changes if c.kind == "removed"] == ["output.weight"]


def test_tensor_retyped(tiny_model):
    before = parse_bytes(tiny_model)
    tensors = [Tensor("token_embd.weight", (8, 4), 8)]
    after = parse_bytes(build_gguf(kvs=tiny_model_kvs(), tensors=tensors))
    diff = diff_models(before, after)
    retyped = [c for c in diff.tensor_changes if c.name == "token_embd.weight"]
    assert retyped[0].kind == "retyped"
    assert retyped[0].before_type == "Q4_K"
    assert retyped[0].after_type == "Q8_0"


def test_tensor_reshaped(tiny_model):
    before = parse_bytes(tiny_model)
    tensors = [Tensor("token_embd.weight", (16, 2), 12)]
    after = parse_bytes(build_gguf(kvs=tiny_model_kvs(), tensors=tensors))
    diff = diff_models(before, after)
    changed = [c for c in diff.tensor_changes if c.name == "token_embd.weight"][0]
    assert changed.kind == "reshaped"
    assert changed.before_shape == "[4, 8]"
    assert changed.after_shape == "[2, 16]"


def test_quantization_deltas(tiny_model):
    before = parse_bytes(tiny_model)
    tensors = [Tensor("w", (8, 8), 8), Tensor("b", (8,), 0)]
    after = parse_bytes(build_gguf(kvs=tiny_model_kvs(), tensors=tensors))
    diff = diff_models(before, after)
    by_type = {delta.type_name: delta for delta in diff.quant_deltas}
    assert by_type["Q8_0"].before_bytes == 0
    assert by_type["Q8_0"].after_bytes > 0
    assert by_type["Q4_K"].after_share == 0.0


def test_version_mismatch_is_warned(tiny_model):
    before = parse_bytes(tiny_model)
    after = parse_bytes(tiny_model_bytes(version=2))
    diff = diff_models(before, after)
    assert any("GGUF versions differ" in warning for warning in diff.warnings)


def test_warnings_are_merged_without_duplicates(tiny_model):
    kvs = tiny_model_kvs()
    kvs.append(("general.alignment", u32(48)))
    before = parse_bytes(build_gguf(kvs=kvs, tensors=tiny_model_tensors()))
    after = parse_bytes(build_gguf(kvs=kvs, tensors=tiny_model_tensors()))
    diff = diff_models(before, after)
    assert len(diff.warnings) == len(set(diff.warnings))
    assert any("power of two" in warning for warning in diff.warnings)


def test_retyped_property_lists_changed_tensors(tiny_model):
    before = parse_bytes(tiny_model)
    tensors = [Tensor("token_embd.weight", (8, 4), 8)]
    after = parse_bytes(build_gguf(kvs=tiny_model_kvs(), tensors=tensors))
    diff = diff_models(before, after)
    assert len(diff.retyped_tensors) == 1


@pytest.mark.parametrize("field", ["before", "after"])
def test_diff_keeps_both_summaries(tiny_model, field):
    diff = diff_models(parse_bytes(tiny_model), parse_bytes(tiny_model))
    summary = getattr(diff, field)
    assert summary.architecture == "llama"
    assert summary.parameters > 0
