from __future__ import annotations

import os

from gguf_inspect import read_file, read_model
from gguf_inspect.diff import diff_models
from gguf_inspect.summary import summarize

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
Q4 = os.path.join(EXAMPLES, "tiny-llama-demo-q4_k_m.gguf")
Q8 = os.path.join(EXAMPLES, "tiny-llama-demo-q8_0.gguf")
SPLIT_1 = os.path.join(EXAMPLES, "tiny-llama-demo-q4_k_m-split-00001-of-00002.gguf")
SPLIT_2 = os.path.join(EXAMPLES, "tiny-llama-demo-q4_k_m-split-00002-of-00002.gguf")


def test_example_files_are_committed():
    assert os.path.getsize(Q4) > 1000
    assert os.path.getsize(Q8) > 1000


def test_q4_example_summary():
    summary = summarize(read_file(Q4))
    assert summary.architecture == "llama"
    assert summary.version == 3
    assert summary.tensor_count == 21
    assert summary.context_length == 2048
    assert summary.chat_template.ok is True
    assert 4.0 < summary.bits_per_weight < 7.0
    assert {group.type_name for group in summary.quant_groups} == {"Q4_K", "Q6_K", "F32"}


def test_q8_example_is_bigger_and_higher_bpw():
    q4 = summarize(read_file(Q4))
    q8 = summarize(read_file(Q8))
    assert q8.file_size > q4.file_size
    assert q8.bits_per_weight > q4.bits_per_weight


def test_diff_of_examples_retypes_tensors():
    diff = diff_models(read_file(Q4), read_file(Q8))
    assert diff.architecture_changed is False
    assert diff.added_kv == []
    assert any(change.kind == "retyped" for change in diff.tensor_changes)
    assert len(diff.tensor_changes) == 16


def test_example_payload_is_complete():
    gguf = read_file(Q4)
    assert gguf.payload_available >= gguf.payload_bytes
    assert gguf.warnings == []


def test_split_example_files_are_committed():
    assert os.path.getsize(SPLIT_1) > 1000
    assert os.path.getsize(SPLIT_2) > 1000


def test_split_examples_merge_to_the_single_file():
    merged = read_model(SPLIT_1)
    single = read_file(Q4)
    assert merged.is_sharded is True
    assert merged.shard_total == 2
    assert [shard.index for shard in merged.shards] == [1, 2]
    assert merged.parameters == single.parameters
    assert merged.payload_bytes == single.payload_bytes
    assert len(merged.tensors) == len(single.tensors)
    assert merged.warnings == []


def test_each_split_example_is_complete_on_its_own():
    for path in (SPLIT_1, SPLIT_2):
        gguf = read_file(path)
        assert gguf.payload_available >= gguf.payload_bytes
        assert gguf.warnings == []
