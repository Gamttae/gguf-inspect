"""Tests for split-GGUF detection, merging, rendering and diffing."""

from __future__ import annotations

import json

import pytest
from conftest import (
    Tensor,
    build_gguf,
    string,
    tiny_model_bytes,
    tiny_model_kvs,
    tiny_model_tensors,
    u16,
)

from gguf_inspect.shards import discover_shards, read_model, split_name


def shard_tensors(part: int):
    tensors = tiny_model_tensors()
    if part == 1:
        return tensors[:2]
    return tensors[2:]


def split_bytes(
    part: int,
    total: int = 2,
    split_no: int | None = None,
    split_count: int | None = None,
    split_tensors: int | None = None,
    name: str = "tiny-llama-demo",
    tensors=None,
) -> bytes:
    extra = [
        ("split.no", u16(part - 1 if split_no is None else split_no)),
        ("split.count", u16(total if split_count is None else split_count)),
    ]
    if split_tensors is not None:
        extra.append(("split.tensors.count", u16(split_tensors)))
    return build_gguf(
        kvs=tiny_model_kvs(name=name, extra=extra),
        tensors=shard_tensors(part) if tensors is None else tensors,
    )


def write_split(
    tmp_path, total: int = 2, parts=(1, 2), prefix: str = "tiny", **kwargs
) -> dict:
    paths = {}
    for part in parts:
        path = tmp_path / f"{prefix}-{part:05d}-of-{total:05d}.gguf"
        path.write_bytes(split_bytes(part, total=total, **kwargs))
        paths[part] = str(path)
    return paths


def test_split_name_parsing():
    parsed = split_name("/models/tiny-00001-of-00002.gguf")
    assert parsed is not None
    stem, index, total, suffix, width = parsed
    assert stem == "/models/tiny"
    assert (index, total, suffix, width) == (1, 2, ".gguf", 5)


def test_split_name_accepts_uppercase_extension():
    assert split_name("model-00003-of-00012.GGUF") is not None


def test_split_name_rejects_plain_names():
    assert split_name("model.gguf") is None
    assert split_name("model-of-00002.gguf") is None
    assert split_name("model-00001-of-00002.gguf.bak") is None


def test_discover_shards_marks_missing_files(tmp_path):
    paths = write_split(tmp_path, total=3, parts=(1, 3))
    found = discover_shards(paths[1])
    assert found is not None
    assert found.total == 3
    assert [shard.index for shard in found.present] == [1, 3]
    assert [shard.index for shard in found.missing] == [2]
    assert found.is_complete is False


def test_discover_shards_returns_none_for_plain_file(tmp_path):
    path = tmp_path / "plain.gguf"
    path.write_bytes(tiny_model_bytes())
    assert discover_shards(str(path)) is None


def test_auto_merges_all_shards(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path)
    single = main([paths[2]])
    assert single == 0
    out = capsys.readouterr().out
    total_parameters = sum(
        tensor.dims[0] * tensor.dims[1] if len(tensor.dims) > 1 else tensor.dims[0]
        for tensor in tiny_model_tensors()
    )
    assert "Shards  (2 of 2 present)" in out
    assert "tiny-00001-of-00002.gguf" in out
    assert "2 of 2" in out
    assert f"parameters          {total_parameters:,}" in out


def test_merged_json_sums_shards(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path)
    assert main([paths[1], "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    expected_parameters = sum(tensor["elements"] for tensor in payload["tensors"])
    assert payload["header"]["tensor_count"] == 4
    assert payload["model"]["parameters"] == expected_parameters
    assert payload["shards"]["total"] == 2
    assert payload["shards"]["present"] == 2
    assert payload["shards"]["missing"] == []
    assert [entry["index"] for entry in payload["shards"]["files"]] == [1, 2]
    assert all(entry["present"] for entry in payload["shards"]["files"])


def test_plain_file_json_has_no_shards(tmp_path, capsys):
    from gguf_inspect.cli import main

    path = tmp_path / "plain.gguf"
    path.write_bytes(tiny_model_bytes())
    assert main([str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["shards"] is None


def test_no_shards_reads_one_shard_only(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path)
    assert main([paths[2], "--no-shards"]) == 0
    out = capsys.readouterr().out
    assert "Shards" not in out
    assert "72" in out  # shard 2 holds a quarter of the fixture parameters
    assert "4 tensors" not in out


def test_missing_shard_warns_and_reports_present_only(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path, total=3, parts=(1, 3))
    assert main([paths[1]]) == 0
    out = capsys.readouterr().out
    assert "Shards  (2 of 3 present)" in out
    assert "shard(s) 2 missing" in out
    assert "1 of 3 shard(s) are missing (00002)" in out
    assert "the model is incomplete" in out


def test_follow_shards_flag_is_an_alias(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path)
    assert main([paths[1], "--follow-shards"]) == 0
    assert "Shards  (2 of 2 present)" in capsys.readouterr().out


def test_follow_shards_on_plain_file_prints_a_note(tmp_path, capsys):
    from gguf_inspect.cli import main

    path = tmp_path / "plain.gguf"
    path.write_bytes(tiny_model_bytes())
    assert main([str(path), "--shards"]) == 0
    assert "not a split GGUF shard name" in capsys.readouterr().err


def test_split_count_metadata_mismatch_warns(tmp_path, capsys):
    from gguf_inspect.cli import main

    path = tmp_path / "tiny-00001-of-00002.gguf"
    path.write_bytes(split_bytes(1, total=2, split_count=4))
    (tmp_path / "tiny-00002-of-00002.gguf").write_bytes(split_bytes(2, total=2, split_count=4))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "split.count=4 but the file name declares 2 shard(s)" in out


def test_split_no_mismatch_warns(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path)
    (tmp_path / "tiny-00002-of-00002.gguf").write_bytes(
        split_bytes(2, total=2, split_no=5)
    )
    assert main([paths[1]]) == 0
    out = capsys.readouterr().out
    assert "split.no=5 but this is shard 2" in out


def test_split_tensors_count_mismatch_warns(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path, split_tensors=9)
    assert main([paths[1]]) == 0
    assert "split.tensors.count=9" in capsys.readouterr().out


def test_duplicate_tensor_across_shards_warns(tmp_path, capsys):
    from gguf_inspect.cli import main

    shared = [Tensor("shared.weight", (8, 8), 0)]
    first = tmp_path / "dup-00001-of-00002.gguf"
    second = tmp_path / "dup-00002-of-00002.gguf"
    first.write_bytes(split_bytes(1, total=2, tensors=shared))
    second.write_bytes(split_bytes(2, total=2, tensors=shared))
    assert main([str(first)]) == 0
    out = capsys.readouterr().out
    assert "tensor 'shared.weight' also appears in shard 1" in out


def test_metadata_difference_between_shards_warns(tmp_path, capsys):
    from gguf_inspect.cli import main

    first = tmp_path / "meta-00001-of-00002.gguf"
    second = tmp_path / "meta-00002-of-00002.gguf"
    first.write_bytes(split_bytes(1, total=2, name="before"))
    second.write_bytes(split_bytes(2, total=2, name="after"))
    assert main([str(first)]) == 0
    out = capsys.readouterr().out
    assert "metadata key 'general.name' differs from shard 1" in out


def test_version_mismatch_between_shards_warns(tmp_path, capsys):
    from gguf_inspect.cli import main

    first = tmp_path / "ver-00001-of-00002.gguf"
    second = tmp_path / "ver-00002-of-00002.gguf"
    first.write_bytes(split_bytes(1, total=2))
    second.write_bytes(
        build_gguf(
            kvs=tiny_model_kvs(extra=[("split.no", u16(1)), ("split.count", u16(2))]),
            tensors=shard_tensors(2),
            version=2,
        )
    )
    assert main([str(first)]) == 0
    out = capsys.readouterr().out
    assert "GGUF version v2 differs from shard 1 (v3)" in out


def test_read_model_merges_by_default(tmp_path):
    paths = write_split(tmp_path)
    merged = read_model(paths[2])
    assert merged.is_sharded is True
    assert merged.shard_total == 2
    assert len(merged.tensors) == 4
    assert merged.payload_available == sum(
        shard.payload_available for shard in merged.shards if shard.present
    )


def test_read_model_can_skip_merging(tmp_path):
    paths = write_split(tmp_path)
    single = read_model(paths[2], follow_shards=False)
    assert single.is_sharded is False
    assert len(single.tensors) == 2


def test_diff_merges_both_split_sets(tmp_path, capsys):
    from gguf_inspect.cli import main

    before_dir = tmp_path / "before"
    after_dir = tmp_path / "after"
    before_dir.mkdir()
    after_dir.mkdir()
    before = write_split(before_dir, prefix="a")
    after = write_split(after_dir, prefix="b")

    assert main(["diff", before[1], after[1]]) == 0
    out = capsys.readouterr().out
    assert "shards              2/2 -> 2/2" in out
    assert "0 added, 0 removed, 0 changed" in out


def test_diff_warns_when_shard_counts_differ(tmp_path, capsys):
    from gguf_inspect.cli import main

    before_dir = tmp_path / "b"
    before_dir.mkdir()
    before = write_split(before_dir, prefix="a")
    single_dir = tmp_path / "s"
    single_dir.mkdir()
    single = single_dir / "whole.gguf"
    single.write_bytes(tiny_model_bytes())
    assert main(["diff", before[1], str(single)]) == 0
    out = capsys.readouterr().out
    assert "shard counts differ: 2 vs single file" in out


def test_diff_json_carries_shards(tmp_path, capsys):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path)
    other = tmp_path / "other.gguf"
    other.write_bytes(tiny_model_bytes())
    assert main(["diff", paths[1], str(other), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["before"]["shards"]["total"] == 2
    assert payload["after"]["shards"] is None

def test_missing_metadata_key_warns(tmp_path, capsys):
    from gguf_inspect.cli import main

    first = tmp_path / "kv-00001-of-00002.gguf"
    second = tmp_path / "kv-00002-of-00002.gguf"
    first.write_bytes(split_bytes(1, total=2))
    kvs = tiny_model_kvs(extra=[("split.no", u16(1)), ("split.count", u16(2))])
    kvs = [pair for pair in kvs if pair[0] != "general.license"]
    second.write_bytes(
        build_gguf(
            kvs=kvs + [("general.license", string("mit"))],
            tensors=shard_tensors(2),
        )
    )
    assert main([str(first)]) == 0
    out = capsys.readouterr().out
    assert "metadata key 'general.license' is not present in shard 1" in out


def test_shard_index_beyond_total_is_handled(tmp_path):
    path = tmp_path / "weird-00005-of-00002.gguf"
    path.write_bytes(split_bytes(2, total=2))
    found = discover_shards(str(path))
    assert found is not None
    assert found.total == 5
    assert "shard index 5 is larger than the declared total 2" in found.warnings[0]


def test_tiny_shard_series_of_one_is_not_merged(tmp_path, capsys):
    from gguf_inspect.cli import main

    path = tmp_path / "solo-00001-of-00001.gguf"
    path.write_bytes(tiny_model_bytes())
    assert main([str(path)]) == 0
    assert "Shards" not in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["--no-shards", "--shards"])
def test_shard_flags_parse(tmp_path, capsys, flag):
    from gguf_inspect.cli import main

    paths = write_split(tmp_path)
    assert main([paths[1], flag]) == 0
    capsys.readouterr()
