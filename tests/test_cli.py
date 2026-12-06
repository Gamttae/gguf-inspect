from __future__ import annotations

import json

import pytest
from conftest import (
    Tensor,
    array,
    build_gguf,
    string,
    tiny_model_bytes,
    tiny_model_kvs,
    tiny_model_tensors,
)

from gguf_inspect import __version__
from gguf_inspect.cli import main


@pytest.fixture()
def model_path(tmp_path, tiny_model):
    path = tmp_path / "tiny.gguf"
    path.write_bytes(tiny_model)
    return str(path)


@pytest.fixture()
def bare_model_path(tmp_path):
    path = tmp_path / "bare.gguf"
    path.write_bytes(build_gguf(kvs=tiny_model_kvs(), tensors=tiny_model_tensors()))
    return str(path)


def test_bare_path_runs_inspect(model_path, capsys):
    assert main([model_path]) == 0
    out = capsys.readouterr().out
    assert "GGUF v3" in out
    assert "architecture" in out
    assert "Quantization" in out


def test_explicit_inspect_command(model_path, capsys):
    assert main(["inspect", model_path]) == 0
    assert "Model" in capsys.readouterr().out


def test_json_output_is_valid(model_path, capsys):
    assert main([model_path, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool"] == "gguf-inspect"
    assert payload["version"] == __version__
    assert payload["gguf_version"] == 3
    assert payload["model"]["architecture"] == "llama"
    assert payload["header"]["tensor_count"] == 4
    assert len(payload["tensors"]) == 4
    assert payload["quantization"]["bits_per_weight"] > 0
    assert payload["chat_template"]["status"] == "ok"


def test_json_metadata_entries(model_path, capsys):
    assert main([model_path, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    tokens = [kv for kv in payload["kvs"] if kv["key"] == "tokenizer.ggml.tokens"][0]
    assert tokens["type"] == "array"
    assert tokens["element_type"] == "string"
    assert tokens["value"] == ["<unk>", "<s>", "</s>", "hello"]


def test_kv_listing(model_path, capsys):
    assert main([model_path, "--kv"]) == 0
    out = capsys.readouterr().out
    assert "Metadata" in out
    assert "general.architecture" in out
    assert '"llama"' in out


def test_kv_listing_is_off_by_default(model_path, capsys):
    assert main([model_path]) == 0
    assert "Metadata" not in capsys.readouterr().out


def test_kv_filter(model_path, capsys):
    assert main([model_path, "--kv-filter", "tokenizer"]) == 0
    out = capsys.readouterr().out
    assert "tokenizer.ggml.model" in out
    assert "general.architecture" not in out


def test_kv_filter_wildcard(model_path, capsys):
    assert main([model_path, "--kv-filter", "*.context_length"]) == 0
    out = capsys.readouterr().out
    assert "llama.context_length" in out
    assert "general.name" not in out


def test_kv_filter_that_matches_nothing(model_path, capsys):
    assert main([model_path, "--kv-filter", "nope"]) == 0
    assert "no metadata key matches" in capsys.readouterr().out


def test_long_array_is_summarized_and_full_arrays_expands_it(tmp_path, capsys):
    words = array(8, [string(f"tok{i:02d}") for i in range(12)])
    path = tmp_path / "tokens.gguf"
    path.write_bytes(
        build_gguf(
            kvs=tiny_model_kvs(extra=[("tokenizer.ggml.tokens", words)]),
            tensors=tiny_model_tensors(),
        )
    )
    assert main([str(path), "--kv-filter", "tokenizer.ggml.tokens"]) == 0
    summary = capsys.readouterr().out
    assert "12 items" in summary

    assert main([str(path), "--kv-filter", "tokenizer.ggml.tokens", "--full-arrays"]) == 0
    full = capsys.readouterr().out
    assert "tok11" in full


def test_tensor_listing(model_path, capsys):
    assert main([model_path, "--tensors"]) == 0
    out = capsys.readouterr().out
    assert "token_embd.weight" in out
    assert "Q4_K" in out
    assert "[4, 8]" in out


def test_tensor_filter(model_path, capsys):
    assert main([model_path, "--tensor-filter", "blk.0.*"]) == 0
    out = capsys.readouterr().out
    assert "blk.0.attn_q.weight" in out
    assert "token_embd.weight" not in out


def test_tensor_limit(model_path, capsys):
    assert main([model_path, "--tensors", "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "more tensor(s)" in out


def test_tensor_limit_zero_lists_all(model_path, capsys):
    assert main([model_path, "--tensors", "--limit", "0"]) == 0
    out = capsys.readouterr().out
    assert "blk.0.attn_norm.weight" in out
    assert "more tensor(s)" not in out


def test_check_template_passes(model_path, capsys):
    assert main([model_path, "--check-template"]) == 0
    assert "Chat template" in capsys.readouterr().out


def test_check_template_missing_fails_with_one(bare_model_path, capsys):
    assert main([bare_model_path, "--check-template"]) == 1
    captured = capsys.readouterr()
    assert "missing" in captured.err


def test_check_template_unbalanced_fails_with_two(tmp_path, capsys):
    path = tmp_path / "bad-template.gguf"
    path.write_bytes(tiny_model_bytes(template=string("{% if messages ")))
    assert main([str(path), "--check-template"]) == 2
    assert "unbalanced" in capsys.readouterr().err


def test_invalid_file_returns_two(tmp_path, capsys):
    path = tmp_path / "junk.gguf"
    path.write_bytes(b"not a gguf file at all, really")
    assert main([str(path)]) == 2
    captured = capsys.readouterr()
    assert "error" in captured.err
    assert "GGUF" in captured.err


def test_missing_file_returns_two(tmp_path, capsys):
    assert main([str(tmp_path / "nope.gguf")]) == 2
    assert "cannot read file" in capsys.readouterr().err


def test_diff_text(model_path, tmp_path, capsys):
    other = tmp_path / "other.gguf"
    other.write_bytes(tiny_model_bytes(extra=[("general.license", string("mit"))]))
    assert main(["diff", model_path, str(other)]) == 0
    out = capsys.readouterr().out
    assert "->" in out
    assert "Metadata" in out
    assert "general.license" in out


def test_diff_json(model_path, tmp_path, capsys):
    other = tmp_path / "other.gguf"
    other.write_bytes(tiny_model_bytes(extra=[("general.license", string("mit"))]))
    assert main(["diff", model_path, str(other), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool"] == "gguf-inspect"
    assert [change["key"] for change in payload["kv_changes"]] == ["general.license"]
    assert payload["architecture_changed"] is False


def test_diff_bad_file_returns_two(model_path, tmp_path, capsys):
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"nope")
    assert main(["diff", model_path, str(junk)]) == 2
    assert "error" in capsys.readouterr().err


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_help_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "gguf-inspect" in capsys.readouterr().out


def test_no_arguments_prints_help_and_fails(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_unknown_option_for_inspect_returns_two(model_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([model_path, "--nope"])
    assert excinfo.value.code == 2
    assert "error" in capsys.readouterr().err


def test_scalar_tensor_shape_is_listed(tmp_path, capsys):
    path = tmp_path / "scalar.gguf"
    path.write_bytes(build_gguf(tensors=[Tensor("scale", (), 0)]))
    assert main([str(path), "--tensors"]) == 0
    out = capsys.readouterr().out
    assert "scale" in out
    assert "[]" in out
