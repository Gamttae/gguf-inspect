# gguf-inspect

Look inside a GGUF model file in milliseconds — without loading the weights, without
llama.cpp, and without installing `gguf` or `numpy`.

One command tells you the architecture, the real parameter count, which tensor is quantized
how (and what share of the file each type eats), the context/embedding/head layout, whether
the chat template is present and balanced, and whether the file is actually complete.

```console
$ gguf-inspect examples/tiny-llama-demo-q4_k_m.gguf
examples/tiny-llama-demo-q4_k_m.gguf  (GGUF v3)

Model
  architecture        llama
  name                tiny-llama-demo (Q4_K_M)
  parameters          1,377,536  (~1.38M)
  context length      2,048
  embedding length    256
  feed-forward        512
  blocks              2
  attention heads     8 (kv 2)
  rope freq base      10000
  vocab size          512
  tokenizer           llama

File
  size                881.8 KiB
  tensor payload      868.2 KiB (21 tensors)
  header + table      13.5 KiB (32-byte alignment)
  metadata keys       21

Quantization
type   tensors   elements      bytes  byte share
Q4_K        11    950,272  522.0 KiB       60.1%
Q6_K         5    425,984  341.2 KiB       39.3%
F32          5      1,280    5.0 KiB        0.6%
total       21  1,377,536  868.2 KiB      100.0%
  weighted average: 5.16 bits per weight

Chat template
  ok  (2 lines, 169 chars)
  uses messages, add_generation_prompt
  first line: {% if messages %}{% for message in messages %}{{ message['role'] }}: ...
```

Python 3.9+. Standard library only. No API key, no network.

## Install

```bash
pip install git+https://github.com/Gamttae/gguf-inspect.git
```

Or run it from a checkout without installing: `python -m gguf_inspect model.gguf`.

## Why

A GGUF file is a header, a metadata key/value table and a tensor table followed by the
weights. Every question you have before running a model — *Is this really Q4_K_M? How much
of the file is the token embedding? Did the conversion keep the chat template? Is my download
truncated? What changed between these two quantizations?* — is answered by that header. You do
not need to read 4 GB of weights, and you should not need a C++ toolchain to read 24 bytes of
counts.

`gguf-inspect` parses only the container. A 40 GB file is inspected as fast as the OS can page
in its few megabytes of metadata.

## Split GGUF files

`llama.cpp`'s `gguf-split` writes a model as numbered shards
(`model-00001-of-00002.gguf`, ...). Each shard is a valid GGUF container that holds only its
share of the tensor table, so inspecting one shard alone reports a fraction of the model.
Point `gguf-inspect` at any shard and it finds its siblings in the same directory and reports
the whole model:

```console
$ gguf-inspect examples/tiny-llama-demo-q4_k_m-split-00001-of-00002.gguf
examples/tiny-llama-demo-q4_k_m-split-00001-of-00002.gguf  (GGUF v3)

Model
  architecture        llama
  name                tiny-llama-demo (Q4_K_M, split)
  parameters          1,377,536  (~1.38M)
  ...

File
  size                894.3 KiB
  tensor payload      868.2 KiB (21 tensors)
  header + table      26.1 KiB (32-byte alignment)
  metadata keys       24

Shards  (2 of 2 present)
#  file                                                   size  tensors  parameters
1  tiny-llama-demo-q4_k_m-split-00001-of-00002.gguf  467.2 KiB       12     754,432
2  tiny-llama-demo-q4_k_m-split-00002-of-00002.gguf  427.1 KiB        9     623,104
   total                                             894.3 KiB       21   1,377,536

Quantization
type   tensors   elements      bytes  byte share
Q4_K        11    950,272  522.0 KiB       60.1%
Q6_K         5    425,984  341.2 KiB       39.3%
F32          5      1,280    5.0 KiB        0.6%
total       21  1,377,536  868.2 KiB      100.0%
  weighted average: 5.16 bits per weight
```

- Merging is automatic when the file name matches `*-0000N-of-0000M.gguf`.
- `--no-shards` inspects only the shard you named, for when you want that one file's header.
- `--shards` (alias `--follow-shards`) asks for merging explicitly; on a name that is not a
  split shard it says so and reads the file alone.
- Missing shards do not hide the report: `1 of 3 shard(s) are missing (00002)` is printed and
  every total covers the present shards only.
- Metadata comes from the first present shard. A key that differs between shards, a duplicate
  tensor name, a mismatched `split.count` / `split.no`, or mixed GGUF versions produce a
  warning instead of silent arithmetic.
- `--json` carries a `shards` object with `total`, `present`, `missing` and a per-shard
  `size` / `tensors` / `parameters` breakdown.
- `diff` merges both sides, so `diff a-00001-of-00002.gguf b-00001-of-00003.gguf` compares two
  whole models and warns when their shard counts differ.

## Compare two files

```console
$ gguf-inspect diff tiny-llama-demo-q4_k_m.gguf tiny-llama-demo-q8_0.gguf
tiny-llama-demo-q4_k_m.gguf  ->  tiny-llama-demo-q8_0.gguf

Model
  architecture        llama -> llama
  parameters          1,377,536 -> 1,377,536
  file size           881.8 KiB -> 1.5 MiB
  bits per weight     5.16 -> 9.08

Metadata  (2 changed, 0 added, 0 removed)
   key                value
~  general.file_type  15  ->  7
~  general.name       "tiny-llama-demo (Q4_K_M)"  ->  "tiny-llama-demo (Q8_0)"

Quantization
type            before           after
Q8_0          0 B 0.0%   1.4 MiB 91.3%
Q4_K   522.0 KiB 60.1%        0 B 0.0%
Q6_K   341.2 KiB 39.3%        0 B 0.0%
F32       5.0 KiB 0.6%  133.0 KiB 8.7%
total        868.2 KiB         1.5 MiB

Tensors  (0 added, 0 removed, 16 changed)
   tensor                    change
~  blk.0.attn_k.weight       Q4_K [64, 256] -> Q8_0
~  blk.0.attn_v.weight       Q6_K [64, 256] -> F32
...
```

Use it to check that a re-quantization only retyped the tensors you meant to retype, to see
what a fine-tune changed in the metadata, or to confirm two mirrors of the "same" file are not
actually the same build.

## Inspect metadata and tensors

```console
$ gguf-inspect model.gguf --kv --kv-filter tokenizer
Metadata (8 of 21 keys), filter 'tokenizer'
key                              type                 value
tokenizer.ggml.model             string               "llama"
tokenizer.ggml.tokens            array<string>[512]   ["<unk>", "<s>", "</s>", "<0x00>", ... (512 items, --full-arrays to print)]
tokenizer.ggml.scores            array<float32>[512]  [0.0, -1.0, -2.0, -3.0, ... (512 items, --full-arrays to print)]
...
```

- `--kv-filter PREFIX` matches a key prefix, or an `fnmatch` pattern (`--kv-filter '*.context_length'`).
- `--full-arrays` prints tokenizer token/merge arrays in full instead of a preview.
- `--tensors` lists every tensor with its row-major shape, GGML type, element count and bytes.
- `--tensor-filter PATTERN` keeps tensor names containing the text or matching a glob
  (`--tensor-filter 'blk.0.*'`).
- `--limit N` caps the tensor listing (default 40, `0` for all).
- `--json` emits the same facts as a stable JSON document, including every metadata entry and
  tensor row. Large arrays have `"value": null` plus a `preview` unless you pass `--full-arrays`.

## Gate chat templates in CI

```bash
gguf-inspect model.gguf --check-template
```

| Exit code | Meaning |
| --- | --- |
| 0 | Header parsed, chat template present and structurally balanced |
| 1 | `tokenizer.chat_template` is missing or empty |
| 2 | Unreadable/invalid GGUF file, bad arguments, or the template has unbalanced `{{ }}` / `{% %}` |

A model that ships without a template silently falls back to whatever the runtime guesses;
this gate catches that before the model reaches users.

## What is read

- GGUF **v2 and v3** (v1 is retired and rejected with a clear message).
- All metadata value types `0..12`: `uint8/16/32/64`, `int8/16/32/64`, `float32/64`, `bool`,
  `string`, and arrays of those types.
- The full tensor info table: name, dimensions, GGML type and payload offset.
- `general.alignment` (default 32) is honoured when locating the tensor data.
- Split GGUF series (`*-00001-of-00002.gguf`) are merged into one view; when present,
  `split.no`, `split.count` and `split.tensors.count` are checked against the file names.

## Caveats and limits

- **Metadata only.** Tensor payloads are never read, hashed or validated. Two files with the
  same header and tensor table are reported as identical even if the weights differ.
- **Parameter count is the sum of every tensor's elements**, including `token_embd` and
  `output`. Some tools exclude the output layer; this one does not, and says so.
- **Shapes are row-major.** GGUF stores dimensions inner-first (`dims[0]` is contiguous), so
  `shape` reverses them into the shape PyTorch would print. `dims` in `--json` keeps file order.
- **Byte counts follow the GGML type table** as of llama.cpp's `ggml.h` (F32/F16, Q4_0…Q8_K,
  IQ1–IQ4, BF16, TQ1/TQ2, MXFP4, repacked Q4_0 layouts). Types removed from GGML (ids 4, 5) or
  newer than this table show as `UNKNOWN_n`; their bytes cannot be computed and the weighted
  bits-per-weight becomes unavailable instead of guessing.
- **`general.file_type` is printed as a raw integer.** llama.cpp's `llama_ftype` numbering has
  been renumbered over time, so mapping it to a name would sometimes lie. The tensor table is
  the authoritative quantization mix.
- **The chat template check is structural, not a Jinja parser.** It counts `{{`/`}}` and
  `{%`/`%}` and looks for `messages` / `add_generation_prompt`. A truncated template inside a
  string literal, or an unknown filter, is not detected.
- **Completeness warnings are heuristics.** A file shorter than the tensor table implies is
  flagged as probably truncated; a file padded with trailing bytes is not. Split files are
  merged automatically by name, and a missing shard is reported with totals limited to the
  present shards. A shard series renamed away from the `-0000N-of-0000M` pattern is not
  detected, although a `split.count` metadata key still triggers a warning.
- **Whole metadata tables are parsed in memory.** Tokenizer arrays of a 128k vocab cost a few
  megabytes; that is fine everywhere, but it is not a streaming API.
- Not a replacement for `llama.cpp`'s `gguf-dump`/`gguf-py` when you need to touch weights,
  convert models, or write GGUF files.

## Examples

`examples/tiny-llama-demo-q4_k_m.gguf` and `examples/tiny-llama-demo-q8_0.gguf` are synthetic
fixtures (zero-filled weights, real container layout) generated by:

```bash
python examples/make_examples.py
```

They exist so the output above is reproducible and the test-suite has something realistic to
point at. Do not try to run them as models.

The same command also writes `tiny-llama-demo-q4_k_m-split-00001-of-00002.gguf` and
`...-00002-of-00002.gguf`, a two-shard split of the Q4_K_M fixture, so the split-GGUF example
above can be re-run and diffed against the single-file build.

## License

MIT
