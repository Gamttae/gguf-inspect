#!/usr/bin/env python3
"""Generate the two synthetic GGUF fixtures used by the README examples.

These are *not* real model weights: the payload is zero-filled. They exist so that the README
output can be reproduced byte-for-byte and so that `gguf-inspect` has something to run on
without downloading a multi-gigabyte model. Run from the repository root:

    python examples/make_examples.py
"""

from __future__ import annotations

import os
import struct
import sys

# ggml_type id -> (block_size, type_size)
TYPES = {
    0: (1, 4),  # F32
    8: (32, 34),  # Q8_0
    12: (256, 144),  # Q4_K
    14: (256, 210),  # Q6_K
}
TYPE_IDS = {"F32": 0, "Q8_0": 8, "Q4_K": 12, "Q6_K": 14}

ALIGNMENT = 32


def string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def value(type_id: int, payload: bytes) -> bytes:
    return struct.pack("<I", type_id) + payload


def u32(number: int) -> bytes:
    return value(4, struct.pack("<I", number))


def u16(number: int) -> bytes:
    return value(2, struct.pack("<H", number))


def f32(number: float) -> bytes:
    return value(6, struct.pack("<f", number))


def strv(text: str) -> bytes:
    return value(8, string(text))


def array(elem_type: int, items) -> bytes:
    body = struct.pack("<I", elem_type) + struct.pack("<Q", len(items))
    body += b"".join(items)
    return value(9, body)


def nbytes(elements: int, type_name: str) -> int:
    block, size = TYPES[TYPE_IDS[type_name]]
    return -(-elements // block) * size


def model_tensors(quant: dict, vocab_size: int = 512):
    n_embd, n_ff, n_heads, n_heads_kv, n_blocks = 256, 512, 8, 2, 2
    head_dim = n_embd // n_heads

    tensors = [("token_embd.weight", (n_embd, vocab_size), quant["emb"])]
    for block in range(n_blocks):
        tensors.extend(
            [
                (f"blk.{block}.attn_norm.weight", (n_embd,), "F32"),
                (f"blk.{block}.attn_q.weight", (n_embd, n_embd), quant["attn"]),
                (f"blk.{block}.attn_k.weight", (n_embd, n_heads_kv * head_dim), quant["attn"]),
                (f"blk.{block}.attn_v.weight", (n_embd, n_heads_kv * head_dim), quant["v"]),
                (f"blk.{block}.attn_output.weight", (n_embd, n_embd), quant["attn"]),
                (f"blk.{block}.ffn_norm.weight", (n_embd,), "F32"),
                (f"blk.{block}.ffn_gate.weight", (n_embd, n_ff), quant["ffn"]),
                (f"blk.{block}.ffn_up.weight", (n_embd, n_ff), quant["ffn"]),
                (f"blk.{block}.ffn_down.weight", (n_ff, n_embd), quant["down"]),
            ]
        )
    tensors.append(("output_norm.weight", (n_embd,), "F32"))
    tensors.append(("output.weight", (n_embd, vocab_size), quant["output"]))
    return tensors, n_embd, n_ff, n_heads, n_heads_kv, n_blocks, 2048


def model_kvs(name: str, quant: dict, template: str, vocab_size: int = 512):
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(vocab_size - 3)]
    scores = [0.0] + [-float(i) for i in range(1, vocab_size)]
    token_types = [2, 3, 3] + [1] * (vocab_size - 3)
    return [
        ("general.architecture", strv("llama")),
        ("general.name", strv(name)),
        ("general.description", strv("Synthetic zero-filled fixture; not a real model.")),
        ("general.quantization_version", u32(2)),
        ("general.file_type", u32(15 if quant["emb"] == "Q4_K" else 7)),
        ("general.alignment", u32(ALIGNMENT)),
        ("llama.context_length", u32(2048)),
        ("llama.embedding_length", u32(256)),
        ("llama.feed_forward_length", u32(512)),
        ("llama.block_count", u32(2)),
        ("llama.attention.head_count", u32(8)),
        ("llama.attention.head_count_kv", u32(2)),
        ("llama.rope.freq_base", f32(10000.0)),
        ("tokenizer.ggml.model", strv("llama")),
        ("tokenizer.ggml.tokens", array(8, [string(t) for t in tokens])),
        ("tokenizer.ggml.scores", array(6, [struct.pack("<f", s) for s in scores])),
        (
            "tokenizer.ggml.token_type",
            array(5, [struct.pack("<i", t) for t in token_types]),
        ),
        ("tokenizer.ggml.bos_token_id", u32(1)),
        ("tokenizer.ggml.eos_token_id", u32(2)),
        ("tokenizer.ggml.unknown_token_id", u32(0)),
        ("tokenizer.chat_template", strv(template)),
    ]


def write_container(path: str, kvs, tensors) -> None:
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", len(kvs))
    for key, blob in kvs:
        header += string(key) + blob

    offset = 0
    payloads = []
    for tensor_name, dims, type_name in tensors:
        elements = 1
        for dim in dims:
            elements *= dim
        size = nbytes(elements, type_name)
        header += string(tensor_name)
        header += struct.pack("<I", len(dims))
        for dim in dims:
            header += struct.pack("<Q", dim)
        header += struct.pack("<I", TYPE_IDS[type_name])
        header += struct.pack("<Q", offset)
        offset += size
        payloads.append(b"\x00" * size)

    pad = (-len(header)) % ALIGNMENT
    header += b"\x00" * pad
    with open(path, "wb") as handle:
        handle.write(bytes(header))
        for payload in payloads:
            handle.write(payload)
    print(f"wrote {path} ({os.path.getsize(path):,} bytes)")


def build(path: str, name: str, quant: dict, template: str, vocab_size: int = 512) -> None:
    tensors, *_ = model_tensors(quant, vocab_size)
    kvs = model_kvs(name, quant, template, vocab_size)
    write_container(path, kvs, tensors)


def tensor_bytes(tensor) -> int:
    elements = 1
    for dim in tensor[1]:
        elements *= dim
    return nbytes(elements, tensor[2])


def build_split(
    prefix: str, name: str, quant: dict, template: str, total: int = 2, vocab_size: int = 512
) -> None:
    """Write a split GGUF series: every shard is a complete container of its own."""
    tensors, *_ = model_tensors(quant, vocab_size)
    grand_total = sum(tensor_bytes(tensor) for tensor in tensors)
    target = grand_total / total
    groups = [[] for _ in range(total)]
    part = 0
    running = 0
    for tensor in tensors:
        groups[part].append(tensor)
        running += tensor_bytes(tensor)
        if part < total - 1 and running >= target * (part + 1):
            part += 1
    for index, group in enumerate(groups, start=1):
        extra = [
            ("split.no", u16(index - 1)),
            ("split.count", u16(total)),
            ("split.tensors.count", u16(len(tensors))),
        ]
        kvs = model_kvs(name, quant, template, vocab_size) + extra
        path = f"{prefix}-{index:05d}-of-{total:05d}.gguf"
        write_container(path, kvs, group)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    template = (
        "{% if messages %}"
        "{% for message in messages %}"
        "{{ message['role'] }}: {{ message['content'] }}\n"
        "{% endfor %}"
        "{% endif %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    build(
        os.path.join(here, "tiny-llama-demo-q4_k_m.gguf"),
        "tiny-llama-demo (Q4_K_M)",
        {
            "emb": "Q4_K",
            "attn": "Q4_K",
            "v": "Q6_K",
            "ffn": "Q4_K",
            "down": "Q6_K",
            "output": "Q6_K",
        },
        template,
    )
    build(
        os.path.join(here, "tiny-llama-demo-q8_0.gguf"),
        "tiny-llama-demo (Q8_0)",
        {
            "emb": "Q8_0",
            "attn": "Q8_0",
            "v": "F32",
            "ffn": "Q8_0",
            "down": "Q8_0",
            "output": "Q8_0",
        },
        template,
    )
    build_split(
        os.path.join(here, "tiny-llama-demo-q4_k_m-split"),
        "tiny-llama-demo (Q4_K_M, split)",
        {
            "emb": "Q4_K",
            "attn": "Q4_K",
            "v": "Q6_K",
            "ffn": "Q4_K",
            "down": "Q6_K",
            "output": "Q6_K",
        },
        template,
        total=2,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
