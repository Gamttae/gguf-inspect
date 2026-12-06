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


def build(path: str, name: str, quant: dict, template: str, vocab_size: int = 512) -> None:
    n_embd, n_ff, n_heads, n_heads_kv, n_blocks, n_ctx = 256, 512, 8, 2, 2, 2048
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

    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(vocab_size - 3)]
    scores = [0.0] + [-float(i) for i in range(1, vocab_size)]
    token_types = [2, 3, 3] + [1] * (vocab_size - 3)

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", 21)

    kvs = [
        ("general.architecture", strv("llama")),
        ("general.name", strv(name)),
        ("general.description", strv("Synthetic zero-filled fixture; not a real model.")),
        ("general.quantization_version", u32(2)),
        ("general.file_type", u32(15 if quant["emb"] == "Q4_K" else 7)),
        ("general.alignment", u32(ALIGNMENT)),
        ("llama.context_length", u32(n_ctx)),
        ("llama.embedding_length", u32(n_embd)),
        ("llama.feed_forward_length", u32(n_ff)),
        ("llama.block_count", u32(n_blocks)),
        ("llama.attention.head_count", u32(n_heads)),
        ("llama.attention.head_count_kv", u32(n_heads_kv)),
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
