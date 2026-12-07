"""Human-oriented summary of a parsed GGUF file: model facts, quantization, chat template."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .reader import KV, GgufFile, ShardInfo

CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
TOKENS_KEY = "tokenizer.ggml.tokens"


@dataclass
class QuantGroup:
    """Every tensor of one GGML type, aggregated."""

    type_id: int
    type_name: str
    tensors: int
    elements: int
    nbytes: int
    byte_share: float
    tensor_share: float
    known: bool = True


@dataclass
class ChatTemplate:
    """Structural facts about ``tokenizer.chat_template`` (not a Jinja renderer)."""

    present: bool
    status: str
    chars: int = 0
    lines: int = 0
    first_line: str = ""
    detail: str = ""
    has_messages: bool = False
    has_generation_prompt: bool = False
    has_tools: bool = False
    expression_open: int = 0
    expression_close: int = 0
    statement_open: int = 0
    statement_close: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def analyze_chat_template(gguf: GgufFile) -> ChatTemplate:
    raw = gguf.get(CHAT_TEMPLATE_KEY)
    if raw is None:
        return ChatTemplate(
            present=False, status="missing", detail="tokenizer.chat_template is not set"
        )
    if not isinstance(raw, str):
        return ChatTemplate(
            present=False,
            status="missing",
            detail=f"tokenizer.chat_template is {type(raw).__name__}, not a string",
        )
    text = raw
    if not text.strip():
        return ChatTemplate(present=True, status="empty", detail="tokenizer.chat_template is empty")

    first_line = text.strip().splitlines()[0].strip()
    if len(first_line) > 72:
        first_line = first_line[:69] + "..."
    expr_open = text.count("{{")
    expr_close = text.count("}}")
    stmt_open = text.count("{%")
    stmt_close = text.count("%}")
    status = "ok"
    detail = ""
    if expr_open != expr_close:
        status = "unbalanced-expression"
        detail = f"{expr_open} '{{{{' vs {expr_close} '}}}}'"
    elif stmt_open != stmt_close:
        status = "unbalanced-statement"
        detail = f"{stmt_open} '{{%' vs {stmt_close} '%}}'"
    return ChatTemplate(
        present=True,
        status=status,
        chars=len(text),
        lines=len(text.splitlines()),
        first_line=first_line,
        detail=detail,
        has_messages="messages" in text,
        has_generation_prompt="add_generation_prompt" in text,
        has_tools="tools" in text,
        expression_open=expr_open,
        expression_close=expr_close,
        statement_open=stmt_open,
        statement_close=stmt_close,
    )


def quantization_groups(gguf: GgufFile) -> List[QuantGroup]:
    """Aggregate tensors by GGML type, largest byte share first."""
    by_type: Dict[int, List[Any]] = {}
    for tensor in gguf.tensors:
        by_type.setdefault(tensor.type_id, []).append(tensor)
    total_bytes = sum(t.nbytes or 0 for t in gguf.tensors)
    total_tensors = len(gguf.tensors) or 1
    groups: List[QuantGroup] = []
    for type_id, tensors in by_type.items():
        elements = sum(t.element_count for t in tensors)
        nbytes = sum(t.nbytes or 0 for t in tensors)
        groups.append(
            QuantGroup(
                type_id=type_id,
                type_name=tensors[0].type_name,
                tensors=len(tensors),
                elements=elements,
                nbytes=nbytes,
                byte_share=(nbytes / total_bytes) if total_bytes else 0.0,
                tensor_share=len(tensors) / total_tensors,
                known=tensors[0].nbytes is not None,
            )
        )
    groups.sort(key=lambda g: (-g.nbytes, g.type_name))
    return groups


def _head_count(value: Any) -> Optional[Any]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        if len(set(value)) == 1:
            return value[0]
        return tuple(value)
    return None


@dataclass
class ModelSummary:
    path: str
    version: int
    file_size: int
    tensor_count: int
    kv_count: int
    parameters: int
    architecture: Optional[str] = None
    name: Optional[str] = None
    context_length: Optional[int] = None
    embedding_length: Optional[int] = None
    feed_forward_length: Optional[int] = None
    block_count: Optional[int] = None
    head_count: Optional[Any] = None
    head_count_kv: Optional[Any] = None
    rope_freq_base: Optional[float] = None
    vocab_size: Optional[int] = None
    tokenizer_model: Optional[str] = None
    quant_groups: List[QuantGroup] = field(default_factory=list)
    bits_per_weight: Optional[float] = None
    payload_bytes: int = 0
    payload_available: int = 0
    header_bytes: int = 0
    alignment: int = 32
    chat_template: ChatTemplate = field(
        default_factory=lambda: ChatTemplate(present=False, status="missing")
    )
    warnings: List[str] = field(default_factory=list)
    unknown_types: List[str] = field(default_factory=list)
    shards: List[ShardInfo] = field(default_factory=list)
    shard_total: Optional[int] = None

    @property
    def is_sharded(self) -> bool:
        return bool(self.shards)

    @property
    def missing_shards(self) -> List[int]:
        return [shard.index for shard in self.shards if not shard.present]

    @property
    def present_shards(self) -> List[ShardInfo]:
        return [shard for shard in self.shards if shard.present]


def _arch(gguf: GgufFile) -> Optional[str]:
    value = gguf.get("general.architecture")
    return value if isinstance(value, str) and value else None


def summarize(gguf: GgufFile) -> ModelSummary:
    arch = _arch(gguf)

    def arch_int(suffix: str) -> Optional[int]:
        if arch is None:
            return None
        return gguf.get_int(f"{arch}.{suffix}")

    tokens = gguf.get(TOKENS_KEY)
    vocab_size = len(tokens) if isinstance(tokens, list) else None
    name = gguf.get("general.name")
    tokenizer_model = gguf.get("tokenizer.ggml.model")
    rope_base = None
    if arch is not None:
        raw_base = gguf.get(f"{arch}.rope.freq_base")
        if isinstance(raw_base, float):
            rope_base = raw_base
        elif isinstance(raw_base, int) and not isinstance(raw_base, bool):
            rope_base = float(raw_base)

    head_kv = None
    if arch is not None:
        head_kv = _head_count(gguf.get(f"{arch}.attention.head_count_kv"))

    groups = quantization_groups(gguf)
    payload = gguf.payload_bytes
    params = gguf.parameters
    bpw = (8.0 * payload / params) if params and not gguf.has_unknown_types else None

    unknown = sorted({t.type_name for t in gguf.tensors if t.nbytes is None})
    return ModelSummary(
        path=gguf.path,
        version=gguf.version,
        file_size=gguf.file_size,
        tensor_count=len(gguf.tensors),
        kv_count=len(gguf.kvs),
        parameters=params,
        architecture=arch,
        name=name if isinstance(name, str) else None,
        context_length=arch_int("context_length"),
        embedding_length=arch_int("embedding_length"),
        feed_forward_length=arch_int("feed_forward_length"),
        block_count=arch_int("block_count"),
        head_count=arch_int("attention.head_count"),
        head_count_kv=head_kv,
        rope_freq_base=rope_base,
        vocab_size=vocab_size,
        tokenizer_model=tokenizer_model if isinstance(tokenizer_model, str) else None,
        quant_groups=groups,
        bits_per_weight=bpw,
        payload_bytes=payload,
        payload_available=gguf.payload_available,
        header_bytes=gguf.header_bytes,
        alignment=gguf.alignment,
        chat_template=analyze_chat_template(gguf),
        warnings=list(gguf.warnings),
        unknown_types=unknown,
        shards=list(gguf.shards or []),
        shard_total=gguf.shard_total,
    )


def kv_prefix_matches(pattern: str, key: str) -> bool:
    """Match a metadata key by plain prefix or, when it contains wildcards, by fnmatch."""
    import fnmatch

    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatchcase(key, pattern)
    return key.startswith(pattern)


def summarize_kv_value(kv: KV, full_arrays: bool = False, max_items: int = 4) -> str:
    """One-line rendering of a metadata value; long arrays are elided unless ``full_arrays``."""
    value = kv.value
    if isinstance(value, str):
        if "\n" in value:
            lines = value.splitlines()
            head = lines[0].strip()
            if len(head) > 60:
                head = head[:57] + "..."
            return f'"{head}... ({len(lines)} lines, {len(value)} chars)"'
        if len(value) > 60:
            return f'"{value[:57]}..." ({len(value)} chars)'
        return f'"{value}"'
    if isinstance(value, list):
        if full_arrays:
            return f"[{', '.join(_short_item(item) for item in value)}]"
        if not value:
            return "[]"
        shown = ", ".join(_short_item(item) for item in value[:max_items])
        if len(value) > max_items:
            shown += f", ... ({len(value)} items, --full-arrays to print)"
        return f"[{shown}]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _short_item(item: Any) -> str:
    if isinstance(item, str):
        text = item.replace("\n", "\\n")
        if len(text) > 24:
            text = text[:21] + "..."
        return f'"{text}"'
    return str(item)
