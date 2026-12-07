"""gguf-inspect: zero-dependency pure-Python GGUF v2/v3 inspector and diff CLI."""

from .errors import GgufError, NotGgufError, TruncatedFileError, UnsupportedVersionError
from .reader import KV, GgufFile, ShardInfo, TensorInfo, parse_bytes, read_file
from .shards import ShardSet, discover_shards, merge_shard_set, read_model, split_name
from .summary import ChatTemplate, ModelSummary, quantization_groups, summarize

__version__ = "0.1.1"

__all__ = [
    "ChatTemplate",
    "GgufError",
    "GgufFile",
    "KV",
    "ModelSummary",
    "NotGgufError",
    "ShardInfo",
    "ShardSet",
    "TensorInfo",
    "TruncatedFileError",
    "UnsupportedVersionError",
    "__version__",
    "discover_shards",
    "merge_shard_set",
    "parse_bytes",
    "quantization_groups",
    "read_file",
    "read_model",
    "split_name",
    "summarize",
]
