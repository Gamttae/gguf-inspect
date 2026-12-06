"""gguf-inspect: zero-dependency pure-Python GGUF v2/v3 inspector and diff CLI."""

from .errors import GgufError, NotGgufError, TruncatedFileError, UnsupportedVersionError
from .reader import KV, GgufFile, TensorInfo, parse_bytes, read_file
from .summary import ChatTemplate, ModelSummary, quantization_groups, summarize

__version__ = "0.1.0"

__all__ = [
    "ChatTemplate",
    "GgufError",
    "GgufFile",
    "KV",
    "ModelSummary",
    "NotGgufError",
    "TensorInfo",
    "TruncatedFileError",
    "UnsupportedVersionError",
    "__version__",
    "parse_bytes",
    "quantization_groups",
    "read_file",
    "summarize",
]
