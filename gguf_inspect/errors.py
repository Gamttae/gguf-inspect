"""Exception types raised while reading GGUF files."""


class GgufError(Exception):
    """Base class for every error gguf-inspect raises for a bad or unreadable file."""


class NotGgufError(GgufError):
    """The file does not start with the GGUF magic (or is compressed/zipped)."""


class UnsupportedVersionError(GgufError):
    """The magic matched but the version field is not a supported GGUF version."""


class TruncatedFileError(GgufError):
    """A read ran past the end of the file."""
