"""GGML tensor type table (block sizes and byte sizes) used by GGUF files.

The numbers mirror ``ggml_type`` in llama.cpp's ``ggml/include/ggml.h``: a type is stored in
blocks of ``block_size`` elements, and each block occupies ``type_size`` bytes. Byte counts
for a tensor are therefore ``ceil(elements / block_size) * type_size``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class GgmlType:
    """One entry of the GGML type table."""

    id: int
    name: str
    block_size: int
    type_size: int

    def nbytes(self, elements: int) -> int:
        """Bytes needed to store ``elements`` values of this type."""
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        blocks = -(-elements // self.block_size)  # ceil division
        return blocks * self.type_size

    def bits_per_weight(self) -> float:
        return 8.0 * self.type_size / self.block_size


_TABLE = (
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (31, "Q4_0_4_4", 32, 18),
    (32, "Q4_0_4_8", 32, 18),
    (33, "Q4_0_8_8", 32, 18),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (36, "MXFP4", 32, 17),
)

GGML_TYPES: Dict[int, GgmlType] = {entry[0]: GgmlType(*entry) for entry in _TABLE}


def lookup(type_id: int) -> Optional[GgmlType]:
    """Return the table entry for ``type_id``, or ``None`` for an unknown id."""
    return GGML_TYPES.get(type_id)


def type_name(type_id: int) -> str:
    entry = GGML_TYPES.get(type_id)
    return entry.name if entry is not None else f"UNKNOWN_{type_id}"


def nbytes_for(elements: int, type_id: int) -> Optional[int]:
    """Stored byte size for ``elements`` values, or ``None`` when the type is unknown."""
    entry = GGML_TYPES.get(type_id)
    if entry is None:
        return None
    return entry.nbytes(elements)
