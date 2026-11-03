"""Cause IDs (SPEC.md §7). Kept separate so compare, classify and fixes can all import them."""

from enum import Enum


class Cause(str, Enum):
    ENV = "ENV"
    DATA_WORKERS = "DATA_WORKERS"
    DATA_SHUFFLE = "DATA_SHUFFLE"
    SEEDING = "SEEDING"
    CUDNN_ALGO = "CUDNN_ALGO"
    ATOMIC_ACCUM = "ATOMIC_ACCUM"
    CUBLAS = "CUBLAS"
    UNKNOWN_OP = "UNKNOWN_OP"
    # Coarse data cause from triage, kept when the loader configuration doesn't say more.
    DATA = "DATA"
