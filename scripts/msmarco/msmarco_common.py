"""Shared bits for the MS MARCO embedding scripts (weeks 5 and 6)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

# Default output folder: data/ of the repo (gitignored).
REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data" / "msmarco"

CORPUS_REPO = "BeIR/msmarco"
CORPUS_FILE = "corpus/corpus-00000-of-00001.parquet"
QUERIES_FILE = "queries/queries-00000-of-00001.parquet"
QRELS_REPO = "BeIR/msmarco-qrels"


@dataclass(frozen=True)
class ModelSpec:
    """A sentence-transformers model and the prefixes it was trained with."""

    name: str
    query_prefix: str
    passage_prefix: str


MODELS = {
    "bge": ModelSpec("BAAI/bge-base-en-v1.5",
                     "Represent this sentence for searching relevant passages: ", ""),
    "mpnet": ModelSpec("sentence-transformers/all-mpnet-base-v2", "", ""),
    "e5": ModelSpec("intfloat/e5-base-v2", "query: ", "passage: "),
}


def pick_device(requested: str = "auto") -> str:
    """mps if available (Apple GPU), else cpu."""
    import torch

    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


def write_fvecs_rows(f: BinaryIO, x: np.ndarray) -> None:
    """Appends rows in TEXMEX fvecs format: int32 dim, then dim float32."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    rows = np.empty((n, d + 1), dtype=np.float32)
    rows[:, 0] = np.frombuffer(struct.pack("<i", d), dtype=np.float32)[0]
    rows[:, 1:] = x
    f.write(rows.tobytes())


def read_fvecs(path: Path) -> np.ndarray:
    """Reads a whole fvecs file (for checks)."""
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    d = int(raw[0])
    return raw.reshape(-1, d + 1)[:, 1:].copy().view(np.float32)


def fvecs_rows(path: Path, dim: int) -> int:
    """Number of complete rows in an fvecs file."""
    return path.stat().st_size // (4 * (dim + 1)) if path.exists() else 0
