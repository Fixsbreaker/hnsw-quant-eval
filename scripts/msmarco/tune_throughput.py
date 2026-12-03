"""Throughput of the chosen model on this Mac for a few settings.

Measures passages/s over the first --n passages for batch size, max_seq_length
and fp16 on MPS, plus token-length statistics (how many passages would be cut by
a shorter max_seq_length). Also checks that fp16 embeddings stay close to fp32.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msmarco_common import DATA_DIR, MODELS  # noqa: E402


def run(model: SentenceTransformer, texts: list[str], bs: int) -> tuple[np.ndarray, float]:
    torch.mps.synchronize()
    t0 = time.time()
    x = model.encode(texts, batch_size=bs, convert_to_numpy=True, normalize_embeddings=True,
                     show_progress_bar=False)
    torch.mps.synchronize()
    return x, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="bge")
    ap.add_argument("--n", type=int, default=4096)
    args = ap.parse_args()
    spec = MODELS[args.model]
    texts = [spec.passage_prefix + t for t in
             pq.read_table(DATA_DIR / "passages.parquet").slice(0, args.n)["text"].to_pylist()]

    model = SentenceTransformer(spec.name, device="mps")
    lens = np.array([len(model.tokenizer(t)["input_ids"]) for t in texts])
    print(f"tokens per passage (n={len(texts)}): mean {lens.mean():.1f}, p50 {np.median(lens):.0f}, "
          f"p99 {np.percentile(lens, 99):.0f}, max {lens.max()}, >256: {(lens > 256).sum()}, "
          f">512: {(lens > 512).sum()}")

    run(model, texts[:256], 64)  # warm-up
    ref, sec = run(model, texts, 64)
    print(f"fp32 max_seq 512 batch 64: {len(texts) / sec:.1f}/s")
    for bs in (32, 128, 256):
        _, sec = run(model, texts, bs)
        print(f"fp32 max_seq 512 batch {bs}: {len(texts) / sec:.1f}/s")
    model.max_seq_length = 256
    x, sec = run(model, texts, 128)
    print(f"fp32 max_seq 256 batch 128: {len(texts) / sec:.1f}/s, "
          f"min cos to max_seq 512: {np.min(np.sum(x * ref, axis=1)):.6f}")
    model.max_seq_length = 512
    model.half()
    run(model, texts[:256], 64)
    for bs in (64, 128):
        x, sec = run(model, texts, bs)
        cos = np.sum(x.astype(np.float32) * ref, axis=1)
        print(f"fp16 max_seq 512 batch {bs}: {len(texts) / sec:.1f}/s, cos to fp32 min {cos.min():.6f} "
              f"mean {cos.mean():.6f}")


if __name__ == "__main__":
    main()
