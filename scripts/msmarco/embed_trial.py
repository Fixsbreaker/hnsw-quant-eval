"""Trial run: first 10 000 passages + first 1 000 queries with the chosen model.

Writes L2-normalised fvecs to hnsw-quant-eval/data/msmarco/:
  msmarco10k_base.fvecs, msmarco10k_query1k.fvecs
The resumable version for 1M passages is embed_msmarco.py.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

from msmarco_common import DATA_DIR, MODELS, pick_device, write_fvecs_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=sorted(MODELS), default="bge")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--nq", type=int, default=1_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    spec = MODELS[args.model]
    device = pick_device(args.device)
    model = SentenceTransformer(spec.name, device=device)
    jobs = [("passages", args.n, spec.passage_prefix, f"msmarco{args.n // 1000}k_base.fvecs"),
            ("queries", args.nq, spec.query_prefix, f"msmarco{args.n // 1000}k_query{args.nq // 1000}k.fvecs")]
    for what, n, prefix, name in jobs:
        texts = pq.read_table(DATA_DIR / f"{what}.parquet").slice(0, n)["text"].to_pylist()
        t0 = time.time()
        x = model.encode([prefix + t for t in texts], batch_size=args.batch, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
        sec = time.time() - t0
        with open(DATA_DIR / name, "wb") as f:
            write_fvecs_rows(f, x)
        norms = np.linalg.norm(x, axis=1)
        print(f"{what}: {x.shape[0]} x {x.shape[1]} on {device} in {sec:.1f} s ({x.shape[0] / sec:.0f}/s), "
              f"norms {norms.min():.6f}..{norms.max():.6f} -> {DATA_DIR / name}")


if __name__ == "__main__":
    main()
