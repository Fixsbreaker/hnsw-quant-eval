"""Compares candidate 768-dim embedding models on MS MARCO.

For every model:
  * dimension
  * throughput (passages/s) on MPS over the whole sanity corpus and on CPU over
    the first --cpu-n passages
  * distribution of embedding norms before normalisation (all three models end
    with a Normalize layer in their sentence-transformers config; it is removed
    here to see the raw norms)
  * sanity retrieval: 200 dev queries, corpus = first --n passages + their
    relevant passages; MRR@10 and recall@10/@100 with cosine similarity

Needs fetch_msmarco.py to have been run. Prints a markdown table at the end.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Normalize

from msmarco_common import DATA_DIR, MODELS


def encode(model: SentenceTransformer, texts: list[str], device: str, bs: int) -> tuple[np.ndarray, float]:
    """Raw (not normalised) embeddings and wall time in seconds."""
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    x = model.encode(texts, batch_size=bs, device=device, convert_to_numpy=True,
                     normalize_embeddings=False, show_progress_bar=False)
    if device == "mps":
        torch.mps.synchronize()
    return x, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="bge,mpnet,e5")
    ap.add_argument("--n", type=int, default=10_000, help="distractor passages (first n)")
    ap.add_argument("--cpu-n", type=int, default=1000, help="passages for the CPU timing")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    passages = pq.read_table(DATA_DIR / "passages.parquet")
    sanity = pq.read_table(DATA_DIR / "sanity.parquet")
    head = passages.slice(0, args.n)
    extra = passages.filter(pc.is_in(passages["id"], value_set=sanity["pid"]))
    extra = extra.filter(pc.invert(pc.is_in(extra["id"], value_set=head["id"])))
    ids = head["id"].to_pylist() + extra["id"].to_pylist()
    texts = head["text"].to_pylist() + extra["text"].to_pylist()
    row_of = {pid: i for i, pid in enumerate(ids)}
    gold = np.array([row_of[p] for p in sanity["pid"].to_pylist()])
    queries = sanity["query"].to_pylist()
    print(f"sanity corpus: {len(texts)} passages, {len(queries)} queries")

    table = []
    for key in args.models.split(","):
        spec = MODELS[key]
        full = SentenceTransformer(spec.name, device="cpu")
        has_norm = any(isinstance(m, Normalize) for m in full)
        model = SentenceTransformer(modules=[m for m in full if not isinstance(m, Normalize)], device="cpu")
        dim = model.get_sentence_embedding_dimension()
        ptexts = [spec.passage_prefix + t for t in texts]
        qtexts = [spec.query_prefix + q for q in queries]

        model.to("mps")
        encode(model, ptexts[:256], "mps", args.batch)  # warm-up
        p, sec_mps = encode(model, ptexts, "mps", args.batch)
        q, _ = encode(model, qtexts, "mps", args.batch)
        model.to("cpu")
        _, sec_cpu = encode(model, ptexts[: args.cpu_n], "cpu", args.batch)

        norms = np.linalg.norm(p, axis=1)
        pn = p / norms[:, None]
        qn = q / np.linalg.norm(q, axis=1, keepdims=True)
        sims = qn @ pn.T
        rank = (sims > sims[np.arange(len(gold)), gold][:, None]).sum(axis=1)  # 0 = top-1
        mrr10 = float(np.mean(np.where(rank < 10, 1.0 / (rank + 1), 0.0)))
        row = dict(model=spec.name, dim=dim, normalize_layer=has_norm, max_seq=model.max_seq_length,
                   mps=len(ptexts) / sec_mps, cpu=args.cpu_n / sec_cpu,
                   nmin=norms.min(), nmean=norms.mean(), nmax=norms.max(), nstd=norms.std(),
                   mrr10=mrr10, r10=float(np.mean(rank < 10)), r100=float(np.mean(rank < 100)))
        table.append(row)
        print(row, flush=True)
        del model, full
        torch.mps.empty_cache()

    print("\n| model | dim | max_seq | MPS passages/s | CPU passages/s | norm min / mean / max (std) "
          "| MRR@10 | recall@10 | recall@100 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in table:
        print(f"| {r['model']} | {r['dim']} | {r['max_seq']} | {r['mps']:.0f} | {r['cpu']:.0f} "
              f"| {r['nmin']:.3f} / {r['nmean']:.3f} / {r['nmax']:.3f} ({r['nstd']:.3f}) "
              f"| {r['mrr10']:.3f} | {r['r10']:.3f} | {r['r100']:.3f} |")


if __name__ == "__main__":
    main()
