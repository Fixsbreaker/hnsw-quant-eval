"""Resumable chunked embedding of MS MARCO passages or queries into fvecs.

Reads passages.parquet / queries.parquet written by fetch_msmarco.py,
embeds rows in chunks, L2-normalises them and appends them to an fvecs file
(int32 dim + dim float32 per row, same as hqe::read_fvecs). After every chunk the
file is flushed and fsynced, so the run can be stopped at any time (Ctrl+C,
reboot) and started again with the same command: it counts the complete rows
already in the file, drops a torn last row if any, and continues from there.

A sidecar <out>.json keeps the model and the source; a resume with another
model is refused. <out>.lock makes a second copy running on the same file exit
at once instead of appending to it in parallel.

Examples:
  python embed_msmarco.py --sample 20000                 # validation run, own file
  python embed_msmarco.py                                # 1M passages (resumable)
  python embed_msmarco.py --what queries --limit 10000   # 10k queries
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msmarco_common import DATA_DIR, MODELS, fvecs_rows, pick_device, write_fvecs_rows  # noqa: E402

DEFAULT_MODEL = "bge"


def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["passages", "queries"], default="passages")
    ap.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0, help="embed only the first N rows (0 = all)")
    ap.add_argument("--sample", type=int, default=0,
                    help="validation run on the first N rows into a separate *_sampleN file")
    ap.add_argument("--out", default="", help="output fvecs (default: data/msmarco/...)")
    ap.add_argument("--chunk", type=int, default=4096, help="rows per chunk between fsyncs")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="auto", help="auto, mps or cpu")
    args = ap.parse_args()

    src = DATA_DIR / f"{args.what}.parquet"
    table = pq.read_table(src, columns=["text"])
    total = table.num_rows
    n = min(total, args.sample or args.limit or total)
    if args.out:
        out = Path(args.out)
    else:
        tag = "base" if args.what == "passages" else "query"
        name = f"msmarco_{args.model}_{tag}_sample{n}.fvecs" if args.sample else \
               f"msmarco_{args.model}_{tag}_{n}.fvecs"
        out = DATA_DIR / name
    meta_path = out.with_suffix(out.suffix + ".json")
    lock = open(out.with_suffix(out.suffix + ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another run is writing {out}, stop it first")

    spec = MODELS[args.model]
    prefix = spec.passage_prefix if args.what == "passages" else spec.query_prefix
    meta = {"model": spec.name, "what": args.what, "source": str(src), "prefix": prefix,
            "rows": n, "normalized": True}
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("model") != spec.name or old.get("what") != args.what:
            sys.exit(f"{out} was started with {old.get('model')} / {old.get('what')}, refusing to mix")
    meta_path.write_text(json.dumps(meta, indent=1))

    from sentence_transformers import SentenceTransformer

    device = pick_device(args.device)
    model = SentenceTransformer(spec.name, device=device)
    get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dim = get_dim()

    done = fvecs_rows(out, dim)
    if out.exists() and out.stat().st_size != done * 4 * (dim + 1):
        os.truncate(out, done * 4 * (dim + 1))  # torn row from an interrupted write
        print(f"truncated a partial row at the end of {out}")
    if done >= n:
        extra = f" (more than the requested {n})" if done > n else ""
        print(f"{out}: already {done} rows{extra}, nothing to do")
        return
    print(f"{spec.name} on {device}, dim {dim}: {args.what} {done}..{n} -> {out}"
          + (f" (resuming at {done})" if done else ""), flush=True)

    texts = table.column("text")
    t_start = time.time()
    start_done = done
    with open(out, "ab") as f:
        while done < n:
            end = min(n, done + args.chunk)
            batch = [prefix + t for t in texts.slice(done, end - done).to_pylist()]
            x = model.encode(batch, batch_size=args.batch, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)
            write_fvecs_rows(f, x)
            f.flush()
            os.fsync(f.fileno())
            done = end
            el = time.time() - t_start
            rate = (done - start_done) / el
            print(f"{done}/{n} rows  {rate:.0f} rows/s  elapsed {fmt_time(el)}  "
                  f"ETA {fmt_time((n - done) / rate)}", flush=True)

    el = time.time() - t_start
    size = out.stat().st_size
    print(f"done: {done - start_done} rows in {fmt_time(el)} ({(done - start_done) / el:.1f} rows/s), "
          f"{out} is {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
