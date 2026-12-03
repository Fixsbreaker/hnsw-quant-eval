"""Downloads only the part of MS MARCO we need (BeIR/msmarco on Hugging Face).

Writes to hnsw-quant-eval/data/msmarco/:
  passages.parquet  first --passages passages of the corpus (id, text), file order
  queries.parquet   first --queries queries of the queries file (id, text)
  sanity.parquet    --sanity dev queries whose relevant passage is among the
                    passages above (query id, query text, passage id) for a
                    small retrieval check

The corpus parquet is 1.6 GB, but its first row group already holds passages
0..1048575, so only that row group (~180 MB) is read over HTTP.
"""

from __future__ import annotations

import argparse
import csv
import time

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

from msmarco_common import CORPUS_FILE, CORPUS_REPO, DATA_DIR, QRELS_REPO, QUERIES_FILE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passages", type=int, default=1_000_000)
    ap.add_argument("--queries", type=int, default=10_000)
    ap.add_argument("--sanity", type=int, default=200)
    ap.add_argument("--out", default=str(DATA_DIR))
    args = ap.parse_args()

    from pathlib import Path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()

    t0 = time.time()
    corpus = pq.ParquetFile(fs.open(f"datasets/{CORPUS_REPO}/{CORPUS_FILE}", "rb"))
    parts, have = [], 0
    for g in range(corpus.metadata.num_row_groups):
        if have >= args.passages:
            break
        t = corpus.read_row_group(g, columns=["_id", "text"])
        parts.append(t)
        have += t.num_rows
    passages = pa.concat_tables(parts).slice(0, args.passages).rename_columns(["id", "text"])
    pq.write_table(passages, out / "passages.parquet")
    print(f"passages: {passages.num_rows} in {time.time() - t0:.1f} s "
          f"(ids {passages['id'][0]}..{passages['id'][-1]})")

    t0 = time.time()
    queries_all = pq.read_table(fs.open(f"datasets/{CORPUS_REPO}/{QUERIES_FILE}", "rb"),
                                columns=["_id", "text"]).rename_columns(["id", "text"])
    queries = queries_all.slice(0, args.queries)
    pq.write_table(queries, out / "queries.parquet")
    print(f"queries: {queries.num_rows} of {queries_all.num_rows} in {time.time() - t0:.1f} s")

    # sanity set: dev queries whose relevant passage is inside our prefix
    qrels = hf_hub_download(QRELS_REPO, "dev.tsv", repo_type="dataset")
    in_prefix = set(passages["id"].to_pylist())
    pos: dict[str, str] = {}
    with open(qrels) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["corpus-id"] in in_prefix and row["query-id"] not in pos:
                pos[row["query-id"]] = row["corpus-id"]
    qtext = dict(zip(queries_all["id"].to_pylist(), queries_all["text"].to_pylist()))
    rows = [(q, qtext[q], p) for q, p in pos.items() if q in qtext][: args.sanity]
    sanity = pa.table({"qid": [r[0] for r in rows], "query": [r[1] for r in rows],
                       "pid": [r[2] for r in rows]})
    pq.write_table(sanity, out / "sanity.parquet")
    print(f"sanity: {sanity.num_rows} dev queries (of {len(pos)} with a relevant passage in the prefix)")


if __name__ == "__main__":
    main()
