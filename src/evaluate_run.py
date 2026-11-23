"""Score a TREC-format run file on HippoIR with the paper's metric definitions.

A run line is:  qid Q0 docid rank score tag   (rank is ignored; documents are ordered by score, descending).
For T2, the query's own story (docid == qid) is removed before scoring, as in the paper.

python src/evaluate_run.py run.trec --task T1 --split test
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark"


def read_qrels(task):
    rel, typed = defaultdict(set), defaultdict(dict)
    for line in open(BENCH / f"qrels_{task}.trec", encoding="utf-8"):
        qid, _, docid, r = line.split()
        if int(r) > 0:
            rel[qid].add(docid)
    if task == "T1":
        for line in list(open(BENCH / "qrels_T1_typed.tsv", encoding="utf-8"))[1:]:
            qid, docid, kind = line.rstrip("\n").split("\t")
            typed[qid][docid] = kind
    return rel, typed


def read_run(path):
    run = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        qid, _, docid, _, score, *_ = line.split()
        run[qid].append((float(score), docid))
    return {q: [d for _, d in sorted(v, key=lambda x: -x[0])] for q, v in run.items()}


def score(run, task, split):
    rel, typed = read_qrels(task)
    qids = [l.split("\t")[0] for l in list(open(BENCH / "splits.tsv", encoding="utf-8"))[1:]
            if l.split("\t")[1] == task and l.rstrip("\n").split("\t")[2] == split]
    rows = []
    for q in qids:
        ranked = [d for d in run.get(q, []) if not (task == "T2" and d == q)]
        R = rel[q]
        hits = np.array([d in R for d in ranked[:100]] + [False] * (100 - min(100, len(ranked))))
        ideal = (1 / np.log2(np.arange(2, 2 + min(len(R), 10)))).sum()
        first = np.flatnonzero(hits[:10])
        row = {"ndcg10": (hits[:10] / np.log2(np.arange(2, 12))).sum() / ideal,
               "mrr10": 1 / (first[0] + 1) if len(first) else 0.0,
               "recall10": hits[:10].sum() / len(R), "recall100": hits.sum() / len(R)}
        if task == "T1":
            top = set(ranked[:100])
            img = [d for d, k in typed[q].items() if k == "imagined"]
            same = [d for d, k in typed[q].items() if k != "imagined"]
            if img:
                row["recall100_imagined"] = np.mean([d in top for d in img])
            row["recall100_same_author"] = np.mean([d in top for d in same])
        rows.append(row)
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}, len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--task", choices=["T1", "T2"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    a = ap.parse_args()
    m, n = score(read_run(a.run), a.task, a.split)
    print(f"{a.task} {a.split}: {n} queries")
    for k, v in m.items():
        print(f"  {k:24s} {v:.4f}")
