"""Score a TREC-format run file on HippoIR with the paper's metric definitions.

A run line is:  qid Q0 docid rank score tag   (rank is ignored; documents are ordered by score, descending).

Tasks:
  T1, T2   link-based binary relevance (v1.0). For T2 the query's own story (docid == qid) is removed before scoring.
  T1OA     T1, other authors only (v1.1): every story by the query's author is removed (exclude_T1OA.tsv) and only
           linked stories by other workers are relevant. Submit at least the top 200 per query.
  T1H, T3  graded human relevance (v1.1; PROTOCOL_ADDENDUM_A.md): 50 T1 test queries and 20 topical queries.
           nDCG@10 with gain = grade (unjudged = 0), nDCG'@10 on condensed lists (unjudged removed),
           P@10 at grade >= 2, and the judged share of the top 10.

python src/evaluate_run.py run.trec --task T1 --split test
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark"
DISC = 1 / np.log2(np.arange(2, 12))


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


def read_graded(task):
    g = defaultdict(dict)
    for line in open(BENCH / f"qrels_{task}.trec", encoding="utf-8"):
        qid, _, docid, r = line.split()
        g[qid][docid] = int(r)
    return g


def read_exclude():
    ex = defaultdict(set)
    for line in list(open(BENCH / "exclude_T1OA.tsv", encoding="utf-8"))[1:]:
        qid, docid = line.rstrip("\n").split("\t")
        ex[qid].add(docid)
    return ex


def read_run(path):
    run = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        qid, _, docid, _, score, *_ = line.split()
        run[qid].append((float(score), docid))
    return {q: [d for _, d in sorted(v, key=lambda x: -x[0])] for q, v in run.items()}


def graded_rows(run, task):
    rows = []
    for q, J in sorted(read_graded(task).items()):
        ideal = sorted(J.values(), reverse=True)[:10]
        idcg = float(np.dot(ideal, DISC[:len(ideal)]))
        ranked = run.get(q, [])[:10]
        gains = np.array([J.get(d, 0) for d in ranked] + [0] * (10 - len(ranked)), dtype=float)
        cond = np.array([J[d] for d in run.get(q, []) if d in J][:10], dtype=float)
        rows.append({"qid": q, "ndcg10": gains @ DISC / idcg if idcg > 0 else np.nan,
                     "ndcg10_condensed": cond @ DISC[:len(cond)] / idcg if idcg > 0 else np.nan,
                     "p10": float((gains >= 2).mean()), "judged10": float(np.mean([d in J for d in ranked])) if ranked else 0.0})
    return rows


def link_rows(run, task, split):
    base = "T1" if task == "T1OA" else task
    rel, typed = read_qrels(task)
    excl = read_exclude() if task == "T1OA" else {}
    qids = [l.split("\t")[0] for l in list(open(BENCH / "splits.tsv", encoding="utf-8"))[1:]
            if l.split("\t")[1] == base and l.rstrip("\n").split("\t")[2] == split]
    if task == "T1OA":
        qids = [q for q in qids if q in rel]
    rows = []
    for q in qids:
        ranked = [d for d in run.get(q, []) if not (task == "T2" and d == q) and d not in excl.get(q, ())]
        R = rel[q]
        hits = np.array([d in R for d in ranked[:100]] + [False] * (100 - min(100, len(ranked))))
        ideal = (1 / np.log2(np.arange(2, 2 + min(len(R), 10)))).sum()
        first = np.flatnonzero(hits[:10])
        row = {"qid": q, "ndcg10": (hits[:10] / np.log2(np.arange(2, 12))).sum() / ideal,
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
    return rows


def per_query(run, task, split="test"):
    return graded_rows(run, task) if task in ("T1H", "T3") else link_rows(run, task, split)


def score(run, task, split="test"):
    rows = per_query(run, task, split)
    keys = sorted({k for r in rows for k in r if k != "qid"})
    return {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in keys}, len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--task", choices=["T1", "T2", "T1OA", "T1H", "T3"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test", help="T1, T2 and T1OA only")
    a = ap.parse_args()
    m, n = score(read_run(a.run), a.task, a.split)
    print(f"{a.task} {a.split if a.task not in ('T1H', 'T3') else ''}: {n} queries")
    for k, v in m.items():
        print(f"  {k:24s} {v:.4f}")
