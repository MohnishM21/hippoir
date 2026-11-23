"""Write a baseline system's ranking as a TREC run file (top 100 per query), for use with evaluate_run.py.

python src/export_run.py --system S2 --task T1 --split test   -> runs/S2_T1_test.trec
"""
import argparse

import numpy as np

from run_retrieval import ROOT, build_tasks, load, s1_bm25, s2_inquire, s3_minilm, s4_bge

SYSTEMS = {"S1": s1_bm25, "S2": s2_inquire, "S3": s3_minilm, "S4": s4_bge}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    ap.add_argument("--task", choices=["T1", "T2"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    a = ap.parse_args()
    d = load()
    t1, t2 = build_tasks(d)
    tasks = [q for q in (t1 if a.task == "T1" else t2) if q["split"] == a.split]
    docids = d["AssignmentId"].to_numpy()
    scores = SYSTEMS[a.system](d["story"].astype(str).tolist(), [q["query"] for q in tasks])
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    with open(out / f"{a.system}_{a.task}_{a.split}.trec", "w", encoding="utf-8", newline="\n") as f:
        for j, q in enumerate(tasks):
            s = scores[:, j].copy()
            s[q["exclude"]] = -np.inf
            top = np.argsort(-s)[:101]  # one spare, in case the query's own story is removed (T2)
            for r, i in enumerate(top, 1):
                f.write(f"{q['qid']} Q0 {docids[i]} {r} {s[i]:.6f} {a.system}\n")
