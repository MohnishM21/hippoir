"""Judgment pools and personal offline labelling files (PROTOCOL_ADDENDUM_A.md section 2).

Pooled systems: S1, S4, S5, S6, S7-S11.
- Part A: 50 random T1 test queries, plus every linked story.
- Part B: the frozen T3 topics.
- Depth: the largest k in (10, 8, 6, 5, 4, 3) whose pool fits the budget (A 750, B 450 pairs per annotator).

The depth rule uses pool sizes only, never relevance.

Outputs:
- labelling/pools_<stage>.json: identifiers only; safe to publish.
- labelling/local/HippoIR_labelling_<stage>_<A1|A2>.html: contains Hippocorpus text, git-ignored, for the two annotators only.

python src/build_pools.py --stage pilot   (4 development T1 queries + 2 pilot topics, depth 5; never evaluated)
python src/build_pools.py --stage main    (needs the T1 test runs and benchmark/topics_T3.tsv)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_run import read_run
from run_addendum import RUNS, score_systems, write_run
from run_retrieval import ROOT, build_tasks, load

POOLED = ["S1", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"]
DEPTHS = (10, 8, 6, 5, 4, 3)
BUDGET = {"A": 750, "B": 450}
N_PART_A = 50  # T1H queries (Addendum A, section 2.1)
LAB = ROOT / "labelling"
ANNOTATORS = ("A1", "A2")


def topk(scores, k):
    return list(np.argsort(-scores)[:k])


def pool_sizes(rankings, linked, qids):
    """rankings[s][qid] = ranked docids; linked[qid] = docids always included. Returns {k: (size, pools)}."""
    out = {}
    for k in DEPTHS:
        pools = {q: sorted(set(linked.get(q, [])) | {d for s in rankings for d in rankings[s][q][:k]}) for q in qids}
        out[k] = (sum(len(v) for v in pools.values()), pools)
    return out


def choose(sizes, budget):
    for k in DEPTHS:
        if sizes[k][0] <= budget:
            return k
    return DEPTHS[-1]


def rank_with_systems(d, texts, qids, task, split, save_runs=False, extra=()):
    docs, docids = d["story"].astype(str).tolist(), d["AssignmentId"].to_numpy()
    sc = score_systems(docs, texts, POOLED + list(extra), with_s5=True,
                       report=lambda n, s: print(f"  {task} {n}: {s:.0f} s", flush=True))
    if save_runs:
        tasks = [{"qid": q, "exclude": []} for q in qids]
        for name, s in sc.items():
            write_run(RUNS / f"{name}_{task}_{split}.trec", s, tasks, docids, exclude=False)
    return {name: {q: [docids[i] for i in topk(s[:, j], 10)] for j, q in enumerate(qids)} for name, s in sc.items()
            if name in POOLED}


def personal_file(stage, parts, d, query_text, annotator, seed):
    text = dict(zip(d["AssignmentId"], d["story"].astype(str)))
    rng = np.random.default_rng(seed)
    pool = {"annotator": annotator, "pool_id": f"{stage}-v1", "parts": []}
    for part, (pools, same_event) in parts.items():
        qids = list(pools)
        rng.shuffle(qids)
        qs = []
        for q in qids:
            items = list(pools[q])
            rng.shuffle(items)
            qs.append({"qid": q, "query": query_text[q], "items": [{"docid": i, "text": text[i]} for i in items]})
        pool["parts"].append({"part": part, "same_event": same_event, "queries": qs})
    html = (LAB / "annotate_template.html").read_text(encoding="utf-8")
    js = lambda x: json.dumps(x, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
    html = html.replace("/*__POOL__*/null", js(pool)).replace('/*__GUIDE__*/""',
                                                               js((LAB / "GUIDELINES.md").read_text(encoding="utf-8")))
    out = LAB / "local" / f"HippoIR_labelling_{stage}_{annotator}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out, sum(len(q["items"]) for p in pool["parts"] for q in p["queries"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "main"], required=True)
    a = ap.parse_args()
    d = load()
    t1, _ = build_tasks(d)
    doc2id = d["AssignmentId"].to_numpy()
    q1 = {q["qid"]: q for q in t1}
    linked = {q["qid"]: [doc2id[i] for i in q["relevant"]] for q in t1}
    query_text = {q["qid"]: q["query"] for q in t1}
    record = {"stage": a.stage, "created": time.strftime("%Y-%m-%d %H:%M"), "pooled_systems": POOLED, "parts": {}}

    if a.stage == "pilot":
        dev = sorted(q for q, v in q1.items() if v["split"] == "dev")
        qa = list(np.random.default_rng(20261213).choice(dev, 4, replace=False))
        topics = pd.read_csv(LAB / "pilot_topics.tsv", sep="\t")
        query_text.update(dict(zip(topics["qid"], topics["text"])))
        ra = rank_with_systems(d, [query_text[q] for q in qa], qa, "T1", "pilot")
        rb = rank_with_systems(d, list(topics["text"]), list(topics["qid"]), "P3", "pilot")
        pa = pool_sizes(ra, linked, qa)[5][1]
        pb = pool_sizes(rb, {}, list(topics["qid"]))[5][1]
        record["parts"] = {"A": {"k": 5, "queries": pa}, "B": {"k": 5, "queries": pb}}
        parts = {"A": (pa, True), "B": (pb, False)}
    else:
        test = sorted(q for q, v in q1.items() if v["split"] == "test")
        qa = sorted(np.random.default_rng(20261212).choice(test, N_PART_A, replace=False).tolist())
        topics_path = ROOT / "benchmark" / "topics_T3.tsv"
        if not topics_path.exists():
            raise SystemExit("Freeze the topical queries first: benchmark/topics_T3.tsv (see labelling/topics_T3_draft.tsv)")
        topics = pd.read_csv(topics_path, sep="\t")
        query_text.update(dict(zip(topics["qid"], topics["text"])))
        ra = {}
        for s in POOLED:
            path = RUNS / f"{s}_T1_test.trec"
            if path.exists():
                run = read_run(path)
                ra[s] = {q: run[q] for q in qa}
        missing = [s for s in POOLED if s not in ra]
        if missing:  # e.g. S5, when it was not re-run on all T1 test queries
            print("scoring Part A queries with", missing, flush=True)
            extra = rank_with_systems(d, [query_text[q] for q in qa], qa, "T1", "partA")
            ra.update({s: extra[s] for s in missing})
        rb = rank_with_systems(d, list(topics["text"]), list(topics["qid"]), "T3", "test", save_runs=True, extra=("S2", "S3"))
        sa, sb = pool_sizes(ra, linked, qa), pool_sizes(rb, {}, list(topics["qid"]))
        ka, kb = choose(sa, BUDGET["A"]), choose(sb, BUDGET["B"])
        record["parts"] = {
            "A": {"k": ka, "budget": BUDGET["A"], "sizes_by_k": {k: v[0] for k, v in sa.items()}, "queries": sa[ka][1]},
            "B": {"k": kb, "budget": BUDGET["B"], "sizes_by_k": {k: v[0] for k, v in sb.items()}, "queries": sb[kb][1]}}
        parts = {"A": (sa[ka][1], True), "B": (sb[kb][1], False)}

    (LAB / f"pools_{a.stage}.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    for i, ann in enumerate(ANNOTATORS, 1):
        out, n = personal_file(a.stage, parts, d, query_text, ann, 20261216 + i)
        print(f"{out.name}: {n} items")
    for p, v in record["parts"].items():
        print(f"Part {p}: depth {v['k']}, {sum(len(x) for x in v['queries'].values())} pairs, {len(v['queries'])} queries",
              v.get("sizes_by_k", ""))


if __name__ == "__main__":
    main()
