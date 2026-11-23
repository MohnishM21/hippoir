"""Paper 6, Path B: retrieval benchmark on Hippocorpus (PROTOCOL.md). Systems S1-S6, tasks T1/T2.

python src/run_retrieval.py            -> results/results.json, results/per_query_*.csv
python src/run_retrieval.py --systems S1,S3 --dev   (pipeline check on the development split)
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data" / "hippocorpus", ROOT / "results"
RES.mkdir(exist_ok=True)
SEED, N_BOOT, K_RRF = 20261029, 2000, 60
TOKEN = re.compile(r"[a-z0-9']+")
SENT = re.compile(r"(?<=[.!?])\s+")


# ------------------------------------------------------------------ data and tasks
def load():
    d = pd.read_csv(DATA / "hcV3-stories.csv")
    d = d.dropna(subset=["story"]).reset_index(drop=True)
    d["doc"] = np.arange(len(d))
    return d


def build_tasks(d):
    rng = np.random.default_rng(SEED)
    rec = d.loc[d["memType"] == "recalled"]
    t1 = []
    for _, r in rec.iterrows():
        rel = {int(r["doc"])}
        if pd.notna(r["recImgPairId"]):
            rel |= set(d.loc[(d["memType"] == "imagined") & (d["recImgPairId"] == r["recImgPairId"]), "doc"].astype(int))
        if pd.notna(r["recAgnPairId"]):
            rel |= set(d.loc[(d["memType"] == "retold") & (d["recAgnPairId"] == r["recAgnPairId"]), "doc"].astype(int))
        imagined = set(d.loc[d["doc"].isin(rel) & (d["memType"] == "imagined"), "doc"].astype(int))
        t1.append({"qid": r["AssignmentId"], "query": str(r["summary"]), "relevant": sorted(rel),
                   "imagined": sorted(imagined), "exclude": []})
    t2 = []
    for _, r in d.loc[d["memType"] == "retold"].iterrows():
        orig = d.loc[(d["memType"] == "recalled") & (d["recAgnPairId"] == r["recAgnPairId"]), "doc"].astype(int)
        if len(orig):
            t2.append({"qid": r["AssignmentId"], "query": str(r["story"]), "relevant": sorted(orig),
                       "imagined": [], "exclude": [int(r["doc"])], "group": r["recAgnPairId"]})
    groups = sorted({q["qid"] for q in t1})
    dev = set(rng.choice(groups, size=int(0.3 * len(groups)), replace=False))
    for q in t1:
        q["split"] = "dev" if q["qid"] in dev else "test"
    rec_ids = d.set_index("doc")["AssignmentId"].to_dict()
    for q in t2:  # split T2 by the group of the recalled original, consistent with T1
        q["split"] = "dev" if rec_ids[q["relevant"][0]] in dev else "test"
    return t1, t2


def sentences(text):
    return [s for s in SENT.split(str(text).strip()) if len(s.split()) >= 3]


# ------------------------------------------------------------------ systems (each returns a docs x queries score matrix)
def s1_bm25(docs, queries):
    from rank_bm25 import BM25Okapi

    bm = BM25Okapi([TOKEN.findall(t.lower()) for t in docs], k1=1.5, b=0.75)
    return np.vstack([bm.get_scores(TOKEN.findall(q.lower())) for q in queries]).T


def _sentence_index(docs):
    sents, owner = [], []
    for i, t in enumerate(docs):
        ss = sentences(t) or [str(t)]
        sents += ss
        owner += [i] * len(ss)
    return sents, np.asarray(owner)


def _max_by_owner(sim, owner, n_docs):
    out = np.full((n_docs, sim.shape[1]), -np.inf, dtype=np.float32)
    np.maximum.at(out, owner, sim)
    return out


def s2_inquire(docs, queries):
    import gensim.downloader as api
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    kv = api.load("word2vec-google-news-300")

    def vec(text):
        ws = [w for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in ENGLISH_STOP_WORDS]
        vs = [kv[w] / np.linalg.norm(kv[w]) for w in ws if w in kv]
        if not vs:
            vs = [kv[w.lower()] / np.linalg.norm(kv[w.lower()]) for w in ws if w.lower() in kv]
        v = np.mean(vs, axis=0) if vs else np.zeros(kv.vector_size, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    sents, owner = _sentence_index(docs)
    S = np.vstack([vec(s) for s in sents]).astype(np.float32)
    Q = np.vstack([vec(q) for q in queries]).astype(np.float32)
    return _max_by_owner(S @ Q.T, owner, len(docs))


def s3_minilm(docs, queries):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    sents, owner = _sentence_index(docs)
    S = m.encode(sents, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    Q = m.encode(list(queries), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return _max_by_owner((S @ Q.T).astype(np.float32), owner, len(docs))


_BGE = {}


def s4_bge(docs, queries):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")
    m.max_seq_length = 512
    key = hash(tuple(docs))
    if key not in _BGE:
        _BGE[key] = m.encode(list(docs), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    D = _BGE[key]
    Q = m.encode(["Represent this sentence for searching relevant passages: " + q for q in queries],
                 batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return (D @ Q.T).astype(np.float32)


def s5_rerank(docs, queries, base, top=50):
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu", max_length=512)
    out = base.copy()
    for j, q in enumerate(queries):
        cand = np.argsort(-base[:, j])[:top]
        s = ce.predict([(q, docs[i]) for i in cand], batch_size=50, show_progress_bar=False)
        out[:, j] = -np.inf
        out[cand, j] = 1e3 + np.asarray(s)  # reranked candidates above everything else
    return out


def s6_rrf(a, b):
    def ranks(m):
        r = np.empty_like(m, dtype=np.float32)
        order = np.argsort(-m, axis=0)
        for j in range(m.shape[1]):
            r[order[:, j], j] = np.arange(1, m.shape[0] + 1)
        return r
    return 1 / (K_RRF + ranks(a)) + 1 / (K_RRF + ranks(b))


# ------------------------------------------------------------------ evaluation
def per_query(scores, tasks):
    rows = []
    for j, q in enumerate(tasks):
        s = scores[:, j].copy()
        s[q["exclude"]] = -np.inf
        order = np.argsort(-s)
        rel = set(q["relevant"])
        hits = np.isin(order[:100], list(rel))
        gains = hits[:10] / np.log2(np.arange(2, 12))
        ideal = (1 / np.log2(np.arange(2, 2 + min(len(rel), 10)))).sum()
        first = np.flatnonzero(hits[:10])
        r = {"qid": q["qid"], "ndcg10": gains.sum() / ideal, "mrr10": 1 / (first[0] + 1) if len(first) else 0.0,
             "recall10": hits[:10].sum() / len(rel), "recall100": hits.sum() / len(rel)}
        same = rel - set(q["imagined"])
        if q["imagined"]:
            r["recall100_imagined"] = np.isin(list(q["imagined"]), order[:100]).mean()
        r["recall100_same_author"] = np.isin(list(same), order[:100]).mean() if same else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def boot_diff(a, b, col):
    x = (a[col] - b[col]).to_numpy()
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(SEED)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    return {"estimate": float(x.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="S1,S2,S3,S4,S5,S6")
    ap.add_argument("--dev", action="store_true", help="run on the development split only")
    a = ap.parse_args()
    split = "dev" if a.dev else "test"
    d = load()
    t1, t2 = build_tasks(d)
    docs = d["story"].astype(str).tolist()
    tasks = {"T1": [q for q in t1 if q["split"] == split], "T2": [q for q in t2 if q["split"] == split]}
    want = a.systems.split(",")
    out = {"split": split, "n_docs": len(docs), "n_queries": {k: len(v) for k, v in tasks.items()}, "timing_s": {}}
    tables = {}
    for tname, tq in tasks.items():
        qs = [q["query"] for q in tq]
        scores = {}
        for sname, fn in (("S1", s1_bm25), ("S2", s2_inquire), ("S3", s3_minilm), ("S4", s4_bge)):
            if sname in want or (sname in ("S1", "S4") and ({"S5", "S6"} & set(want))):
                t0 = time.time()
                scores[sname] = fn(docs, qs)
                out["timing_s"][f"{tname}/{sname}"] = round(time.time() - t0, 1)
        if "S5" in want and tname == "T1":
            t0 = time.time()
            scores["S5"] = s5_rerank(docs, qs, scores["S4"])
            out["timing_s"][f"{tname}/S5"] = round(time.time() - t0, 1)
        if "S6" in want:
            scores["S6"] = s6_rrf(scores["S1"], scores["S4"])
        for sname, sc in scores.items():
            pq = per_query(sc, tq)
            pq.to_csv(RES / f"per_query_{split}_{tname}_{sname}.csv", index=False)
            tables[(tname, sname)] = pq
        out[tname] = {s: {c: float(tables[(tname, s)][c].mean()) for c in tables[(tname, s)].columns if c != "qid"}
                      for s in scores}
    if not a.dev and all((t, s) in tables for t, s in (("T1", "S1"), ("T1", "S2"), ("T1", "S4"), ("T1", "S5"), ("T1", "S6"), ("T2", "S1"), ("T2", "S4"))):
        T = lambda t, s: tables[(t, s)]
        r1 = boot_diff(T("T1", "S4"), T("T1", "S1"), "ndcg10")
        r2 = boot_diff(T("T1", "S2"), T("T1", "S1"), "ndcg10")
        r3 = boot_diff(T("T1", "S5"), T("T1", "S4"), "ndcg10")
        best = max(out["T1"]["S1"]["ndcg10"], out["T1"]["S4"]["ndcg10"])
        img = boot_diff(T("T1", "S4"), T("T1", "S1"), "recall100_imagined")
        same = boot_diff(T("T1", "S4"), T("T1", "S1"), "recall100_same_author")
        r6 = boot_diff(T("T2", "S4"), T("T2", "S1"), "mrr10")
        out["predictions"] = {
            "R1": {"diff": r1, "supported": r1["ci95"][0] > 0},
            "R2": {"diff": r2, "supported": r2["ci95"][1] < 0},
            "R3": {"diff": r3, "supported": r3["estimate"] >= 0.02 and r3["ci95"][0] > 0},
            "R4": {"S6": out["T1"]["S6"]["ndcg10"], "best_single": best, "supported": out["T1"]["S6"]["ndcg10"] >= best - 0.01},
            "R5": {"gain_imagined": img, "gain_same_author": same, "supported": img["estimate"] > same["estimate"]},
            "R6": {"diff": r6, "supported": r6["ci95"][0] > 0},
        }
    name = "results_dev.json" if a.dev else "results.json"
    (RES / name).write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "predictions"}, indent=1, default=float)[:3000])
    if "predictions" in out:
        print(json.dumps(out["predictions"], indent=1, default=float))


if __name__ == "__main__":
    main()
