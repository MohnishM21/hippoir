"""PROTOCOL_ADDENDUM_A.md: new systems S7-S11, the other-author view of T1 (T1-OA), and predictions R7-R14.

S1, S2, S3 (added 2026-12-16), S4 and S6 are re-run with the v1.0 code (to score them on T1-OA and to pool them); their T1 per-query
metrics must reproduce v1.0, which is checked. S5 is re-run only with --with-s5 (about 2.5 hours on T1 test).

python src/run_addendum.py --split dev --limit 40                 pipeline + timing check (development queries)
python src/run_addendum.py --split test --tasks T1 --with-s5      T1 and T1-OA, all systems
python src/run_addendum.py --split test --tasks T2                T2, new systems
python src/run_addendum.py --split test --tasks T1 --systems S3     S3 on T1 and T1-OA (Addendum A, change 4)
python src/run_addendum.py --predictions                          R7-R14 from the saved per-query files
"""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))  # before any Hugging Face import

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from run_retrieval import (N_BOOT, RES, SEED, build_tasks, load, per_query, s1_bm25,  # noqa: E402
                           s2_inquire, s3_minilm, s5_rerank, s6_rrf)
from evaluate_run import per_query as eval_per_query, read_run  # noqa: E402

RUNS, CACHE = ROOT / "runs", ROOT / "runs" / "cache"
LOG = RES / "addendum_run_log.txt"
# Pause and resume (Addendum A, change 8): each system's score matrix on the test queries is saved under CKPT as soon as
# it is computed, and the rerankers (S5, S10) save every CHUNK queries. A restart loads what is saved. Creating the file
# PAUSE makes the run stop at the next save point. Saved matrices are reloaded exactly, and the rerankers score each query
# on its own, so a paused and resumed run gives the same scores as an uninterrupted one.
CKPT, PAUSE, CHUNK = CACHE / "ckpt", ROOT / "PAUSE", 25
QWEN_INSTRUCT = ("Instruct: Given a description of a personal experience, retrieve first-person stories "
                 "about the same experience\nQuery: ")
FP32 = {"dtype": "float32"}  # the addendum fixes float32 on CPU (Qwen3 would otherwise load in bfloat16)
RUN_DEPTH = 200  # > 100 + the largest number of stories by one worker (94), so T1-OA can be scored from run files
NEW = ["S7", "S8", "S9", "S10", "S11"]
V1_SYSTEMS = {"S1", "S2", "S3", "S4", "S5", "S6"}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------ tasks
def t1_other_author(d, t1):
    """T1-OA (Addendum A, section 4): drop every story by the query author's WorkerId; relevant = linked stories by others."""
    worker = d["WorkerId"].to_numpy()
    doc_of = dict(zip(d["AssignmentId"], d["doc"]))
    by_worker = d.groupby("WorkerId")["doc"].apply(lambda s: sorted(int(x) for x in s)).to_dict()
    out = []
    for q in t1:
        author = worker[doc_of[q["qid"]]]
        rel = [i for i in q["relevant"] if worker[i] != author]
        if rel:
            out.append({**q, "relevant": rel, "imagined": [], "exclude": by_worker[author]})
    return out


# ------------------------------------------------------------------ systems (each returns a docs x queries score matrix)
def s7_bm25_lucene(docs, queries):
    import bm25s
    import Stemmer

    stem = Stemmer.Stemmer("porter")
    ret = bm25s.BM25(method="lucene", k1=0.9, b=0.4)
    ret.index(bm25s.tokenize(docs, lower=True, stopwords="en", stemmer=stem, show_progress=False), show_progress=False)
    toks = bm25s.tokenize(list(queries), lower=True, stopwords="en", stemmer=stem, return_ids=False, show_progress=False)
    return np.vstack([ret.get_scores(t) if t else np.zeros(len(docs), np.float32) for t in toks]).T.astype(np.float32)


def _cached(name, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if path.exists():
        if path.suffix == ".npz":
            import scipy.sparse as sp
            return sp.load_npz(path)
        return np.load(path)
    t0 = time.time()
    x = fn()
    if path.suffix == ".npz":
        import scipy.sparse as sp
        sp.save_npz(path, x)
    else:
        np.save(path, x)
    log(f"cached {name} in {time.time() - t0:.0f} s")
    return x


def s4_bge(docs, queries):
    """Same model, revision and settings as run_retrieval.s4_bge (v1.0), with the story embeddings cached on disk."""
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")
    m.max_seq_length = 512
    D = _cached("bge_docs.npy", lambda: m.encode(list(docs), batch_size=32, normalize_embeddings=True,
                                                   show_progress_bar=False))
    Q = m.encode(["Represent this sentence for searching relevant passages: " + q for q in queries],
                 batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return (D @ Q.T).astype(np.float32)


def _to_scipy(t):
    import scipy.sparse as sp

    t = t.coalesce().cpu()
    i = t.indices().numpy()
    return sp.csr_matrix((t.values().numpy().astype(np.float32), (i[0], i[1])), shape=tuple(t.shape))


def s8_splade(docs, queries):
    from sentence_transformers import SparseEncoder

    m = SparseEncoder("naver/splade-cocondenser-ensembledistil", device="cpu", model_kwargs=FP32)
    m.max_seq_length = 512
    D = _cached("splade_docs.npz", lambda: _to_scipy(m.encode_document(list(docs), batch_size=16,
                                                                         convert_to_sparse_tensor=True)))
    Q = _to_scipy(m.encode_query(list(queries), batch_size=16, convert_to_sparse_tensor=True))
    return np.asarray((D @ Q.T).todense(), dtype=np.float32)


def s9_qwen3(docs, queries):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu", model_kwargs=FP32)
    m.max_seq_length = 1024
    D = _cached("qwen3_docs.npy", lambda: m.encode(list(docs), batch_size=8, normalize_embeddings=True,
                                                     show_progress_bar=False))
    Q = m.encode(list(queries), prompt=QWEN_INSTRUCT, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    return (D @ Q.T).astype(np.float32)


def s10_rerank(docs, queries, base, top=20):
    """Rerank S9's top 20 with gte-reranker-modernbert-base; ranks 21+ keep S9's order (so Recall@100 equals S9's)."""
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder("Alibaba-NLP/gte-reranker-modernbert-base", device="cpu", max_length=2048, model_kwargs=FP32)
    out = base.copy()
    for j, q in enumerate(queries):
        cand = np.argsort(-base[:, j])[:top]
        s = ce.predict([(q, docs[i]) for i in cand], batch_size=10, show_progress_bar=False)
        out[cand, j] = 1e3 + np.asarray(s, dtype=np.float32)  # above every cosine score
    return out


# ------------------------------------------------------------------ running and scoring
def write_run(path, scores, tasks, docids, exclude=True):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for j, q in enumerate(tasks):
            s = scores[:, j].copy()
            if exclude:
                s[q["exclude"]] = -np.inf
            for r, i in enumerate(np.argsort(-s)[:RUN_DEPTH], 1):
                f.write(f"{q['qid']} Q0 {docids[i]} {r} {s[i]:.6f} {path.stem.split('_')[0]}\n")


class Paused(Exception):
    pass


def _save(path, x):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, x)
    os.replace(tmp, path)  # atomic: a stopped run never leaves a half-written file


def check_pause(where):
    if PAUSE.exists():
        log(f"paused before {where} (PAUSE file found); saved work is kept. "
            "Delete PAUSE and run: python src/run_addendum_pipeline.py --resume")
        raise Paused(where)


def score_systems(docs, qs, want, with_s5=False, report=lambda name, secs: None, ckpt=None, tag=""):
    """Score queries qs with every system in want (plus the inputs they need); returns {system: docs x queries}.
    With ckpt (a folder), each matrix is saved when computed and loaded instead of recomputed on a restart."""
    sc = {}
    if ckpt is not None:
        ckpt.mkdir(parents=True, exist_ok=True)

    def timed(name, fn, *args):
        if ckpt is not None and (ckpt / f"{name}.npy").exists():
            sc[name] = np.load(ckpt / f"{name}.npy")
            log(f"{tag} {name}: loaded from checkpoint")
            return
        if ckpt is not None:
            check_pause(f"{tag} {name}")
        t0 = time.time()
        sc[name] = fn(*args)
        report(name, time.time() - t0)
        if ckpt is not None:
            _save(ckpt / f"{name}.npy", sc[name])

    def chunked(name, fn, base):
        """Rerankers score each query on its own, so they are run and saved CHUNK queries at a time."""
        if ckpt is None:
            return timed(name, fn, docs, qs, base)
        if (ckpt / f"{name}.npy").exists():
            return timed(name, fn, docs, qs, base)  # loads it
        t0, parts, done = time.time(), [], 0
        for a in range(0, len(qs), CHUNK):
            f = ckpt / f"{name}.part{a:05d}.npy"
            if f.exists():
                parts.append(np.load(f))
                done += parts[-1].shape[1]
                continue
            check_pause(f"{tag} {name} query {a + 1} of {len(qs)}")
            parts.append(fn(docs, qs[a:a + CHUNK], base[:, a:a + CHUNK]))
            _save(f, parts[-1])
        sc[name] = np.hstack(parts)
        secs = time.time() - t0
        if done:
            log(f"{tag} {name}: resumed; {done} of {len(qs)} queries were loaded from checkpoints, "
                f"{len(qs) - done} computed in {secs:.0f} s ({secs / max(1, len(qs) - done):.2f} s/query)")
        else:
            report(name, secs)
        _save(ckpt / f"{name}.npy", sc[name])
        for f in ckpt.glob(f"{name}.part*.npy"):
            f.unlink()

    need = set(want)
    if "S11" in need:
        need |= {"S7", "S9"}
    if "S10" in need:
        need.add("S9")
    if "S6" in need:
        need |= {"S1", "S4"}
    if "S5" in need and with_s5:
        need.add("S4")
    for name, fn in (("S1", s1_bm25), ("S2", s2_inquire), ("S3", s3_minilm), ("S4", s4_bge), ("S7", s7_bm25_lucene),
                     ("S8", s8_splade), ("S9", s9_qwen3)):
        if name in need:
            timed(name, fn, docs, qs)
    if "S5" in need and with_s5:
        chunked("S5", s5_rerank, sc["S4"])
    if "S6" in need:
        sc["S6"] = s6_rrf(sc["S1"], sc["S4"])
    if "S10" in need:
        chunked("S10", s10_rerank, sc["S9"])
    if "S11" in need:
        sc["S11"] = s6_rrf(sc["S7"], sc["S9"])
    return sc


def t1oa_from_run(name, split, qids):
    """T1-OA is T1 with the query author's other stories removed, so it is scored from the T1 run file with the released
    evaluator (Addendum A, change 9). Ranking the score matrix again with the larger exclusion set let np.argsort, which
    is not stable, order tied scores differently from the run file, so the paper and evaluate_run.py could disagree."""
    pq = pd.DataFrame(eval_per_query(read_run(RUNS / f"{name}_T1_{split}.trec"), "T1OA", split))
    return pq[pq["qid"].isin(set(qids))].reset_index(drop=True)


def rescore_t1oa(split="test"):
    """One-off (2026-12-16): re-score the T1-OA files of the first test run from the run files (change 9).
    The files it replaces are kept in results/t1oa_argsort/."""
    summary_path = RES / f"results_addendum_{split}.json"
    summary = json.loads(summary_path.read_text())
    old_dir = RES / "t1oa_argsort"
    old_dir.mkdir(exist_ok=True)
    for name in sorted(summary["T1OA"], key=lambda s: int(s[1:])):
        f = RES / f"per_query_{split}_T1OA_{name}.csv"
        old = old_dir / f.name
        if not old.exists():
            os.replace(f, old)
        prev = pd.read_csv(old, dtype={"qid": str}).set_index("qid")
        pq = t1oa_from_run(name, split, prev.index)
        assert set(pq["qid"]) == set(prev.index), f"{name}: query sets differ"
        pq.to_csv(f, index=False)
        diff = (pq.set_index("qid")[prev.columns] - prev.loc[pq["qid"], prev.columns].to_numpy()).abs()
        summary["T1OA"][name] = {c: float(pq[c].mean()) for c in pq.columns if c != "qid"}
        biggest = max(abs(summary["T1OA"][name][c] - float(prev[c].mean())) for c in prev.columns)
        log(f"T1-OA {split} {name} re-scored from the run file: {int((diff.max(axis=1) > 1e-12).sum())} of {len(pq)} "
            f"queries changed; largest change in a mean {biggest:.5f}")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run(split, task_names, want, limit=None, with_s5=False):
    d = load()
    t1, t2 = build_tasks(d)
    docs, docids = d["story"].astype(str).tolist(), d["AssignmentId"].to_numpy()
    sets = {"T1": [q for q in t1 if q["split"] == split], "T2": [q for q in t2 if q["split"] == split]}
    if limit:
        sets = {k: v[:limit] for k, v in sets.items()}
    oa = {q["qid"]: q for q in t1_other_author(d, sets["T1"])}
    RUNS.mkdir(exist_ok=True)
    summary_path = RES / f"results_addendum_{split}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    timings = {}
    for tname in task_names:
        tq = sets[tname]
        qs = [q["query"] for q in tq]
        if split == "test" and set(want) <= set(summary.get(tname, {})) and all(
                (RUNS / f"{s}_{tname}_{split}.trec").exists() for s in want):
            log(f"{split} {tname}: already complete for {', '.join(sorted(want))}; skipped")
            continue
        check_pause(f"{split} {tname}")
        sc = score_systems(docs, qs, want, with_s5,
                           report=lambda n, secs: (timings.__setitem__((tname, n), secs / len(tq)),
                                                   log(f"{split} {tname} {n}: {secs:.0f} s for {len(tq)} queries "
                                                       f"({secs / len(tq):.2f} s/query)")),
                           ckpt=CKPT / f"{split}_{tname}" if split == "test" else None, tag=f"{split} {tname}")
        for name, s in sc.items():
            write_run(RUNS / f"{name}_{tname}_{split}.trec", s, tq, docids)
            pq = per_query(s, tq)
            out = RES / f"per_query_{split}_{tname}_{name}.csv"
            if out.exists() and name in V1_SYSTEMS:  # never overwrite v1.0 results; re-runs are checked against them
                out = out.with_name(out.stem + "_rerun.csv")
            pq.to_csv(out, index=False)
            summary.setdefault(tname, {})[name] = {c: float(pq[c].mean()) for c in pq.columns if c != "qid"}
            if tname == "T1":
                pq_oa = t1oa_from_run(name, split, list(oa))
                pq_oa.to_csv(RES / f"per_query_{split}_T1OA_{name}.csv", index=False)
                summary.setdefault("T1OA", {})[name] = {c: float(pq_oa[c].mean()) for c in pq_oa.columns if c != "qid"}
        summary.setdefault("n_queries", {})[tname] = len(tq)
        if tname == "T1":
            summary["n_queries"]["T1OA"] = len(oa)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"{split} {tname}: wrote " + ", ".join(sorted(sc)))
    if split == "test":
        check_v1(summary)
    return timings


def check_v1(summary):
    """Re-run v1.0 systems must reproduce the v1.0 per-query results."""
    v1 = json.loads((RES / "results.json").read_text())
    for t in ("T1", "T2"):
        for s, m in summary.get(t, {}).items():
            if s in v1.get(t, {}):
                diff = max(abs(m[c] - v1[t][s][c]) for c in ("ndcg10", "mrr10", "recall10"))
                log(f"reproduction check {t} {s}: max |difference| from v1.0 = {diff:.2e}")


# ------------------------------------------------------------------ predictions R7-R14
def paired(task, a, b, col):
    x = pd.read_csv(RES / f"per_query_test_{task}_{a}.csv").set_index("qid")[col]
    y = pd.read_csv(RES / f"per_query_test_{task}_{b}.csv").set_index("qid")[col]
    z = (x - y.reindex(x.index)).dropna().to_numpy()
    rng = np.random.default_rng(SEED)
    bs = [z[rng.integers(0, len(z), len(z))].mean() for _ in range(N_BOOT)]
    return {"estimate": float(z.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "n": int(len(z))}


def predictions():
    beats = lambda r: r["ci95"][0] > 0  # noqa: E731
    mean = lambda t, s: float(pd.read_csv(RES / f"per_query_test_{t}_{s}.csv")["ndcg10"].mean())  # noqa: E731
    p = {}
    r = paired("T1", "S7", "S1", "ndcg10")
    p["R7"] = {"diff": r, "supported": -0.02 <= r["ci95"][0] and r["ci95"][1] <= 0.02}
    for k, (t, a, b, col) in {"R8": ("T1", "S8", "S1", "ndcg10"), "R9": ("T1", "S9", "S4", "ndcg10"),
                              "R10": ("T1", "S9", "S1", "ndcg10"), "R11": ("T2", "S9", "S1", "mrr10"),
                              "R14": ("T1OA", "S9", "S1", "ndcg10")}.items():
        r = paired(t, a, b, col)
        p[k] = {"diff": r, "supported": beats(r)}
    r = paired("T1", "S10", "S9", "ndcg10")
    p["R12"] = {"diff": r, "supported": r["estimate"] >= 0.02 and r["ci95"][0] > 0}
    best = max(mean("T1", "S7"), mean("T1", "S9"))
    p["R13"] = {"S11": mean("T1", "S11"), "best_input": best, "supported": mean("T1", "S11") >= best - 0.01}
    out = RES / "results_addendum_test.json"
    summary = json.loads(out.read_text())
    summary["predictions"] = p
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, v in p.items():
        log(f"{k}: {'supported' if v['supported'] else 'NOT supported'}  {json.dumps(v)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--tasks", default="T1,T2")
    ap.add_argument("--systems", default="S1,S2,S4,S6,S7,S8,S9,S10,S11")
    ap.add_argument("--limit", type=int, help="first N queries per task (timing checks on dev only)")
    ap.add_argument("--with-s5", action="store_true", help="also re-run S5 (S4's top 50 reranked)")
    ap.add_argument("--predictions", action="store_true")
    ap.add_argument("--rescore-t1oa", action="store_true", help="one-off: T1-OA test files from the run files (change 9)")
    a = ap.parse_args()
    if a.rescore_t1oa:
        rescore_t1oa()
    elif a.predictions:
        predictions()
    else:
        assert not (a.limit and a.split == "test"), "--limit is for development timing checks only"
        want = a.systems.split(",") + (["S5"] if a.with_s5 else [])
        run(a.split, a.tasks.split(","), want, a.limit, a.with_s5)
