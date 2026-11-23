"""Exploratory (post hoc, PROTOCOL Deviation 4): S2 rebuilt to follow Inquire's full text.

Inquire (Paredes et al., CSCW 2017, "Query Design") builds a sentence vector as dataVec = w2vMat * dataMat:
the bag-of-words counts times the raw Google News word2vec vectors, normalized afterwards. Stop words and
words missing from the model get zero vectors; tokens are lowercase. The tool shows sentences of at least
7 words by default. The pre-registered S2 instead averaged unit-normalized word vectors (as the original
manuscript described), kept case, and used sentences of 3+ words.

S2-I: lowercase tokens, count-weighted sum of raw vectors, normalized; sentences of >= 7 words
(a story with none is scored as a whole); story score = best sentence, as for S2.

python src/check_inquire_variant.py   -> results/inquire_variant.json
"""
import json
import re

import numpy as np
import pandas as pd

from run_retrieval import RES, _max_by_owner, boot_diff, build_tasks, load, per_query

MIN_WORDS = 7


def s2_inquire_faithful(docs, queries):
    import gensim.downloader as api
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    kv = api.load("word2vec-google-news-300")
    split = re.compile(r"(?<=[.!?])\s+")

    def vec(text):
        ws = [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in ENGLISH_STOP_WORDS and w in kv]
        v = np.sum([kv[w] for w in ws], axis=0) if ws else np.zeros(kv.vector_size, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    sents, owner = [], []
    for i, t in enumerate(docs):
        ss = [s for s in split.split(str(t).strip()) if len(s.split()) >= MIN_WORDS] or [str(t)]
        sents += ss
        owner += [i] * len(ss)
    S = np.vstack([vec(s) for s in sents]).astype(np.float32)
    Q = np.vstack([vec(q) for q in queries]).astype(np.float32)
    return _max_by_owner(S @ Q.T, np.asarray(owner), len(docs))


def main() -> None:
    d = load()
    t1, t2 = build_tasks(d)
    docs = d["story"].astype(str).tolist()
    out = {}
    for name, tasks in (("T1", [q for q in t1 if q["split"] == "test"]), ("T2", [q for q in t2 if q["split"] == "test"])):
        qs = [q["query"] for q in tasks]
        a = per_query(s2_inquire_faithful(docs, qs), tasks)
        b = pd.read_csv(RES / f"per_query_test_{name}_S1.csv")  # saved BM25 run, paired by query id
        assert list(b["qid"]) == list(a["qid"])
        col = "ndcg10" if name == "T1" else "mrr10"
        out[name] = {"S2I": {c: float(a[c].mean()) for c in ("ndcg10", "mrr10", "recall10", "recall100")},
                     "S1_check": {c: float(b[c].mean()) for c in ("ndcg10", "mrr10")},
                     f"S2I_minus_S1_{col}": boot_diff(a, b, col)}
        print(name, json.dumps(out[name]), flush=True)
    (RES / "inquire_variant.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
