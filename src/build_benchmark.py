"""Build the HippoIR benchmark files from a local copy of Hippocorpus (hcV3-stories.csv).

Released (no Hippocorpus text, only IDs):   benchmark/
  splits.tsv            qid, task, split            (dev / test, as fixed in PROTOCOL.md)
  qrels_T1.trec         qid 0 docid 1               (summary -> recalled, imagined and retold stories)
  qrels_T1_typed.tsv    qid, docid, relation        (recalled / imagined / retold, for the author analysis)
  qrels_T2.trec         qid 0 docid 1               (retold story -> its recalled original)
  qrels_T1OA.trec       qid 0 docid 1               (v1.1: T1, linked stories by other workers only)
  exclude_T1OA.tsv      qid, docid                  (v1.1: stories by the query's author, removed before scoring)
  manifest.json         counts and the SHA-256 of the source file

Rebuilt locally from your Hippocorpus download (not redistributed):   benchmark/local/
  corpus.jsonl          {"docid", "text"} for all stories
  queries_T1.jsonl      {"qid", "split", "text"} (the recalled story's summary)
  queries_T2.jsonl      {"qid", "split", "text"} (the retold story; exclude docid == qid when ranking)

python src/build_benchmark.py [path/to/hcV3-stories.csv]
"""
import hashlib
import json
import sys
from pathlib import Path

from run_retrieval import DATA, ROOT, build_tasks, load

OUT = ROOT / "benchmark"


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "hcV3-stories.csv"
    d = load() if len(sys.argv) == 1 else load_from(src)
    t1, t2 = build_tasks(d)
    doc2id = d.set_index("doc")["AssignmentId"].to_dict()
    kind = d.set_index("doc")["memType"].to_dict()
    (OUT / "local").mkdir(parents=True, exist_ok=True)

    with open(OUT / "splits.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("qid\ttask\tsplit\n")
        for task, qs in (("T1", t1), ("T2", t2)):
            for q in qs:
                f.write(f"{q['qid']}\t{task}\t{q['split']}\n")
    with open(OUT / "qrels_T1.trec", "w", encoding="utf-8", newline="\n") as f, \
         open(OUT / "qrels_T1_typed.tsv", "w", encoding="utf-8", newline="\n") as g:
        g.write("qid\tdocid\trelation\n")
        for q in t1:
            for doc in q["relevant"]:
                f.write(f"{q['qid']} 0 {doc2id[doc]} 1\n")
                g.write(f"{q['qid']}\t{doc2id[doc]}\t{kind[doc]}\n")
    with open(OUT / "qrels_T2.trec", "w", encoding="utf-8", newline="\n") as f:
        for q in t2:
            for doc in q["relevant"]:
                f.write(f"{q['qid']} 0 {doc2id[doc]} 1\n")

    from run_addendum import t1_other_author  # v1.1, PROTOCOL_ADDENDUM_A.md section 4
    oa = t1_other_author(d, t1)
    with open(OUT / "qrels_T1OA.trec", "w", encoding="utf-8", newline="\n") as f, \
         open(OUT / "exclude_T1OA.tsv", "w", encoding="utf-8", newline="\n") as g:
        g.write("qid\tdocid\n")
        for q in oa:
            for doc in q["relevant"]:
                f.write(f"{q['qid']} 0 {doc2id[doc]} 1\n")
            for doc in q["exclude"]:
                g.write(f"{q['qid']}\t{doc2id[doc]}\n")

    with open(OUT / "local" / "corpus.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for _, r in d.iterrows():
            f.write(json.dumps({"docid": r["AssignmentId"], "text": str(r["story"])}) + "\n")
    for task, qs in (("T1", t1), ("T2", t2)):
        with open(OUT / "local" / f"queries_{task}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for q in qs:
                f.write(json.dumps({"qid": q["qid"], "split": q["split"], "text": q["query"]}) + "\n")

    manifest = {
        "source_file": src.name,
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "n_docs": len(d),
        "T1": {s: sum(q["split"] == s for q in t1) for s in ("dev", "test")},
        "T2": {s: sum(q["split"] == s for q in t2) for s in ("dev", "test")},
        "T1_relevant_pairs": sum(len(q["relevant"]) for q in t1),
        "split_seed": 20261029,
        "T1OA": {s: sum(q["split"] == s for q in oa) for s in ("dev", "test")},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def load_from(path: Path):
    import numpy as np
    import pandas as pd

    d = pd.read_csv(path).dropna(subset=["story"]).reset_index(drop=True)
    d["doc"] = np.arange(len(d))
    return d


if __name__ == "__main__":
    main()
