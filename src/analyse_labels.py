"""Human relevance labels (PROTOCOL_ADDENDUM_A.md sections 2 and 5): freeze, agreement, adjudication, qrels, H1-H6.

Put each annotator's final export (from the offline tool) in labelling/labels/ as A1.csv and A2.csv (git-ignored: they
hold comments and timings; only IDs, grades and same-event marks are released, as benchmark/labels_raw_A*.tsv), then:

python src/analyse_labels.py freeze       SHA-256 of both files -> labelling/labels/FROZEN.txt (before any discussion)
python src/analyse_labels.py agreement    kappas with cluster-bootstrap intervals; writes the pairs to adjudicate
                                          (labelling/labels/to_adjudicate.csv, IDs only) and a reading copy with text
                                          (labelling/local/to_adjudicate_with_text.csv)
python src/analyse_labels.py final        needs labelling/labels/adjudicated.csv (part,qid,docid,grade,same_event) for the
                                          discussed pairs; writes benchmark/qrels_T1H.trec and qrels_T3.trec and
                                          results/human_labels.json (agreement, H1-H6, every system on T1H and T3)

Agreement rule (fixed): pairs on opposite sides of grade 2, or 2+ grades apart, are discussed and the agreed grade is
final; for other pairs the final grade is the lower of the two. Same-event disagreements are discussed.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_run import BENCH, link_rows, graded_rows, read_run
from run_retrieval import N_BOOT, ROOT, SEED

LAB = ROOT / "labelling" / "labels"
RES, RUNS = ROOT / "results", ROOT / "runs"
POOLED = ["S1", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"]
ALL = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"]


def load_pair():
    a, b = (pd.read_csv(LAB / f"{x}.csv", dtype={"qid": str, "docid": str}) for x in ("A1", "A2"))
    m = a.merge(b, on=["part", "qid", "docid"], suffixes=("_1", "_2"), how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        raise SystemExit(f"{(m['_merge'] != 'both').sum()} pairs were labelled by only one annotator; finish them first")
    pools = json.loads((ROOT / "labelling" / "pools_main.json").read_text())
    expected = sum(len(v) for p in pools["parts"].values() for v in p["queries"].values())
    if len(m) != expected:
        raise SystemExit(f"{len(m)} labelled pairs but the pools hold {expected}")
    return m.drop(columns="_merge")


def kappa(x, y, weighted=False, k=4):
    x, y = np.asarray(x, int), np.asarray(y, int)
    if not weighted:
        po = np.mean(x == y)
        pe = sum(np.mean(x == c) * np.mean(y == c) for c in np.union1d(x, y))
        return (po - pe) / (1 - pe) if pe < 1 else np.nan
    w = 1 - np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    obs = np.zeros((k, k))
    np.add.at(obs, (x, y), 1)
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    return ((w * obs).sum() - (w * exp).sum()) / (1 - (w * exp).sum())


def agreement_stats(m):
    def stats(df):
        b1, b2 = (df["grade_1"] >= 2).astype(int), (df["grade_2"] >= 2).astype(int)
        return {"kappa_binary": kappa(b1, b2), "kappa_linear": kappa(df["grade_1"], df["grade_2"], weighted=True),
                "raw_agreement_binary": float(np.mean(b1 == b2)), "raw_agreement_grade": float(np.mean(df["grade_1"] == df["grade_2"]))}

    out = {}
    for name, df in (("A", m[m["part"] == "A"]), ("B", m[m["part"] == "B"]), ("all", m)):
        est = stats(df)
        groups = [g for _, g in df.groupby(["part", "qid"])]
        rng = np.random.default_rng(SEED)
        boots = [stats(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(N_BOOT)]
        out[name] = {k: {"estimate": float(v), "ci95": [float(np.nanquantile([b[k] for b in boots], q)) for q in (0.025, 0.975)]}
                     for k, v in est.items()}
        out[name]["n_pairs"], out[name]["n_queries"] = len(df), len(groups)
    return out


def needs_discussion(m):
    opposite = (m["grade_1"] >= 2) != (m["grade_2"] >= 2)
    far = (m["grade_1"] - m["grade_2"]).abs() >= 2
    event = (m["part"] == "A") & (m["same_event_1"].fillna(0) != m["same_event_2"].fillna(0))
    return opposite | far | event


def cmd_freeze():
    lines = [f"{x}.csv  sha256 {hashlib.sha256((LAB / f'{x}.csv').read_bytes()).hexdigest()}" for x in ("A1", "A2")]
    (LAB / "FROZEN.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_agreement():
    m = load_pair()
    ag = agreement_stats(m)
    print(json.dumps(ag, indent=1))
    disc = m[needs_discussion(m)][["part", "qid", "docid", "grade_1", "grade_2", "same_event_1", "same_event_2"]]
    disc.to_csv(LAB / "to_adjudicate.csv", index=False)
    corpus = pd.read_json(BENCH / "local" / "corpus.jsonl", lines=True).set_index("docid")["text"]
    (ROOT / "labelling" / "local").mkdir(parents=True, exist_ok=True)
    disc.assign(story=disc["docid"].map(corpus)).to_csv(ROOT / "labelling" / "local" / "to_adjudicate_with_text.csv", index=False)
    print(f"{len(disc)} pairs to discuss -> labelling/labels/to_adjudicate.csv")


def final_labels(m):
    adj = pd.read_csv(LAB / "adjudicated.csv", dtype={"qid": str, "docid": str}).set_index(["part", "qid", "docid"])
    disc = needs_discussion(m)
    m = m.set_index(["part", "qid", "docid"])
    missing = [i for i in m.index[disc.to_numpy()] if i not in adj.index]
    if missing:
        raise SystemExit(f"{len(missing)} discussed pairs have no adjudicated grade, e.g. {missing[0]}")
    m["grade"] = np.minimum(m["grade_1"], m["grade_2"])
    m["same_event"] = m["same_event_1"].where(m["same_event_1"] == m["same_event_2"])
    for i in adj.index:
        m.loc[i, "grade"] = int(adj.loc[i, "grade"])
        if not pd.isna(adj.loc[i, "same_event"]):
            m.loc[i, "same_event"] = adj.loc[i, "same_event"]
    return m.reset_index()


def paired_boot(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(SEED)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    return {"estimate": float(x.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "n": int(len(x))}


def cmd_final():
    from scipy.stats import kendalltau

    m = load_pair()
    ag = agreement_stats(m)
    f = final_labels(m)
    for part, task in (("A", "T1H"), ("B", "T3")):
        with open(BENCH / f"qrels_{task}.trec", "w", encoding="utf-8", newline="\n") as out:
            for r in f[f["part"] == part].sort_values(["qid", "docid"]).itertuples():
                out.write(f"{r.qid} 0 {r.docid} {int(r.grade)}\n")
    for x in ("A1", "A2"):  # raw labels under pseudonyms, identifiers only
        raw = pd.read_csv(LAB / f"{x}.csv", dtype={"qid": str, "docid": str})
        raw[["part", "qid", "docid", "grade", "same_event"]].to_csv(BENCH / f"labels_raw_{x}.tsv", sep="\t", index=False)
    res = {"agreement": ag, "n_discussed": int(needs_discussion(m).sum())}
    gate = ag["all"]["kappa_binary"]["estimate"]
    res["quality_gate"] = "use" if gate >= 0.6 else ("use with caveat" if gate >= 0.4 else "unreliable")

    A = f[f["part"] == "A"]
    typed = pd.read_csv(BENCH / "qrels_T1_typed.tsv", sep="\t", dtype=str)
    typed = typed[typed["qid"].isin(A["qid"].unique())]
    lk = typed.merge(A, on=["qid", "docid"], how="left")
    same_auth = lk[lk["relation"] != "imagined"]
    img = lk[lk["relation"] == "imagined"]
    h1 = {"recalled_retold": float((same_auth["grade"] >= 2).mean()), "imagined": float((img["grade"] >= 2).mean()),
          "same_event_recalled_retold": float(same_auth["same_event"].mean()), "same_event_imagined": float(img["same_event"].mean())}
    h1["supported"] = h1["recalled_retold"] >= 0.95 and h1["imagined"] >= 0.85
    linked = set(zip(typed["qid"], typed["docid"]))
    unl = A[[(q, d) not in linked for q, d in zip(A["qid"], A["docid"])]]
    per_q = unl.groupby("qid")["grade"].apply(lambda g: int((g >= 2).sum())).reindex(A["qid"].unique(), fill_value=0)
    h2 = {"share_queries_with_unlinked_relevant": float((per_q >= 1).mean()), "mean_unlinked_relevant": float(per_q.mean())}
    h2["supported"] = h2["share_queries_with_unlinked_relevant"] >= 0.30

    systems = {}
    for s in ALL:
        t1 = RUNS / f"{s}_T1_test.trec"
        t3 = RUNS / f"{s}_T3_test.trec"
        if t1.exists():
            run = read_run(t1)
            hum = pd.DataFrame(graded_rows(run, "T1H")).set_index("qid")
            lnk = pd.DataFrame(link_rows(run, "T1", "test")).set_index("qid").reindex(hum.index)
            systems.setdefault(s, {})["T1H"] = {**hum.mean(numeric_only=True).to_dict(), "link_ndcg10_same_queries": float(lnk["ndcg10"].mean())}
            systems[s]["_pq"] = (hum["ndcg10"], lnk["ndcg10"])
        if t3.exists():
            t3rows = pd.DataFrame(graded_rows(read_run(t3), "T3")).set_index("qid")
            systems.setdefault(s, {})["T3"] = t3rows.mean(numeric_only=True).to_dict()
            systems[s]["_t3"] = t3rows["ndcg10"]
    pooled = [s for s in POOLED if s in systems and "_pq" in systems[s]]
    tau = kendalltau([systems[s]["T1H"]["link_ndcg10_same_queries"] for s in pooled], [systems[s]["T1H"]["ndcg10"] for s in pooled])
    h3 = {"systems": pooled, "kendall_tau": float(tau.statistic), "supported": float(tau.statistic) >= 0.70}
    (h9, l9), (h1s, l1s) = systems["S9"]["_pq"], systems["S1"]["_pq"]
    h4 = {"diff_in_diff": paired_boot((h9 - h1s) - (l9 - l1s))}
    h4["supported"] = h4["diff_in_diff"]["estimate"] > 0
    h5 = {"diff": paired_boot(systems["S9"]["_t3"] - systems["S1"]["_t3"])}
    h5["supported"] = h5["diff"]["ci95"][0] > 0
    B = f[f["part"] == "B"]
    h6 = {"mean_relevant_per_topic": float(B.groupby("qid")["grade"].apply(lambda g: (g >= 2).sum()).mean())}
    h6["supported"] = h6["mean_relevant_per_topic"] >= 5
    preds = {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5, "H6": h6}
    if res["quality_gate"] == "unreliable":
        preds = {k: {**v, "supported": "untestable (kappa < 0.40)"} for k, v in preds.items()}
    res["predictions"] = preds
    res["systems"] = {s: {k: v for k, v in d.items() if not k.startswith("_")} for s, d in systems.items()}
    (RES / "human_labels.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v.get("supported") for k, v in res["predictions"].items()}, indent=1), res["quality_gate"])


if __name__ == "__main__":
    {"freeze": cmd_freeze, "agreement": cmd_agreement, "final": cmd_final}[sys.argv[1]]()
