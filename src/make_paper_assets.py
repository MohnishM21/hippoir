"""Every number in searchpaper/paper/main.tex, generated from results/results.json and the corpus.
Never edit the generated files by hand.

python src/make_paper_assets.py   -> ../paper/generated/{numbers.tex, tab_results.tex, tab_author.tex, tab_models.tex,
                                     tab_results_all.tex, tab_preds_addA.tex (version 1.1, once the test runs exist)}
                                  and the results table in README.md (between its marker lines)
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from run_retrieval import build_tasks, load, sentences

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GEN = ROOT.parent / "paper" / "generated"
SYS = {"S1": "BM25", "S2": "Inquire-style word2vec", "S3": "MiniLM, best sentence", "S4": "bge-base, whole story",
       "S5": "S4 + cross-encoder rerank", "S6": "RRF of S1 and S4"}
SYS11 = {**SYS, "S7": "BM25, Lucene-style (bm25s)", "S8": "SPLADE++", "S9": "Qwen3-Embedding-0.6B",
         "S10": "S9 + gte-reranker (top 20)", "S11": "RRF of S7 and S9"}
_W = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen",
      "Fourteen"]
WORD = {**{f"S{i}": w for i, w in enumerate(_W[:11], 1)}, **{f"R{i}": w for i, w in enumerate(_W, 1)}}
METRIC = {"ndcg10": "Ndcg", "mrr10": "Mrr", "recall10": "RTen", "recall100": "RHundred"}  # no digits in macro names


def neg(s): return s.replace("-", "$-$", 1) if s.startswith("-") else s
def f3(x): return neg(f"{x:.3f}")
def sg3(x): return neg(f"{x:.3f}") if x < 0 else f"$+${x:.3f}"
def ci(c, fmt=sg3): return f"[{fmt(c[0])}, {fmt(c[1])}]"
def num(n): return f"{n:,}".replace(",", "{,}")


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    r = json.loads((RES / "results.json").read_text())
    d = load()
    t1, t2 = build_tasks(d)
    m = {}
    m["NDocs"] = num(r["n_docs"])
    for t in ("recalled", "imagined", "retold"):
        m[f"N{t.capitalize()}"] = num(int((d["memType"] == t).sum()))
    words = d["story"].astype(str).str.split().str.len()
    m["MeanWords"] = f"{words.mean():.0f}"
    m["MeanSents"] = f"{np.mean([len(sentences(s)) for s in d['story'].astype(str)]):.1f}"
    m["MeanSummaryWords"] = f"{d.loc[d['memType'] == 'recalled', 'summary'].astype(str).str.split().str.len().mean():.0f}"
    test1 = [q for q in t1 if q["split"] == "test"]
    m["NTOneTest"], m["NTTwoTest"] = num(r["n_queries"]["T1"]), num(r["n_queries"]["T2"])
    m["NTOneAll"], m["NTTwoAll"] = num(len(t1)), num(len(t2))
    m["NTOneDev"] = num(sum(q["split"] == "dev" for q in t1))
    m["NTTwoDev"] = num(sum(q["split"] == "dev" for q in t2))
    m["NRelPairs"] = num(sum(len(q["relevant"]) for q in t1))
    m["NWithRetold"] = num(sum(any(d.loc[i, "memType"] == "retold" for i in q["relevant"]) for q in t1))
    m["NWithImagined"] = num(sum(bool(q["imagined"]) for q in t1))
    worker = d["WorkerId"].to_numpy()
    rec_doc = dict(zip(d["AssignmentId"], d["doc"]))
    m["NImgSameWorker"] = num(sum(worker[i] == worker[rec_doc[q["qid"]]] for q in t1 for i in q["imagined"]))
    m["MeanRel"] = f"{np.mean([len(q['relevant']) for q in test1]):.2f}"
    m["ShareWithImagined"] = f"{100 * np.mean([bool(q['imagined']) for q in test1]):.0f}"
    for task in ("T1", "T2"):
        tw = "One" if task == "T1" else "Two"
        for s, v in r[task].items():
            for c in ("ndcg10", "mrr10", "recall10", "recall100"):
                m[f"T{tw}{WORD[s]}{METRIC[c]}"] = f3(v[c])
    for s in ("S1", "S4"):
        m[f"RecImg{WORD[s]}"] = f3(r["T1"][s]["recall100_imagined"])
        m[f"RecSame{WORD[s]}"] = f3(r["T1"][s]["recall100_same_author"])
    p = r["predictions"]
    for k, v in p.items():
        m[f"Verdict{WORD[k]}"] = "supported" if v["supported"] else "not supported"
    m["NSupportedVOne"] = num(sum(v["supported"] for v in p.values()))
    for k in ("R1", "R2", "R3", "R6"):
        m[f"Diff{WORD[k]}"] = sg3(p[k]["diff"]["estimate"])
        m[f"Diff{WORD[k]}CI"] = ci(p[k]["diff"]["ci95"])
    m["GainImg"], m["GainImgCI"] = sg3(p["R5"]["gain_imagined"]["estimate"]), ci(p["R5"]["gain_imagined"]["ci95"])
    m["GainSame"], m["GainSameCI"] = sg3(p["R5"]["gain_same_author"]["estimate"]), ci(p["R5"]["gain_same_author"]["ci95"])
    m["RFourHybrid"], m["RFourBest"] = f3(p["R4"]["S6"]), f3(p["R4"]["best_single"])
    iv = json.loads((RES / "inquire_variant.json").read_text())  # exploratory, PROTOCOL Deviation 4
    m["SIOneNdcg"], m["SITwoMrr"] = f3(iv["T1"]["S2I"]["ndcg10"]), f3(iv["T2"]["S2I"]["mrr10"])
    m["SIDiff"] = sg3(iv["T1"]["S2I_minus_S1_ndcg10"]["estimate"])
    m["SIDiffCI"] = ci(iv["T1"]["S2I_minus_S1_ndcg10"]["ci95"])
    tm = r["timing_s"]
    m["RerankSecPerQuery"] = f"{tm['T1/S5'] / r['n_queries']['T1']:.1f}"
    m["BgeIndexMin"] = f"{tm['T1/S4'] / 60:.0f}"
    m["BmTOneMin"] = f"{tm['T1/S1'] / 60:.0f}"
    # version 1.1 (PROTOCOL_ADDENDUM_A.md): other-author view of T1 and the human-labelled query sets
    bench = ROOT / "benchmark"
    man = json.loads((bench / "manifest.json").read_text())
    m["NTOneOATest"], m["NTOneOADev"] = num(man["T1OA"]["test"]), num(man["T1OA"]["dev"])
    split_of = {}
    for line in (bench / "splits.tsv").read_text().splitlines()[1:]:
        qid, task, sp = line.split("\t")
        if task == "T1":
            split_of[qid] = sp
    oa = [line.split()[0] for line in (bench / "qrels_T1OA.trec").read_text().splitlines() if line.strip()]
    m["NRelPairsOA"] = num(len(oa))
    oa_test = [q for q in oa if split_of[q] == "test"]
    m["MeanRelOA"] = f"{len(oa_test) / len(set(oa_test)):.2f}"
    from build_pools import BUDGET, N_PART_A  # noqa: E402  (Addendum A, sections 2.1-2.2)
    m["NTOneH"] = num(N_PART_A)
    m["BudgetA"], m["BudgetB"] = num(BUDGET["A"]), num(BUDGET["B"])
    pools = ROOT / "labelling" / "pools_main.json"  # depth chosen by the budget rule (Addendum A, section 2.2)
    if pools.exists():
        parts = json.loads(pools.read_text(encoding="utf-8"))["parts"]
        for p in ("A", "B"):
            m[f"PoolDepth{p}"] = num(parts[p]["k"])
            m[f"PoolPairs{p}"] = num(sum(len(v) for v in parts[p]["queries"].values()))
    topics = bench / "topics_T3.tsv"
    if not topics.exists():  # not frozen yet: the draft list, so the paper still compiles
        topics = ROOT / "labelling" / "topics_T3_draft.tsv"
    m["NTThree"] = num(len([x for x in topics.read_text(encoding="utf-8").splitlines()[1:] if x.strip()]))
    # results table: T1 and T2, all systems
    rows = []
    best = {t: {c: max(v[c] for s, v in r[t].items() if not (s == "S5" and c == "recall100"))
                for c in ("ndcg10", "mrr10", "recall10", "recall100")} for t in ("T1", "T2")}

    def cell(t, s, c):
        if t not in r or s not in r[t]:
            return "--"
        if s == "S5" and c == "recall100":
            return "n/a"
        x = r[t][s][c]
        return "\\textbf{" + f3(x) + "}" if abs(x - best[t][c]) < 1e-12 else f3(x)
    for s, name in SYS.items():
        rows.append(f"{s} & {name} & " + " & ".join(cell("T1", s, c) for c in ("ndcg10", "mrr10", "recall10", "recall100"))
                    + " & " + " & ".join(cell("T2", s, c) for c in ("mrr10", "recall10")) + " \\\\")
    tab = ["% Generated by experiment/src/make_paper_assets.py -- do not edit by hand.",
           "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
           " & & \\multicolumn{4}{c}{T1: summary $\\to$ stories} & \\multicolumn{2}{c}{T2: retold $\\to$ recalled} \\\\",
           "\\cmidrule(lr){3-6}\\cmidrule(l){7-8}",
           "ID & System & nDCG@10 & MRR@10 & R@10 & R@100 & MRR@10 & R@10 \\\\", "\\midrule",
           *rows, "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_results.tex").write_text("\n".join(tab) + "\n", encoding="utf-8")
    # T1 Recall@100 by relation, from the typed relevance judgments (S5 ranks only 50 stories, so it is left out)
    rows = [f"{s} & {name} & {f3(r['T1'][s]['recall100_imagined'])} & {f3(r['T1'][s]['recall100_same_author'])} & "
            f"{f3(r['T1'][s]['recall100_same_author'] - r['T1'][s]['recall100_imagined'])} \\\\"
            for s, name in SYS.items() if s != "S5"]
    tab = ["% Generated by experiment/src/make_paper_assets.py -- do not edit by hand.",
           "\\begin{tabular}{@{}llccc@{}}", "\\toprule",
           "ID & System & Other author (imagined) & Same author & Gap \\\\", "\\midrule",
           *rows, "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_author.tex").write_text("\n".join(tab) + "\n", encoding="utf-8")
    # models table: pinned revisions of every model used (v1.0 and Addendum A)
    rev = json.loads((RES / "model_revisions.json").read_text())
    rev.update(json.loads((RES / "model_revisions_addendum.json").read_text()))
    models = [("S2", "word2vec-google-news-300", "word2vec-google-news-300"),
              ("S3", "all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"),
              ("S4--S6", "bge-base-en-v1.5", "BAAI/bge-base-en-v1.5"),
              ("S5", "ms-marco-MiniLM-L-6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
              ("S8", "splade-cocondenser-ensembledistil", "naver/splade-cocondenser-ensembledistil"),
              ("S9--S11", "Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B"),
              ("S10", "gte-reranker-modernbert-base", "Alibaba-NLP/gte-reranker-modernbert-base")]
    def short(r): return r if " " in r else "\\texttt{" + r[:7] + "}"
    rows = [f"{s} & {name} & {short(rev[key])} \\\\" for s, name, key in models]
    tab = ["% Generated by experiment/src/make_paper_assets.py -- do not edit by hand.",
           "\\begin{tabular}{@{}lll@{}}", "\\toprule", "System & Model & Revision \\\\", "\\midrule",
           *rows, "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_models.tex").write_text("\n".join(tab) + "\n", encoding="utf-8")
    n_tab = 3 + v11(m, r) + human(m)
    lines = ["% Generated by experiment/src/make_paper_assets.py -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(m)} macros and {n_tab} tables to {GEN}")


def repro_max_diff():
    """Largest per-query difference between the v1.0 files and the version 1.1 re-runs of the same systems."""
    out = {}
    for f in sorted(RES.glob("per_query_test_T*_S*_rerun.csv")):
        a = pd.read_csv(f).set_index("qid")
        b = pd.read_csv(f.with_name(f.name.replace("_rerun", ""))).set_index("qid")
        cols = [c for c in ("ndcg10", "mrr10", "recall10", "recall100") if c in a and c in b]
        out[f.stem.replace("per_query_test_", "").replace("_rerun", "")] = float(
            (a[cols] - b.loc[a.index, cols]).abs().max().max())
    return out


def v11(m, r):
    """Version 1.1 (PROTOCOL_ADDENDUM_A.md): S7-S11, T1-OA for every system, R7-R14. Skipped until the test runs exist."""
    path = RES / "results_addendum_test.json"
    if not path.exists():
        print("results_addendum_test.json not found: version 1.1 results skipped")
        return 0
    a = json.loads(path.read_text())

    def val(task, s, c):  # v1.0 numbers for v1.0 systems on T1 and T2 (their re-runs are checked against them)
        src = r if task in ("T1", "T2") and s in r.get(task, {}) else a
        v = src.get(task, {}).get(s, {}).get(c)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v
    tw = {"T1": "TOne", "T2": "TTwo", "T1OA": "TOneOA"}
    for task in tw:
        for s in SYS11:
            for c in METRIC:
                v = val(task, s, c)
                if v is not None and not (task in ("T1", "T2") and s in SYS):
                    m[f"{tw[task]}{WORD[s]}{METRIC[c]}"] = f3(v)
    ev = RES / "evaluator_check.json"  # src/check_evaluator.py: released evaluator vs pipeline, every run file
    if ev.exists():
        e = json.loads(ev.read_text())
        if e["errors"]:
            raise SystemExit(f"evaluator check has errors: {e['errors']}")
        # T1 and T2 only: T1-OA files are made by the evaluator itself (Addendum A, change 9), so they are not a check
        n, worst = e["n_checked_independent"], e["largest_difference_independent"]
        m["NEvalChecked"] = num(n)
        m["EvalMaxDiff"] = "0" if worst == 0 else f"{worst:.1e}"
    # cost of the S10 reranker on the T1 test queries, from the run log (same laptop CPU as RerankSecPerQuery)
    hits = re.findall(r"test T1 S10: (\d+) s for (\d+) queries", (RES / "addendum_run_log.txt").read_text(encoding="utf-8"))
    if hits:
        m["RerankTenSecPerQuery"] = f"{int(hits[-1][0]) / int(hits[-1][1]):.1f}"
    # Addendum A change 9: largest change in a T1-OA mean when T1-OA was re-scored from the run files (rounded up)
    old = sorted((RES / "t1oa_argsort").glob("per_query_test_T1OA_S*.csv"))
    if old:
        ch = max(abs(float(pd.read_csv(f)[c].mean() - pd.read_csv(RES / f.name)[c].mean()))
                 for f in old for c in ("ndcg10", "mrr10", "recall10", "recall100"))
        m["TOneOARescoreMaxChange"] = f"{np.ceil(ch * 1e4) / 1e4:.4f}"
    rep = repro_max_diff()
    m["NReproChecked"] = num(len(rep))
    m["ReproMaxDiff"] = "0" if max(rep.values(), default=0) == 0 else f"{max(rep.values()):.1e}"
    p = a.get("predictions", {})
    for k, v in p.items():
        m[f"Verdict{WORD[k]}"] = "supported" if v["supported"] else "not supported"
        if "diff" in v:
            m[f"Diff{WORD[k]}"], m[f"Diff{WORD[k]}CI"] = sg3(v["diff"]["estimate"]), ci(v["diff"]["ci95"])
    if "R13" in p:
        m["RThirteenFusion"], m["RThirteenBest"] = f3(p["R13"]["S11"]), f3(p["R13"]["best_input"])
    m["NSupportedAddA"] = num(sum(v["supported"] for v in p.values()))
    m["NPredAddA"] = num(len(p))
    # Exploratory comparisons, chosen after the test results and labelled as such (Addendum A, change 10)
    if p:
        from run_addendum import paired
        for key, (t, x, y, c) in {"ExpSevenFour": ("T1", "S7", "S4", "ndcg10"), "ExpSevenNine": ("T1", "S7", "S9", "ndcg10"),
                                  "ExpOANineSeven": ("T1OA", "S9", "S7", "ndcg10")}.items():
            e = paired(t, x, y, c)
            m[key], m[key + "CI"] = sg3(e["estimate"]), ci(e["ci95"])

    # all systems: T1, T1-OA and T2 (S5 ranks only 50 stories; S10 keeps S9's order below rank 20)
    cols = [("T1", "ndcg10"), ("T1", "mrr10"), ("T1", "recall100"), ("T1OA", "ndcg10"), ("T1OA", "recall100"),
            ("T2", "mrr10"), ("T2", "recall10")]

    def ok(s, c): return not (s == "S5" and c == "recall100")
    best = {(t, c): max((val(t, s, c) for s in SYS11 if ok(s, c) and val(t, s, c) is not None), default=None)
            for t, c in cols}

    def cell(t, s, c):
        v = val(t, s, c)
        if not ok(s, c):
            return "n/a"
        if v is None:
            return "--"
        return "\\textbf{" + f3(v) + "}" if abs(v - best[(t, c)]) < 1e-12 else f3(v)
    rows = []
    for s, name in SYS11.items():
        if s == "S7":
            rows.append("\\midrule")
        rows.append(f"{s} & {name} & " + " & ".join(cell(t, s, c) for t, c in cols) + " \\\\")
    tab = ["% Generated by experiment/src/make_paper_assets.py -- do not edit by hand.",
           "\\begin{tabular}{@{}llccccccc@{}}", "\\toprule",
           " & & \\multicolumn{3}{c}{T1: summary $\\to$ stories} & \\multicolumn{2}{c}{T1-OA: other authors} & "
           "\\multicolumn{2}{c}{T2: retold $\\to$ recalled} \\\\",
           "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
           "ID & System & nDCG@10 & MRR@10 & R@100 & nDCG@10 & R@100 & MRR@10 & R@10 \\\\", "\\midrule",
           *rows, "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_results_all.tex").write_text("\n".join(tab) + "\n", encoding="utf-8")

    # rows R7-R14 for the predictions table
    test = {"R7": "R7: S7 $\\equiv$ S1, $\\pm$0.02 (T1)", "R8": "R8: S8 beats S1 (T1)", "R9": "R9: S9 beats S4 (T1)",
            "R10": "R10: S9 beats S1 (T1)", "R11": "R11: S9 beats S1 (T2 MRR@10)",
            "R12": "R12: S10 $-$ S9 $\\geq 0.02$ (T1)", "R13": "R13: S11 $\\geq$ best of S7, S9 $-$ 0.01 (T1)",
            "R14": "R14: S9 beats S1 (T1-OA)"}
    rows = []
    for k, label in test.items():
        if k not in p:
            continue
        w = WORD[k]
        est = (f"\\RThirteenFusion{{}} vs \\RThirteenBest" if k == "R13" else f"\\Diff{w}{{}} \\Diff{w}CI")
        rows.append(f"{label} & {est} & \\Verdict{w} \\\\")
    # A macro, input in the preamble: an \input inside a tabular cannot be followed by \midrule.
    (GEN / "tab_preds_addA.tex").write_text("% Generated by experiment/src/make_paper_assets.py -- do not edit by hand.\n"
                                            + "\\newcommand{\\PredRowsAddA}{%\n" + "\n".join(rows) + "}\n",
                                            encoding="utf-8")
    readme_results(val, {**r.get("predictions", {}), **p})
    return 2


README_NAMES = {"S1": "BM25 (rank_bm25)", "S2": "Inquire-style word2vec", "S3": "MiniLM, best sentence",
                "S4": "bge-base-en-v1.5", "S5": "S4 + cross-encoder rerank (top 50)", "S6": "RRF(S1, S4)",
                "S7": "BM25, Lucene-style (bm25s)", "S8": "SPLADE++", "S9": "Qwen3-Embedding-0.6B",
                "S10": "S9 + gte-reranker-modernbert (top 20)", "S11": "RRF(S7, S9)"}


def readme_results(val, preds):
    """The README's results table and prediction outcomes, written between its two marker lines."""
    cols = [("T1", "ndcg10", "T1 nDCG@10"), ("T1", "recall100", "T1 R@100"), ("T1OA", "ndcg10", "T1-OA nDCG@10"),
            ("T2", "mrr10", "T2 MRR@10")]

    def ok(s, c): return not (s == "S5" and c == "recall100")
    best = {(t, c): max(v for s in SYS11 if ok(s, c) and (v := val(t, s, c)) is not None) for t, c, _ in cols}

    def cell(t, s, c):
        v = val(t, s, c)
        if not ok(s, c):
            return "n/a"
        if v is None:
            return "—"
        return f"**{v:.3f}**" if abs(v - best[(t, c)]) < 1e-12 else f"{v:.3f}"
    lines = ["| System | " + " | ".join(h for *_, h in cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {s} {README_NAMES[s]} | " + " | ".join(cell(t, s, c) for t, c, _ in cols) + " |" for s in SYS11]
    order = sorted(preds, key=lambda k: int(k[1:]))
    yes = [k for k in order if preds[k]["supported"] is True]
    no = [k for k in order if preds[k]["supported"] is False]
    lines += ["", f"Predictions fixed before the results (R1–R6 in `PROTOCOL.md`, R7–R14 in `PROTOCOL_ADDENDUM_A.md`): "
              f"{len(yes)} of {len(order)} supported ({', '.join(yes)}); not supported: {', '.join(no)}. "
              "S5 reranks only 50 stories, so its Recall@100 is not defined; S5 was not run on T2. "
              "Per-query values for every system are in `results/`."]
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    eol = "\r\n" if b"\r\n" in path.read_bytes() else "\n"  # keep the file's own line endings
    begin, end = "<!-- results:begin (generated by src/make_paper_assets.py) -->", "<!-- results:end -->"
    if begin not in text or end not in text:
        print("README.md has no results markers: README table not written")
        return
    head, rest = text.split(begin, 1)
    with open(path, "w", encoding="utf-8", newline=eol) as f:
        f.write(head + begin + "\n" + "\n".join(lines) + "\n" + end + rest.split(end, 1)[1])
    print("wrote the README results table")


def human(m):
    """Human labels (PROTOCOL_ADDENDUM_A.md sections 2 and 5): agreement, H1-H6 and every pooled system on T1H and T3,
    from results/human_labels.json (src/analyse_labels.py final). Skipped until the labels exist."""
    path = RES / "human_labels.json"
    if not path.exists():
        print("human_labels.json not found: human-label results skipped")
        return 0
    h = json.loads(path.read_text())
    ag = h["agreement"]["all"]
    pct = lambda x: f"{100 * x:.0f}\\%"  # noqa: E731
    m["NPairsLabelled"], m["NDiscussed"] = num(ag["n_pairs"]), num(h["n_discussed"])
    m["KappaBin"], m["KappaBinCI"] = f3(ag["kappa_binary"]["estimate"]), ci(ag["kappa_binary"]["ci95"], f3)
    m["KappaLin"], m["KappaLinCI"] = f3(ag["kappa_linear"]["estimate"]), ci(ag["kappa_linear"]["ci95"], f3)
    m["RawAgreeBin"] = pct(ag["raw_agreement_binary"]["estimate"])
    m["QualityGate"] = h["quality_gate"]
    p = h["predictions"]
    m["LinkPrecSame"], m["LinkPrecImg"] = pct(p["H1"]["recalled_retold"]), pct(p["H1"]["imagined"])
    m["ShareUnlinkedRel"] = pct(p["H2"]["share_queries_with_unlinked_relevant"])
    m["MeanUnlinkedRel"] = f"{p['H2']['mean_unlinked_relevant']:.1f}"
    m["TauLinkHuman"] = f3(p["H3"]["kendall_tau"])
    m["NTauSystems"] = num(len(p["H3"]["systems"]))
    for k, key in (("HFour", "diff_in_diff"), ("HFive", "diff")):
        v = p["H" + ("4" if k == "HFour" else "5")][key]
        m[f"Diff{k}"], m[f"Diff{k}CI"] = sg3(v["estimate"]), ci(v["ci95"])
    m["MeanRelTThree"] = f"{p['H6']['mean_relevant_per_topic']:.1f}"

    def verdict(v): return v if isinstance(v, str) else ("supported" if v else "not supported")
    hw = {"H1": "HOne", "H2": "HTwo", "H3": "HThree", "H4": "HFour", "H5": "HFive", "H6": "HSix"}
    for k, w in hw.items():
        m[f"Verdict{w}"] = verdict(p[k]["supported"])
    m["NSupportedH"] = num(sum(v["supported"] is True for v in p.values()))
    # wording fixed by the quality gate of PROTOCOL_ADDENDUM_A.md section 2.5
    m["QualityGateText"] = {
        "use": "at or above the 0.60 that Addendum~A set for using the labels as planned",
        "use with caveat": "between the 0.40 and 0.60 of Addendum~A's rule, so the labels are used with this low "
                           "agreement stated",
        "unreliable": "below the 0.40 of Addendum~A's rule, so the labels are reported as unreliable and are not used "
                      "to compare systems"}[h["quality_gate"]]
    m["HSummary"] = (f"{m['NSupportedH']} of the six predictions on the human labels were supported"
                     if h["quality_gate"] != "unreliable" else "the six predictions on the human labels were untestable")
    rows = ["H1: links are precise & \\LinkPrecSame{}, \\LinkPrecImg & \\VerdictHOne \\\\",
            "H2: links miss relevant stories & \\ShareUnlinkedRel{} of queries & \\VerdictHTwo \\\\",
            "H3: same system order & $\\tau=$ \\TauLinkHuman & \\VerdictHThree \\\\",
            "H4: human labels favour S9 over S1 & \\DiffHFour{} \\DiffHFourCI & \\VerdictHFour \\\\",
            "H5: S9 beats S1 (T3 nDCG@10) & \\DiffHFive{} \\DiffHFiveCI & \\VerdictHFive \\\\",
            "H6: $\\geq 5$ relevant per T3 topic & \\MeanRelTThree{} & \\VerdictHSix \\\\"]
    (GEN / "tab_preds_h.tex").write_text("% Generated by experiment/src/make_paper_assets.py -- do not edit by hand.\n"
                                         + "\\newcommand{\\PredRowsH}{%\n" + "\n".join(rows) + "}\n", encoding="utf-8")
    # every system with human-label results; pooled systems first, as in the pools
    sy = h["systems"]
    order = [s for s in SYS11 if s in sy and "T1H" in sy[s]]
    cols = [("T1H", "link_ndcg10_same_queries"), ("T1H", "ndcg10"), ("T1H", "ndcg10_condensed"), ("T1H", "p10"),
            ("T1H", "judged10"), ("T3", "ndcg10"), ("T3", "p10"), ("T3", "judged10")]

    def get(s, t, c):
        v = sy[s].get(t, {}).get(c)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v
    best = {tc: max((get(s, *tc) for s in order if get(s, *tc) is not None), default=None) for tc in cols[:4] + cols[5:7]}

    def cell(s, t, c):
        v = get(s, t, c)
        if v is None:
            return "--"
        txt = f"{v:.2f}" if c == "judged10" else f3(v)
        return "\\textbf{" + txt + "}" if (t, c) in best and abs(v - best[(t, c)]) < 1e-12 else txt
    rows = [f"{s} & " + " & ".join(cell(s, t, c) for t, c in cols) + " \\\\" for s in order]
    tab = ["% Generated by experiment/src/make_paper_assets.py -- do not edit by hand.",
           "\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
           " & \\multicolumn{5}{c}{T1H (\\NTOneH{} T1 test queries)} & \\multicolumn{3}{c}{T3 (\\NTThree{} topics)} \\\\",
           "\\cmidrule(lr){2-6}\\cmidrule(l){7-9}",
           " & Link & nDCG & nDCG$'$ & P@10 & Judged & nDCG & P@10 & Judged \\\\", "\\midrule",
           *rows, "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_human.tex").write_text("\n".join(tab) + "\n", encoding="utf-8")
    return 2


if __name__ == "__main__":
    main()
