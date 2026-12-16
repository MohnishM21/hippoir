"""Check the released evaluator against the pipeline: every test run file in runs/, scored by evaluate_run.py,
must give the same per-query metrics as the pipeline's per-query files (T1 runs are also scored as T1-OA).

S5 keeps only its 50 reranked stories above the rest, so its Recall@100 is not compared (it is n/a in the paper).

Since Addendum A change 9 (2026-12-16) the pipeline scores T1-OA with this evaluator from the T1 run files, so the T1-OA
comparison only confirms that those files are current. The independent check is T1 and T2; the paper reports that count.

python src/check_evaluator.py   -> results/evaluator_check.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_run import per_query, read_run

ROOT = Path(__file__).resolve().parents[1]
RES, RUNS = ROOT / "results", ROOT / "runs"
COLS = ("ndcg10", "mrr10", "recall10", "recall100", "recall100_imagined", "recall100_same_author")


def pipeline_file(task, system):
    f = RES / f"per_query_test_{task}_{system}.csv"
    rerun = f.with_name(f.stem + "_rerun.csv")
    return rerun if rerun.exists() else f  # the re-run made this run file; the v1.0 file is checked against it elsewhere


def compare(run, task, system):
    f = pipeline_file(task, system)
    if not f.exists():
        return None
    a = pd.DataFrame(per_query(run, task, "test")).set_index("qid")
    b = pd.read_csv(f, dtype={"qid": str}).set_index("qid")
    if set(a.index) != set(b.index):
        return {"file": f.name, "error": f"query sets differ: {len(a)} evaluated, {len(b)} in the pipeline file"}
    cols = [c for c in COLS if c in a and c in b and not (system == "S5" and c.startswith("recall100"))]
    diff = (a[cols] - b.loc[a.index, cols]).abs()
    return {"file": f.name, "n_queries": len(a), "max_abs_diff": float(np.nanmax(diff.to_numpy())),
            "by_metric": {c: float(np.nanmax(diff[c].to_numpy())) for c in cols}}


def main():
    out = {}
    for path in sorted(RUNS.glob("*_test.trec")):
        system, task, _ = path.stem.split("_")
        if task not in ("T1", "T2"):
            continue
        run = read_run(path)
        for t in ([task, "T1OA"] if task == "T1" else [task]):
            r = compare(run, t, system)
            if r is not None:
                out[f"{system}/{t}"] = r
                print(f"{system:>4} {t:<5} " + (r.get("error") or f"max |diff| {r['max_abs_diff']:.1e} "
                                                f"over {r['n_queries']} queries"), flush=True)
    worst = max((r["max_abs_diff"] for r in out.values() if "max_abs_diff" in r), default=None)
    errors = [k for k, r in out.items() if "error" in r]
    indep = {k: r for k, r in out.items() if not k.endswith("/T1OA")}
    summary = {"checked": out, "n_checked": len(out), "largest_difference": worst, "errors": errors,
               "n_checked_independent": len(indep),
               "largest_difference_independent": max((r["max_abs_diff"] for r in indep.values()
                                                      if "max_abs_diff" in r), default=None)}
    (RES / "evaluator_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{len(out)} run/task pairs checked; largest difference {worst}; errors: {errors or 'none'}")


if __name__ == "__main__":
    main()
