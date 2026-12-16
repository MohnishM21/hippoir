"""Addendum A computations in order (run in the background; about 18 hours on a laptop CPU):
1. development check on 40 T1 and 40 T2 development queries with S7-S11 (fills the story caches, times S10);
2. the S10 contingency fixed in the addendum: if S10's projected time on the T1 and T2 test queries exceeds
   12 hours, S10 is run on T1 only;
3. T1 test and T1-OA with every system (v1.0 systems re-run and checked against v1.0);
4. T2 test; 5. predictions R7-R14.

python src/run_addendum_pipeline.py
python src/run_addendum_pipeline.py --resume      resume at step 3; the S10 decision is read from the run log
                                                  (--from-test is the same; Addendum A, change 6)

Pause and resume (Addendum A, change 8): from step 3 on, finished work is saved as it is computed (each system's
scores; the rerankers every 25 queries), and a finished task is skipped on a restart. To pause, create the file
experiment/PAUSE (the run stops at its next save point) or stop the process; to continue, delete PAUSE and run with
--resume. The process id is written to results/pipeline.pid.
"""
import os
import sys

from run_addendum import LOG, NEW, RES, Paused, log, predictions, run

N_T1, N_T2, LIMIT_H = 1946, 911, 12


def main():
    (RES / "pipeline.pid").write_text(str(os.getpid()), encoding="utf-8")
    if "--from-test" in sys.argv or "--resume" in sys.argv:
        decision = [ln for ln in LOG.read_text(encoding="utf-8").splitlines() if "S10 contingency:" in ln][-1]
        s10_on_t2 = decision.endswith("S10 on T1 and T2")
        log("pipeline resumed at the test stage; S10 decision from the log: "
            + ("S10 on T1 and T2" if s10_on_t2 else "S10 on T1 only"))
    else:
        log("pipeline start")
        t = run("dev", ["T1", "T2"], NEW, limit=40)
        hours = (t[("T1", "S10")] * N_T1 + t[("T2", "S10")] * N_T2) / 3600
        s10_on_t2 = hours <= LIMIT_H
        log(f"S10 contingency: projected {hours:.1f} h on T1+T2 test (limit {LIMIT_H} h) -> "
            + ("S10 on T1 and T2" if s10_on_t2 else "S10 on T1 only (logged as the addendum's contingency)"))
    run("test", ["T1"], ["S1", "S2", "S3", "S4", "S6", "S5"] + NEW, with_s5=True)  # S3: Addendum A, change 4
    run("test", ["T2"], ["S1", "S4", "S6"] + [s for s in NEW if s != "S10" or s10_on_t2])
    predictions()
    log("pipeline done")


if __name__ == "__main__":
    try:
        main()
    except Paused:
        sys.exit(0)
