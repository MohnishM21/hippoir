"""LLM relevance judge (PROTOCOL_ADDENDUM_B.md). Its labels are kept apart from the human labels.

Steps (each prints what it did; nothing is sent to the API without --submit):

python src/llm_judge.py build --stage main      requests -> labelling/local/llm_requests_main.jsonl (contains story text)
python src/llm_judge.py build --stage main --repeat     the 20% repeat sample, as a separate request file
python src/llm_judge.py count --stage main      input tokens of every request, for the written cost estimate (API)
python src/llm_judge.py submit --stage main     sends one batch; refuses before the human labels are final
python src/llm_judge.py submit --stage main --only-failed <id>   the single retry of that batch's failures
python src/llm_judge.py collect --batch <id>     writes benchmark/labels_llm_claude-opus-5-5.tsv (identifiers + labels)

Credentials: `ant auth login` (or ANTHROPIC_API_KEY). The `anthropic` package is imported only by count, submit
and collect.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_retrieval import ROOT, build_tasks, load

MODEL = "claude-opus-5-5"  # Addendum B section 3; no fallback model
EFFORT = "medium"
MAX_TOKENS = 16000
REPEAT_SEED, REPEAT_SHARE = 20261214, 0.20
LAB = ROOT / "labelling"
LOCAL = LAB / "local"  # git-ignored: request files contain Hippocorpus text
OUT = ROOT / "benchmark" / f"labels_llm_{MODEL}.tsv"
LOG = ROOT / "results" / "llm_judge_log.txt"
HUMAN_FINAL = ROOT / "results" / "human_labels.json"  # written by analyse_labels.py final

SYSTEM = """You are one of the relevance annotators for a research test collection. Follow the annotator guidelines below exactly, as a careful human annotator would. You will see one query and one story; judge only that story. Answer only with the JSON object requested.

<guidelines>
{GUIDELINES}
</guidelines>"""
USER_A = """Part A. Query (a summary of one person's experience): {QUERY}

Story:
{STORY}

Give the grade (0, 1, 2 or 3) following the guidelines, and say whether the story describes the same specific event as the summary."""
USER_B = """Part B. Query (a kind of experience): {QUERY}

Story:
{STORY}

Give the grade (0, 1, 2 or 3) following the guidelines."""
GRADE = {"type": "integer", "enum": [0, 1, 2, 3]}
SCHEMA = {
    "A": {"type": "object", "properties": {"grade": GRADE, "same_event": {"type": "boolean"}},
          "required": ["grade", "same_event"], "additionalProperties": False},
    "B": {"type": "object", "properties": {"grade": GRADE}, "required": ["grade"], "additionalProperties": False},
}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def guidelines():
    """GUIDELINES.md without its final section, 'Using the tool' (Addendum B section 3)."""
    text = (LAB / "GUIDELINES.md").read_text(encoding="utf-8")
    cut = text.index("\n## Using the tool")
    return text[:cut].rstrip() + "\n", hashlib.sha256(text.encode("utf-8")).hexdigest()


def pairs(stage):
    """(part, qid, query text, docid) for every pooled pair of the stage, in a fixed order."""
    pools = json.loads((LAB / f"pools_{stage}.json").read_text(encoding="utf-8"))
    d = load()
    t1, _ = build_tasks(d)
    qtext = {q["qid"]: q["query"] for q in t1}
    topics = LAB / "pilot_topics.tsv" if stage == "pilot" else ROOT / "benchmark" / "topics_T3.tsv"
    t = pd.read_csv(topics, sep="\t")
    qtext.update(dict(zip(t["qid"], t["text"])))
    out = []
    for part in ("A", "B"):
        for qid in sorted(pools["parts"][part]["queries"]):
            for docid in sorted(pools["parts"][part]["queries"][qid]):
                out.append((part, qid, qtext[qid], docid))
    return out, dict(zip(d["AssignmentId"], d["story"].astype(str)))


def request_file(stage, repeat):
    return LOCAL / f"llm_requests_{stage}{'_repeat' if repeat else ''}.jsonl"


def cmd_build(a):
    guide, guide_sha = guidelines()
    system = SYSTEM.replace("{GUIDELINES}", guide)
    items, story = pairs(a.stage)
    if a.repeat:
        rng = np.random.default_rng(REPEAT_SEED)
        keep = set(rng.choice(len(items), int(round(REPEAT_SHARE * len(items))), replace=False).tolist())
        items = [x for i, x in enumerate(items) if i in keep]
    LOCAL.mkdir(parents=True, exist_ok=True)
    path = request_file(a.stage, a.repeat)
    with path.open("w", encoding="utf-8") as f:
        for i, (part, qid, query, docid) in enumerate(items):
            user = (USER_A if part == "A" else USER_B).replace("{QUERY}", query).replace("{STORY}", story[docid])
            params = {"model": MODEL, "max_tokens": MAX_TOKENS,
                      "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      "messages": [{"role": "user", "content": user}],
                      "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA[part]}}}
            cid = f"{a.stage}-{'r' if a.repeat else 'f'}-{i:05d}"  # API ids allow [A-Za-z0-9_-], at most 64
            f.write(json.dumps({"custom_id": cid, "part": part, "qid": qid, "docid": docid, "params": params},
                               ensure_ascii=False) + "\n")
    log(f"build {a.stage}{' repeat' if a.repeat else ''}: {len(items)} requests -> {path.name}; "
        f"GUIDELINES.md sha256 {guide_sha}")


def read_requests(stage, repeat):
    return [json.loads(x) for x in request_file(stage, repeat).read_text(encoding="utf-8").splitlines()]


def cmd_count(a):
    import anthropic

    client = anthropic.Anthropic()
    reqs = read_requests(a.stage, a.repeat)
    total = 0
    for r in reqs:
        p = r["params"]
        total += client.messages.count_tokens(model=p["model"], system=p["system"],
                                              messages=p["messages"]).input_tokens
    log(f"count {a.stage}{' repeat' if a.repeat else ''}: {len(reqs)} requests, {total} input tokens in all "
        f"(before caching; the output schema adds a little); output tokens depend on thinking and are not counted")


def cmd_submit(a):
    if not HUMAN_FINAL.exists():  # Addendum B section 1: the judge runs only after the human labels are final
        raise SystemExit("Refused: the adjudicated human labels are not final (results/human_labels.json is missing).")
    if not a.cost_approved:
        raise SystemExit("Refused: pass --cost-approved once the authors have approved the written cost estimate.")
    import anthropic

    client = anthropic.Anthropic()
    reqs = read_requests(a.stage, a.repeat)
    if a.only_failed:  # Addendum B section 3: one retry, in a new batch
        failed = set(pd.read_csv(ROOT / "results" / f"llm_failed_{a.only_failed}.tsv", sep="\t")["custom_id"])
        reqs = [r for r in reqs if r["custom_id"] in failed]
    batch = client.messages.batches.create(requests=[{"custom_id": r["custom_id"], "params": r["params"]}
                                                     for r in reqs])
    retry = f", retry of {a.only_failed}" if a.only_failed else ""
    log(f"submit {a.stage}{' repeat' if a.repeat else ''}{retry}: {len(reqs)} requests, batch {batch.id}")


def cmd_collect(a):
    import anthropic

    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(a.batch)
    if batch.processing_status != "ended":
        raise SystemExit(f"batch {a.batch} is {batch.processing_status}; try again later")
    stage = a.stage
    reqs = {r["custom_id"]: r for rep in (False, True) if request_file(stage, rep).exists()
            for r in read_requests(stage, rep)}
    rows, raw, failed = [], [], []
    for res in client.messages.batches.results(a.batch):
        r = reqs[res.custom_id]
        base = {"custom_id": res.custom_id, "run": "repeat" if "-r-" in res.custom_id else "first",
                "part": r["part"], "qid": r["qid"], "docid": r["docid"], "batch": a.batch}
        if res.result.type != "succeeded":
            failed.append({**base, "status": res.result.type})
            continue
        msg = res.result.message
        raw.append({**base, "message": msg.to_dict()})
        text = next((b.text for b in msg.content if b.type == "text"), None)
        if msg.stop_reason != "end_turn" or text is None:
            failed.append({**base, "status": f"stop_reason={msg.stop_reason}"})
            continue
        try:
            out = json.loads(text)
            grade = int(out["grade"])
            assert grade in (0, 1, 2, 3)
        except (ValueError, KeyError, AssertionError):
            failed.append({**base, "status": "unparsable"})
            continue
        rows.append({**base, "grade": grade, "same_event": out.get("same_event", ""), "model": msg.model})
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / f"llm_raw_{a.batch}.jsonl").open("w", encoding="utf-8") as f:  # local: echoes no story text,
        for x in raw:                                                               # but kept with the requests
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    new = pd.DataFrame(rows)
    old = pd.read_csv(OUT, sep="\t") if OUT.exists() else pd.DataFrame()
    pd.concat([old, new]).to_csv(OUT, sep="\t", index=False)
    pd.DataFrame(failed).to_csv(ROOT / "results" / f"llm_failed_{a.batch}.tsv", sep="\t", index=False)
    log(f"collect {a.batch}: {len(rows)} labels -> {OUT.name}; {len(failed)} to retry once (results/llm_failed_*)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "count", "submit", "collect"])
    ap.add_argument("--stage", choices=["pilot", "main"], default="main")
    ap.add_argument("--repeat", action="store_true", help="the 20%% repeat sample (Addendum B section 2)")
    ap.add_argument("--batch", help="batch id, for collect")
    ap.add_argument("--cost-approved", action="store_true")
    ap.add_argument("--only-failed", metavar="BATCH", help="submit only the failed requests of that batch, once")
    a = ap.parse_args()
    {"build": cmd_build, "count": cmd_count, "submit": cmd_submit, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
