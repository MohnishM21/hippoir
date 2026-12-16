# HippoIR: a retrieval benchmark for personal narratives

HippoIR tests how well search systems find **personal stories by meaning**. This is the task qualitative researchers face when they look for people who have written about an experience. It is built from [Hippocorpus](https://www.microsoft.com/en-us/download/details.aspx?id=105291) (Sap et al., ACL 2020). That corpus links each recalled story to two others: an *imagined* story written by a different person from the same summary, and a *retold* version by the same author months later. These links give relevance judgments without any new human labelling.

| Task | Query | Relevant documents | Test queries |
|---|---|---|---|
| **T1** (primary) | The author's 1–3 sentence summary of a recalled story | The recalled story, its imagined counterpart (different author) and its retelling (same author) | 1,946 |
| **T2** | A retold story | Its recalled original (the query's own story is excluded) | 911 |
| **T1-OA** (v1.1) | As T1 | T1's linked stories written by other people; every story by the query's author is removed from the ranking before scoring | 1,798 |
| **T1H** (v1.1) | As T1, for 50 test queries | Graded human judgments (0–3) of pooled stories | 50 |
| **T3** (v1.1) | A short topical query describing a kind of experience (`benchmark/topics_T3.tsv`) | Graded human judgments (0–3) of pooled stories | 20 |

The corpus has 6,854 stories. Development queries (833 for T1, 399 for T2) are for pipeline checks only. The T1H and T3 human labels are being collected and will be added to `benchmark/` when they are final.

## What is in this repository

| Path | Contents |
|---|---|
| `benchmark/` | `splits.tsv`, `qrels_T1.trec`, `qrels_T1_typed.tsv` (relation: recalled, imagined or retold), `qrels_T2.trec`, `manifest.json`. **IDs only, with no Hippocorpus text.** |
| `src/build_benchmark.py` | Rebuilds `benchmark/` and writes the corpus and queries as JSONL to `benchmark/local/` from your own Hippocorpus download |
| `src/evaluate_run.py` | Scores any TREC-format run file with the paper's metrics: nDCG@10, MRR@10, Recall@10/100, and Recall@100 split by different-author versus same-author documents |
| `src/run_retrieval.py` | The six baseline systems (BM25, Inquire-style word2vec, MiniLM, bge-base, cross-encoder rerank, RRF) and the paired bootstrap |
| `src/export_run.py` | Writes a baseline's ranking as a TREC run file |
| `src/check_inquire_variant.py` | The exploratory Inquire-faithful ranker |
| `results/` | Per-query metrics for every system, `results.json` and the model revisions |
| `PROTOCOL.md` | The pre-registered protocol, its six predictions and the dated deviations |
| `PROTOCOL_ADDENDUM_A.md` | Version 1.1 plan, pushed before any of its runs: human relevance labels, newer baselines (S7–S11), the other-author view of T1, and predictions R7–R14 and H1–H6 |
| `benchmark/qrels_T1OA.trec`, `benchmark/exclude_T1OA.tsv` | v1.1: T1 restricted to stories by other people (the query author's own stories are removed before scoring) |
| `src/run_addendum.py`, `src/run_addendum_pipeline.py`, `pipeline.ps1` | The v1.1 systems and runs. The run saves its work as it goes and can be paused and resumed (`pipeline.ps1 status`, `pause`, `stop`, `resume`) |
| `src/check_evaluator.py`, `results/evaluator_check.json` | Scores every run file with `evaluate_run.py` and compares it with the pipeline's per-query results (T1 and T2: 20 system–task pairs, largest difference 0) |
| `benchmark/topics_T3.tsv` | The 20 frozen T3 topics (written and frozen before any system was run on them; Addendum A, change 7) |
| `src/build_pools.py`, `labelling/` | Judgment pools (`pools_pilot.json`, `pools_main.json`: story IDs only), the annotator guidelines and the offline labelling tool (the personal labelling files contain Hippocorpus text and are not distributed) |
| `src/analyse_labels.py` | Agreement (Cohen's kappa), adjudication, the human relevance files and the H1–H6 tests |

## Quick start

1. Download `hippocorpus-u20220112.zip` from the Microsoft Download Center (id 105291). It is under the O-UDA v1.0 licence.
2. Unzip it into `data/hippocorpus/`.
3. Install the dependencies and build the benchmark:

```bash
pip install -r requirements.txt
python src/build_benchmark.py
```

Check that `benchmark/manifest.json` reports `source_sha256` = `1fce3448…49bfb` for `hcV3-stories.csv`.

To score your own system, write a run file (`qid Q0 docid rank score tag`, at least the top 100 per query) and evaluate it:

```bash
python src/evaluate_run.py my_run.trec --task T1 --split test
python src/evaluate_run.py my_run.trec --task T1OA --split test   # v1.1; submit the top 200 per query
```

`evaluate_run.py` reproduces the paper's numbers exactly; for example, the S2 runs from `export_run.py` give T1 nDCG@10 0.3030 and T2 MRR@10 0.0758. `src/check_evaluator.py` repeats this check for every system. Run files themselves are not stored in the repository (about 700 MB); `export_run.py` and `run_addendum.py` regenerate them.

## Baseline results (test split)

S1–S6 are the version 1.0 baselines; S7–S11 were added in version 1.1. Best value per column in bold.

<!-- results:begin (generated by src/make_paper_assets.py) -->
| System | T1 nDCG@10 | T1 R@100 | T1-OA nDCG@10 | T2 MRR@10 |
|---|---|---|---|---|
| S1 BM25 (rank_bm25) | 0.778 | 0.887 | 0.611 | 0.748 |
| S2 Inquire-style word2vec | 0.303 | 0.586 | 0.215 | 0.076 |
| S3 MiniLM, best sentence | 0.511 | 0.817 | 0.400 | 0.364 |
| S4 bge-base-en-v1.5 | 0.777 | 0.937 | 0.644 | 0.755 |
| S5 S4 + cross-encoder rerank (top 50) | 0.834 | n/a | 0.714 | — |
| S6 RRF(S1, S4) | 0.829 | 0.948 | 0.690 | 0.803 |
| S7 BM25, Lucene-style (bm25s) | 0.803 | 0.922 | 0.659 | 0.783 |
| S8 SPLADE++ | 0.832 | 0.948 | 0.719 | 0.811 |
| S9 Qwen3-Embedding-0.6B | 0.774 | 0.934 | 0.666 | 0.700 |
| S10 S9 + gte-reranker-modernbert (top 20) | **0.860** | 0.934 | **0.775** | 0.807 |
| S11 RRF(S7, S9) | 0.852 | **0.958** | 0.739 | **0.812** |

Predictions fixed before the results (R1–R6 in `PROTOCOL.md`, R7–R14 in `PROTOCOL_ADDENDUM_A.md`): 8 of 14 supported (R2, R3, R4, R5, R8, R12, R13, R14); not supported: R1, R6, R7, R9, R10, R11. S5 reranks only 50 stories, so its Recall@100 is not defined; S5 was not run on T2. Per-query values for every system are in `results/`.
<!-- results:end -->

## Intended use and limitations

**Intended use:**
- Evaluating retrieval of first-person narratives.
- In particular, finding stories about the same experience written by different people (T1, imagined stories).

**Limitations:**
- Relevance comes from the corpus's links, so a similar story by an unrelated person counts as non-relevant.
- Imagined-story writers saw the query summary.
- Stories are short, English and crowd-written.
- Demographic fields of Hippocorpus are not used and should not be used to profile authors.

## Licence and attribution

- **Code:** MIT (see `LICENSE`).
- **Benchmark ID files:** derived from Hippocorpus and distributed under its O-UDA v1.0 terms.
- **Human relevance labels (version 1.1):** also distributed under the O-UDA v1.0 terms, like the other benchmark files. The LLM judge's labels (Addendum B), if released, follow the same terms.
- **Hippocorpus text:** not redistributed here.
- **Please cite:**
  - Hippocorpus: Sap, Horvitz, Choi, Smith and Pennebaker, ACL 2020.
  - Inquire, which motivated the task: Paredes et al., CSCW 2017.

## Version 1.1 (in progress)

Version 1.1 adds the following, as planned in `PROTOCOL_ADDENDUM_A.md`:
- the other-author view of T1 (T1-OA) — done;
- five newer baselines: Lucene-style BM25, SPLADE++, Qwen3-Embedding-0.6B, a ModernBERT reranker and a fusion — done, with predictions R7–R14 tested (table above);
- graded human relevance labels for 50 T1 test queries (T1H) and for 20 topical queries (T3) — pools built; labelling under way, then predictions H1–H6.

Every change to the plan after it was committed is dated in the addendum, including the one made after the test results (change 9: T1-OA scored from the run files, which changed no outcome).

`PROTOCOL_ADDENDUM_B.md` adds a separate study: an LLM relevance judge (`src/llm_judge.py`), run only after the human labels are final and compared with them. Its labels go to their own file, `benchmark/labels_llm_claude-opus-5-5.tsv`, and are never mixed with the human labels. That script alone needs the `anthropic` package and Anthropic API access.

The v1.0 splits and relevance files are unchanged. `evaluate_run.py` and `build_benchmark.py` were extended to the new tasks and give identical T1 and T2 results (`src/check_evaluator.py`); `manifest.json` gained the T1-OA query counts.

## Maintenance

The split, the qrels and the evaluator are frozen. Any change gets a new version number and a changelog entry, and earlier versions stay available. Issues and new baseline runs are welcome through the repository's issue tracker.
