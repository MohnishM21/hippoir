# HippoIR: a retrieval benchmark for personal narratives

HippoIR tests how well search systems find **personal stories by meaning**. This is the task qualitative researchers face when they look for people who have written about an experience. It is built from [Hippocorpus](https://www.microsoft.com/en-us/download/details.aspx?id=105291) (Sap et al., ACL 2020). That corpus links each recalled story to two others: an *imagined* story written by a different person from the same summary, and a *retold* version by the same author months later. These links give relevance judgments without any new human labelling.

| Task | Query | Relevant documents | Test queries |
|---|---|---|---|
| **T1** (primary) | The author's 1–3 sentence summary of a recalled story | The recalled story, its imagined counterpart (different author) and its retelling (same author) | 1,946 |
| **T2** | A retold story | Its recalled original (the query's own story is excluded) | 911 |

The corpus has 6,854 stories. Development queries (833 for T1, 399 for T2) are for pipeline checks only.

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
```

`evaluate_run.py` reproduces the paper's numbers exactly; for example, the S2 runs from `export_run.py` give T1 nDCG@10 0.3030 and T2 MRR@10 0.0758.

## Baseline results (test split)

| System | T1 nDCG@10 | T1 R@100 | T2 MRR@10 |
|---|---|---|---|
| S1 BM25 | 0.778 | 0.887 | 0.748 |
| S2 Inquire-style word2vec | 0.303 | 0.586 | 0.076 |
| S3 MiniLM, best sentence | 0.511 | 0.817 | 0.364 |
| S4 bge-base-en-v1.5 | 0.777 | 0.937 | 0.755 |
| S5 S4 + cross-encoder rerank (top 50) | **0.834** | n/a | — |
| S6 RRF(S1, S4) | 0.829 | **0.948** | **0.803** |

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
- **Hippocorpus text:** not redistributed here.
- **Please cite:**
  - Hippocorpus: Sap, Horvitz, Choi, Smith and Pennebaker, ACL 2020.
  - Inquire, which motivated the task: Paredes et al., CSCW 2017.

## Maintenance

The split, the qrels and the evaluator are frozen. Any change gets a new version number and a changelog entry, and earlier versions stay available. Issues and new baseline runs are welcome through the repository's issue tracker.
