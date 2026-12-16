# Paper 6, Path B: semantic retrieval of personal narratives (protocol)

**Status:** written 2026-10-29, before any data was downloaded or inspected. Predictions R1–R6 are fixed now. Any change is logged under Deviations with a date and a reason, and every outcome is reported.

## 1. Purpose and relation to Inquire

Inquire (Paredes et al., CSCW 2017, doi:10.1145/2998181.2998363) proposed using sentences as queries over LiveJournal diaries, ranked by similarity of averaged word2vec vectors. It was evaluated through iterative sessions with qualitative researchers. The paper reports no quantitative retrieval evaluation, according to its abstract. The full text has not yet been inspected.

**This study asks a question Inquire did not:**
> On personal-narrative text, how do lexical retrieval, Inquire-style averaged word vectors, modern sentence embeddings and reranking compare when relevance is defined objectively?

**Contribution type:** a benchmark comparison and a reproducible evaluation. **It is not a new algorithm.**

## 2. Data

**Corpus:** Hippocorpus (Sap et al., ACL 2020), Microsoft Download Center (id 105291), file `hippocorpus-u20220112.zip`, licence O-UDA v1.0.
- 6,854 English, diary-like first-person stories written by crowdworkers. Each story is one of three types:
  - **recalled:** a real event, written by the person it happened to;
  - **imagined:** written by a *different* worker from the recalled story's summary;
  - **retold:** the same author retelling the recalled event months later.
- Only the story text, the summary and the linking IDs are used. Demographic fields are not used.

**Relevance comes from the dataset's own links** (no human labels are needed for the primary tasks):

- **Task T1 (primary): summary → stories.**
  - Each recalled story's author-written summary is a query.
  - The relevant documents are the recalled story, its retold version (if any) and the imagined story written from that summary (if any).
  - This mimics a researcher describing an experience in plain language and looking for people who wrote about it.
- **Task T2 (secondary): retold → recalled.** Each retold story is a query; its recalled original is the single relevant document. The query story itself is excluded from the ranking.

**Split:**
- Query groups are randomly assigned (seed 20261029): **30% development** (used only for debugging and pipeline checks; no tuning beyond that) and **70% test**.
- All systems use fixed published settings, so no hyperparameters are tuned on test.

## 3. Systems

| ID | System | Notes |
|---|---|---|
| S1 | BM25 (Okapi, k1 = 1.5, b = 0.75) over whole stories | Lowercased word tokens |
| S2 | **Inquire-style**: each sentence = the mean of unit-normalised word2vec vectors (GoogleNews 300-d, the embeddings Inquire preferred), stop words removed; cosine similarity. A story's score is its best sentence's score. | Follows Inquire's published description; the full text is unverified (see Deviations) |
| S3 | Sentence embedding `all-MiniLM-L6-v2`; a story's score is its best sentence's score | Apache-2.0 |
| S4 | Strong modern embedding `BAAI/bge-base-en-v1.5`, whole-story embedding (first 512 tokens), cosine; bge's query instruction prefix on queries | MIT |
| S5 | S4's top 50 reranked by cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache-2.0 |
| S6 | Hybrid: reciprocal-rank fusion of S1 and S4 (k = 60) | — |

## 4. Metrics

- **Per query:** nDCG@10 (binary relevance), MRR@10, Recall@10 and Recall@100.
- **Uncertainty:** 95% CIs from 2,000 bootstrap resamples over test queries. Paired differences between systems use the same resamples.
- **Cost:** indexing time, mean query latency (CPU) and model size.
- **Error analysis:** for T1, recall of the *imagined* story (different author, less lexical overlap) is reported separately from recall of the same-author stories (recalled and retold).

## 5. Predictions (fixed before the data are seen)

| ID | Prediction | Supported if (T1 test, unless stated) |
|---|---|---|
| R1 | A modern dense model beats BM25 | S4 − S1 nDCG@10 > 0, with the 95% CI excluding 0 |
| R2 | Inquire-style averaged word2vec trails BM25 | S2 − S1 nDCG@10 < 0, with the CI excluding 0 |
| R3 | Cross-encoder reranking adds at least 0.02 nDCG@10 over S4 | S5 − S4 ≥ 0.02, with the CI lower bound > 0 |
| R4 | The hybrid is at least as good as the best single system | S6 nDCG@10 ≥ max(S1, S4) − 0.01 |
| R5 | Dense retrieval helps most for different-author (imagined) stories | (S4 − S1) Recall@100 is larger for imagined than for same-author relevant documents |
| R6 | On T2 (retold → recalled), dense beats lexical | S4 − S1 MRR@10 > 0, with the CI excluding 0 |

## 6. Optional human-judged extension (not run without the authors)

**Design:** about 20 interview-style queries (e.g. "a time you felt betrayed by a friend"). The top 10 of each system are pooled, and both authors make graded relevance judgments independently, using a written guideline. Agreement is reported (Cohen's κ).

**Status:** this needs the authors' time, so it is prepared but **not run**. No judgments will be produced by an AI model and presented as human judgments.

## 7. Ethics

- The corpus is a public, licensed research dataset of crowd-written stories. No new human-subjects data are collected.
- Demographics are not used.
- Relevance judgments made by the authors on public text are not human-subjects research. A researcher user study would need ethics approval and consent; none is planned.

## Deviations

The SHA-256 of this file before this section was first edited is `139d45c9cdd8a2043f8d19aac97a85aa4a8a38c00392356b4e8de9d5f1849739`.

1. **Clarifications** (2026-10-29, after reading the README and column names but before any retrieval run).
   - **Data file:** `hcV3-stories.csv`, which has the same size as `hippoCorpusV2.csv`. The README gives 6,854 stories: 2,779 recalled, 2,756 imagined and 1,319 retold.
   - **Links:**
     - `recImgPairId` links a recalled story to its imagined counterpart.
     - `recAgnPairId` links a recalled story to its retold version.
     - The relevant set of each T1 query is built from these links, as Section 2 specifies.
   - **Sentences:**
     - Split on `.`, `!` or `?` followed by whitespace.
     - Sentences shorter than 3 words are dropped.
     - A story with no valid sentence is kept whole.
   - **T2 split:** T2 queries take the development/test assignment of their recalled original's group, so the two tasks use the same split.
2. **Run log** (2026-10-30).
   - **Network failure.** The first test run failed while downloading a model, before any scoring.
   - **Fix.** Every model was pre-downloaded with retries (`src/prefetch_models.py`), with exact revisions recorded in `results/model_revisions.json`. The test run is then executed offline (`HF_HUB_OFFLINE=1`).
   - **Development check.** The development-split run (S1 and S3 only) served as the pipeline check, as Section 2 specifies. Its numbers are not used for any prediction.
3. **Reporting notes after the test run** (2026-10-30, results seen). None of these changes a prediction or a verdict.
   - **S5 depth.** S5 re-scores only S4's top 50 and gives every other story a score of −∞. Its ranks 51–100 are therefore arbitrary ties, and its Recall@100 is not meaningful; it is reported as "n/a". R3 uses nDCG@10, which is unaffected.
   - **S5 on T2.** S5 was run on T1 only, as written in the code before the test run. No prediction uses S5 on T2.
   - **Cost.** The protocol asked for indexing time, query latency and model size. The run recorded only total wall-clock time per system and task, on a laptop CPU, including model loading and indexing. These totals are reported as rough guides, with the reranker's time also expressed per query. Separate latency and size measurements were not made.
   - **Imagined stories.** Hippocorpus imagined stories were written by a different worker *prompted with the recalled story's summary*. So for T1 they are different-author stories, but their writers saw the query text. This qualifies the "less lexical overlap" rationale of R5 and is discussed in the paper.
4. **Inquire's full text read; one exploratory check added** (2026-10-31, after all results were seen; the PDF's SHA-256 begins `d720906f`).
   - **How S2 differs from Inquire.** S2 averaged unit-normalized word vectors, which is how the original manuscript described the method. Inquire's "Query Design" section does something slightly different:
     - it takes the count-weighted *sum* of the raw Google News vectors and then normalizes it;
     - its tokens are lowercase;
     - it ranks single sentences and shows those of at least 7 words by default.
   - **The check.** `src/check_inquire_variant.py` scores an Inquire-faithful variant (S2-I) on the test queries and pairs it with the saved BM25 per-query results. It is reported as exploratory.
   - **Verdict unchanged.** R2 is scored on the pre-registered S2 and stays as it was.
5. **Addendum A** (2026-12-12): see `PROTOCOL_ADDENDUM_A.md`.
   - **What it adds:**
     - human relevance labels;
     - newer baselines (S7–S11);
     - an other-author view of T1;
     - predictions R7–R14 and H1–H6.
   - **Timing:** it was committed and pushed alone (commit `1c40d89`) before any of its runs.
   - **Effect on this protocol:** it changes nothing above.
