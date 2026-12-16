# HippoIR protocol, Addendum A: human relevance labels and newer baselines

**Status:** written 2026-12-12. **This addendum precedes any new result:**
- No system in Section 3 has been run.
- No pool has been built.
- No human label exists.

It extends `PROTOCOL.md`, which is unchanged: version 1.0's splits, link-based relevance files, predictions R1–R6 and their verdicts all stand.

**What this addendum fixes:**
- the human labelling design;
- five new systems;
- a new "other-author" view of T1;
- predictions R7–R14 and H1–H6.

**Reporting:**
- Every outcome is reported, including predictions that are not supported.
- Any later change is logged at the end with a date and a reason.

**Why:** a review of version 1.0 (26 Nov 2026) found three problems:
1. The link-based labels were never checked by people.
2. T1 queries are their author's own summary, so T1 is close to finding a known item.
3. The baselines are dated.

This addendum addresses all three.

## 1. How the new labels relate to the existing ones

- **The v1.0 link-based relevance files stay the primary labels for T1 and T2**, and they are not edited. The human labels are a separate, smaller, graded relevance set.
- **Purpose of the human labels:**
  - **(a) Link precision:** are linked stories relevant to the query in a person's judgment?
  - **(b) Link completeness:** how many unlinked stories in the systems' top ranks are relevant?
  - **(c) Robustness:** do the conclusions about systems change under human labels?
- **Where they are released:** as version 1.1 files next to the v1.0 files:
  - `qrels_T1H.trec`: graded human labels for 50 T1 test queries;
  - `qrels_T3.trec` and `topics_T3.tsv`: 20 topical queries, defined below;
  - each annotator's raw labels, under pseudonyms (A1, A2).
- **Relevance notions differ.** Link labels mean *the same event*: the recalled story, its retelling, or an imagined story written from its summary. The human scale in Section 2.3 asks whether a story is about *the same kind of experience*, which is what a researcher collecting accounts needs. The paper reports the two separately.

## 2. Human relevance judgments

### 2.1 Query sets

- **Part A, T1H (50 queries):**
  - **Selection:** drawn uniformly at random, without replacement, from the 1,946 T1 test queries. The draw is `numpy.random.default_rng(20261212).choice(sorted(T1 test qids), 50, replace=False)`.
  - **Text:** the query is the author's summary, as in T1.
- **Part B, T3 (20 topical queries):**
  - **Form:** short, interview-style descriptions of a kind of experience, as in `PROTOCOL.md` §6.
  - **There are no link labels.** Relevance comes only from the human judgments.
  - **Draft list:** the 20 below.
    - It was drafted with the help of an AI assistant (Claude) from §6's example and common life events, *without searching the corpus or running any system*.
    - The authors may edit it until it is frozen in `topics_T3.tsv`.
    - The freeze happens **before any system is run on these queries**, and its date is logged under Changes.
    1. A time you felt betrayed by a friend
    2. Losing a pet you loved
    3. The death of a grandparent
    4. The birth of a baby in your family
    5. A wedding where something went wrong
    6. Your first day at a new job
    7. Being laid off or fired from a job
    8. Moving to a new city or a new home
    9. A car accident or a near miss on the road
    10. A medical emergency involving someone close to you
    11. Meeting someone again after many years apart
    12. A surprise party or a surprise visit
    13. A trip or vacation that did not go as planned
    14. Graduating from high school or college
    15. A breakup or the end of a relationship
    16. An argument with a family member
    17. Waiting anxiously for news about a job offer or an exam result
    18. Proposing to someone or being proposed to
    19. Helping a stranger, or being helped by one
    20. Going to a concert, festival or sports game
- **Pilot (not evaluated):**
  - **Material:** 4 T1 *development* queries (`default_rng(20261213)`) and 2 extra topical queries ("Getting a new pet", "A day at the beach"). They are pooled the same way as the main sets.
  - **Use:** both annotators label the pilot independently, then discuss it to calibrate.
  - **Changes allowed:** the guideline wording may be clarified after the pilot, logged and dated, before main labelling. The scale itself does not change.
  - **Exclusion:** pilot labels are never used in any result.

### 2.2 Pools

- **Pooled systems:** S1, S4, S5, S6 and the new S7–S11 (Section 3).
  - S2 and S3 are not pooled. They are by far the weakest v1.0 systems on T1 (nDCG@10 0.303 and 0.511), so pooling them would spend much of the judging budget on stories that are rarely relevant.
  - S2 and S3 are still scored on the human labels, with the share of their top-10 stories that were judged reported alongside.
- **Depth:** pool depth *k* is the same for every query within a part.
  - *k* is the largest value in (10, 8, 6, 5, 4, 3) for which the pool fits the budget.
  - **Budget per annotator:** 750 (query, story) pairs for Part A and 450 for Part B, about 1,200 in total (roughly 10–15 hours).
  - **Part A additions:** the pool also always contains every linked story of the query, so link precision covers every link.
  - **The rule uses pool sizes only, never relevance.** The chosen *k* and the pool sizes are logged under Changes before labelling starts.
- **Order:**
  - Within a query, stories are shown in a random order, with a different seed per annotator.
  - Queries are shown in a random order, with Part A and Part B in separate sessions.

### 2.3 Scale and guideline (summary; the full text goes in `labelling/GUIDELINES.md`)

**The question to ask:** would a qualitative researcher who wants accounts of *the experience the query describes* keep this story as an example?
- Who, when and where need not match.
- The core experience must match: what happened, and the writer's relation to it.

| Grade | Label | Meaning |
|---|---|---|
| 3 | Highly relevant | The story is centrally about the experience the query describes; a clear example. |
| 2 | Relevant | The story clearly contains that experience, but it is not the main focus, or an important detail differs (for example, a friend's wedding instead of a sibling's) while the core experience matches. |
| 1 | Marginal | The experience appears only in passing, or the story shares only a broad theme (the same setting or kind of event, but a different core experience). |
| 0 | Not relevant | None of the above. |

- **Binary relevance** is grade ≥ 2.
- **Same-event checkbox (Part A only):** annotators also tick whether the story appears to describe *the same specific event* as the summary. This measures link precision in the event sense.
- **Optional:** a free-text comment.

### 2.4 Annotators, independence and adjudication

- **Annotators:**
  - two of the authors (A1 and A2), both of whom label every pooled pair;
  - no crowdworkers, and no AI model.
- **Blinding:**
  - The labelling tool shows only the query text and the story text.
  - It never shows system names, ranks, scores or link status.
  - Annotators do not consult runs or relevance files while labelling.
- **Independence:**
  - Annotators do not discuss specific items until both have finished.
  - Each annotator's CSV is then frozen and its SHA-256 logged.
- **Adjudication:**
  - **Discussed jointly:** pairs on opposite sides of the binary threshold, and pairs whose grades differ by 2 or more. The agreed grade becomes the final label.
  - **Other pairs:** the final label is the lower of the two grades.
  - **Same-event disagreements:** settled by discussion.
  - **Released:** both raw label sets and the adjudicated set.
- **AI judges:**
  - No AI model produces, suggests or edits any human label.
  - An LLM judge is not part of this addendum.
  - If one is added later, it is logged as a change and kept in separate files. It is never merged with or substituted for human labels, and it is reported only as a comparison with them.

### 2.5 Agreement and its use

- **Agreement statistics:**
  - Cohen's κ on binary relevance;
  - linear-weighted κ on the four grades;
  - raw agreement.
  - Each has a 95% interval from a cluster bootstrap over queries (2,000 resamples, seed 20261029), reported for Part A, Part B and both together.
- **Quality gate (fixed now), on binary κ for the main labels:**
  - **≥ 0.60:** the human labels are used as planned.
  - **0.40–0.60:** they are used, with the low agreement stated wherever they are.
  - **< 0.40:** they are reported as unreliable and not used to compare systems.

### 2.6 Metrics on human labels

- **Primary:** nDCG@10 with graded gains (gain = grade), unjudged stories counted as non-relevant.
- **Also reported:**
  - nDCG′@10 on condensed lists, with unjudged stories removed (Sakai 2007);
  - P@10 at grade ≥ 2;
  - each system's judged share of its top 10.
- **Intervals:** paired bootstrap over queries (2,000 resamples, seed 20261029).

## 3. New systems

All are used off the shelf, with the settings below, and are not tuned. Revisions are recorded in `results/model_revisions_addendum.json`.

| ID | System | Settings |
|---|---|---|
| S7 | Lucene-variant BM25 (`bm25s` 0.3.17, `method="lucene"`) | k1 = 0.9, b = 0.4 (the Anserini defaults); lowercase; bm25s English stop words; Porter stemmer (PyStemmer); whole stories |
| S8 | SPLADE++ (`naver/splade-cocondenser-ensembledistil`, CC BY-NC-SA 4.0) | sentence-transformers `SparseEncoder`; stories truncated at 512 tokens; exact dot product over all stories |
| S9 | Qwen3-Embedding-0.6B (`Qwen/Qwen3-Embedding-0.6B`, Apache-2.0) | Whole stories, max 1,024 tokens (no story is longer); float32 on CPU; cosine. Queries get one instruction for all tasks: `Instruct: Given a description of a personal experience, retrieve first-person stories about the same experience\nQuery: `. Stories get no prompt. |
| S10 | S9's top 20 reranked by `Alibaba-NLP/gte-reranker-modernbert-base` (Apache-2.0) | max length 2,048 tokens; ranks 21–100 keep S9's order, so Recall@100 equals S9's |
| S11 | Reciprocal-rank fusion of S7 and S9 | k = 60 |

**Tasks run:**
- All new systems run on the T1 and T2 test queries and, once they are frozen, on the T3 topical queries.
- The development split is used only for pipeline and timing checks, as before.

**S10 contingency (fixed now):** if a timing check on development queries projects more than 12 hours for S10 on the T1 and T2 test queries together, S10 is run on T1 only, as S5 was, and this is logged.

**Run records:** every run writes a TREC run file (top 100 per query) and per-query metrics. Its wall-clock time is logged in `results/addendum_run_log.txt`.

## 4. Other-author view of T1 (T1-OA)

- **Purpose:** to separate finding *other people's* stories from finding the query author's own.
- **Excluded stories:** for each T1 test query, every story by the query author's WorkerId is removed from the ranking. That includes the recalled story, its retelling and any other story the same worker wrote.
- **Relevant stories:** the linked stories by a different WorkerId.
- **Queries:** those with no such story are dropped.
- **Release:** `qrels_T1OA.trec` and a per-query exclusion list of story IDs. No WorkerIds are released.
- **Scoring:** every system, old and new, is scored on T1-OA with the T1 metrics.

## 5. Predictions (fixed before any result in this addendum)

**Conventions:**
- T1 and T2 mean the link-labelled test queries; T1-OA is defined in §4.
- "Beats" means a positive paired difference whose 95% bootstrap interval excludes zero (2,000 resamples, seed 20261029).

| ID | Prediction | Supported if |
|---|---|---|
| R7 | A standard Lucene-style BM25 is equivalent to the v1.0 BM25 | The 95% interval of S7 − S1 (T1 nDCG@10) lies inside [−0.02, +0.02] |
| R8 | Learned sparse retrieval beats BM25 | S8 beats S1 on T1 nDCG@10 |
| R9 | A recent embedder beats the v1.0 dense model | S9 beats S4 on T1 nDCG@10 |
| R10 | R1 retested with a recent embedder | S9 beats S1 on T1 nDCG@10 |
| R11 | R6 retested with a recent embedder | S9 beats S1 on T2 MRR@10 |
| R12 | A modern reranker adds at least 0.02 | S10 − S9 ≥ 0.02 on T1 nDCG@10, with the interval's lower bound > 0 |
| R13 | Fusion is at least as good as its better input | S11 ≥ max(S7, S9) − 0.01 on T1 nDCG@10 |
| R14 | Dense retrieval beats BM25 at finding other authors' stories | S9 beats S1 on T1-OA nDCG@10 |
| H1 | Links are precise | Of the linked stories in Part A, adjudicated grade ≥ 2 holds for ≥ 95% of recalled and retold stories and for ≥ 85% of imagined stories |
| H2 | Links are incomplete | For ≥ 30% of the Part A queries, at least one *unlinked* pooled story has adjudicated grade ≥ 2 |
| H3 | System order is stable | Kendall's τ between the orderings of the pooled systems by mean nDCG@10 on the 50 Part A queries, under link labels and under human labels, is ≥ 0.70 |
| H4 | Complete labels favour dense retrieval | On the 50 Part A queries, (S9 − S1) nDCG@10 is larger under human labels than under link labels (paired bootstrap estimate > 0; interval reported) |
| H5 | Dense retrieval beats BM25 on topical queries | S9 beats S1 on T3 nDCG@10 (graded human labels) |
| H6 | Topical queries are not known-item queries | The mean number of pooled stories with adjudicated grade ≥ 2 per T3 query is ≥ 5 |

**If the quality gate in §2.5 fails (κ < 0.40):** H1–H6 are reported as untestable rather than scored.

## 6. Ethics and data

- **Human-subjects status:** relevance judgments made by the authors on a public, licensed corpus are not human-subjects research. No data are collected from anyone else.
- **Labelling materials:**
  - The pools and the offline labelling tool contain Hippocorpus text, so they stay in a git-ignored folder and are shared only between the two annotators.
  - Releases contain identifiers and labels only.
- **Not released:** WorkerIds and demographic fields.

## 7. Timeline

| When | Step |
|---|---|
| December 2026 | Run the new systems and freeze the topical queries; build the pools and the labelling kit; run the pilot |
| Early January 2027 | Independent labelling, then adjudication |
| Mid-January 2027 | Analysis and paper update |

## Changes

Each change is added here with a date and a reason.

1. **Model cache and dtype** (2026-12-16, before any run).
   - **Cache lost.** Between 12 and 16 December the local Hugging Face cache was deleted.
   - **Re-download.** The models were downloaded again into the project's git-ignored `.hf_cache/`:
     - S8–S10 at the same revisions as on 12 December;
     - bge-base-en-v1.5 and ms-marco-MiniLM-L-6-v2 at their v1.0 revisions.
   - **dtype.** In the installed sentence-transformers, Qwen3-Embedding loads in bfloat16 on CPU by default. Float32 is forced, as §3 requires, and the same is done for S8 and S10.
   - **Smoke test.** S7–S10 were run on 60 stories to test the code. The cache for that test was outside the project, its numbers are not results, and the two log lines it wrote are marked as such.
2. **Implementation details §3 left open** (2026-12-16, before any run).
   - **S8 encoding:** sentence-transformers `SparseEncoder` (`encode_document`, `encode_query`), batch 16.
   - **Run depth:** run files keep the top 200 per query, so that T1-OA can be scored from them. One worker wrote 94 stories.
   - **Re-runs of v1.0 systems:**
     - re-run for T1-OA scoring and pooling: S1, S2, S4, S5 and S6 on T1; S1, S4 and S6 on T2;
     - their per-query files are written as `*_rerun.csv` and compared with v1.0, never replacing the v1.0 files.
   - **S3** is not re-run for now, because its model is not downloaded. Until it is, S3 has no T1-OA or human-label score, which departs from §4.
   - **T1-OA size:** 1,798 test queries and 772 development queries.
3. **Pilot depth** (2026-12-16). The pilot pools use depth 5 for both parts, because the main depths depend on the test runs. The pilot is never evaluated.

4. **S3 model available again** (2026-12-16, before any S3 re-run).
   - all-MiniLM-L6-v2 was downloaded into `.hf_cache/` at its v1.0 revision (`1110a24`).
   - S3 is re-run on the T1 test queries after the main pipeline, so that it gets a T1-OA score and a human-label score. Once the topical queries are frozen, it is also run on T3. Its per-query file is written as `*_rerun.csv`, as for the other v1.0 systems.
   - This removes the departure from §4 noted in change 2.
5. **LLM judge added as Addendum B** (2026-12-16, before any LLM or human label exists).
   - `PROTOCOL_ADDENDUM_B.md` was committed publicly (commit `73c6c1b`).
   - As §2.4 requires, its labels are kept in separate files. They are never merged with or substituted for the human labels, and they are reported only as a comparison with them.
6. **First pipeline run stopped; resumed at the test stage** (2026-12-16, before any test result was written).
   - **What happened.** The development stage finished, including the S10 timing check: 9.3 h projected for T1 and T2 test, so S10 runs on both. At the first v1.0 model on the test queries (S4) the run stopped. No test run file or per-query file had been written; S1 and S2 had been scored but not saved.
   - **Cause.** The v1.0 code loads models by name, which goes through the cache's `main` reference. The three v1.0 models (S3, S4/S6, S5) were downloaded pinned to their v1.0 commits, and a pinned download does not write that reference. Offline, the name therefore did not resolve.
   - **Fix.** `prefetch_models_addendum.py` now sets the cache's `main` reference of each pinned model to its v1.0 commit (`a5beb1e`, `233902d`, `1110a24`). The v1.0 code is unchanged and loads exactly the v1.0 revisions.
   - **Resume.** `run_addendum_pipeline.py --from-test` starts again at the test stage and reads the S10 decision from the run log. The development results and the cached SPLADE and Qwen3 story encodings are kept.
   - **S3.** S3 is added to the T1 test stage of the pipeline instead of a separate run afterwards (change 4). Its outputs are the same.
7. **T3 topics frozen** (2026-12-16 08:39 IST, before any system was run on them).
   - Mohnish Murugan reviewed the 20 draft topics in `labelling/topics_T3_draft.tsv` and approved them without changes.
   - They were copied unchanged to `benchmark/topics_T3.tsv` (SHA-256 `4a3a06c6be738749dc2c5678e3f5f74be3c5957caf6741ee494d8b74a438fda2`). No run file for T3 existed at that time.
   - The main pools (`build_pools.py --stage main`) are built after the pipeline has written the T1 test runs of all pooled systems.
   - **Main pools built** (2026-12-16 17:36–17:47 IST). The SHA-256 of `topics_T3.tsv` was checked first and matched. Part A uses the T1 test run files; Part B scored the 20 topics with all 11 systems and saved their T3 runs. The §2.2 rule chose depth 4 for both parts: Part A has 673 pairs (budget 750) and Part B 379 (budget 450), so each annotator's file holds 1,052 items. `labelling/pools_main.json` holds story identifiers only. The two annotators' files (git-ignored) contain the same items, each in its own random order.
8. **Pause and resume** (2026-12-16 08:50 IST, during the T1 test stage; no score changes).
   - **Why.** The pipeline kept each task's scores in memory until every system had finished, so stopping it lost the whole task in progress (up to about nine hours). The user asked to be able to pause and continue at any time.
   - **Change.** On the test queries, each system's score matrix is now saved under `runs/cache/ckpt/` as soon as it is computed. The rerankers S5 and S10 save every 25 queries. A restart loads what is saved, and a task whose outputs are complete is skipped. A `PAUSE` file stops the run at its next save point. `pipeline.ps1` checks, pauses, stops and resumes the run.
   - **Why the scores cannot change.** Saved matrices are reloaded exactly (`.npy`, same dtype). S5 and S10 score each query separately: the candidates, batches and model inputs of a query do not depend on any other query, so running them 25 queries at a time gives the same scores. A test with stand-in models (a pause after the first chunk, then a resume) gave matrices identical to an uninterrupted run. No model, setting or system changed.
   - **Switch-over.** The run started at 04:28 still uses the old code. When it has written all T1 test outputs, it is stopped before any T2 output exists and restarted with `--resume`. The new code skips the completed T1 stage and runs T2 with save points.
   - **Switch-over done** (2026-12-16 12:29–12:42 IST). The old run wrote all T1 and T1-OA test outputs at 12:29:38 (11 systems; S1–S6 reproduce v1.0 with a maximum difference of 0) and was stopped at 12:31, before any T2 output existed. The real S10 model was then checked on 7 T2 development queries in a scratch folder, 3 queries per chunk with a pause after the first chunk: the resumed matrix was identical to one uninterrupted call (maximum difference 0.0, float32). A restart at 12:36 was frozen by the automated tool environment that launched it (all threads suspended) before it computed or saved anything, so it was stopped and relaunched at 12:41; the log line "pipeline resumed" at 12:36:21 has no work after it. The 12:41 run skipped the complete T1 stage and started T2.
   - **Test stage done** (2026-12-16 17:30 IST). The resumed run wrote the T2 test outputs of S1, S4 and S6–S11 without a pause. S10 took 14,568 s on T2 (16.0 s per query). All re-runs of v1.0 systems on T1 and T2 reproduce v1.0 with a maximum difference of 0. The run then computed R7–R14 and logged each outcome.
9. **T1-OA scored from the run files** (2026-12-16 17:34 IST, after the test results; no prediction outcome changed).
   - **Found.** The evaluator check (`src/check_evaluator.py`), run after the pipeline finished, matched the pipeline exactly on T1 and T2. On T1-OA, 14 of 19,778 query–system pairs differed: S2 2, S6 7, S10 1 and S11 4. The differences, up to 0.5 per query, were in nDCG@10 and MRR@10 only.
   - **Cause.** The pipeline ranked T1-OA by sorting each score column again with the larger exclusion set. `np.argsort` is not stable, so tied scores could come out in a different order from the T1 run file. In each of the 14 cases a relevant story had the same score, to six decimals, as a story next to it: RRF scores (S6, S11), word2vec (S2) and S10's float32 reranker scores. Recall was not affected.
   - **Change.** §4 defines T1-OA as T1 with the author's stories removed, and the run files keep 200 stories per query so that T1-OA can be scored from them (change 2). The pipeline now scores T1-OA with the released evaluator from the T1 run file (`t1oa_from_run` in `run_addendum.py`). The 11 test files were re-scored this way (`run_addendum.py --rescore-t1oa`), and the files they replace are kept in `results/t1oa_argsort/`. The largest change in a mean is 0.00046 (S6).
   - **Predictions.** R14 compares S9 with S1, whose T1-OA files did not change. R7–R14 were computed again and are identical.
   - **Evaluator check.** The T1-OA files are now made by the evaluator itself, so the paper counts only the T1 and T2 comparisons as the independent check.
10. **Exploratory comparisons** (2026-12-16 17:50 IST, after the test results; not predictions).
   - Three paired bootstrap comparisons (same method and seed as §2.6) were chosen after seeing the test means, to describe where S7 stands: S7 − S4 and S7 − S9 on T1, and S9 − S7 on T1-OA, all nDCG@10.
   - They are generated by `make_paper_assets.py` and are labelled as exploratory in the paper. They do not change any prediction or its outcome.
