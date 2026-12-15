# HippoIR protocol, Addendum B: an LLM relevance judge compared with the human labels

**Status:** written 2026-12-16, **before any LLM label exists** and before any human label exists. It extends `PROTOCOL_ADDENDUM_A.md` and changes nothing in it.

## 1. Purpose and the rule that keeps the labels apart

**Question:** on personal narratives, does an LLM judge, given the same guideline as the human annotators, agree with them about as well as they agree with each other? And would its labels rank systems the same way?

**Rules:**
- The LLM labels are a **separate, clearly marked file** (`benchmark/labels_llm_claude-opus-5-5.tsv`).
- They are **never merged with, substituted for, or used to adjudicate** the human labels.
- They enter no human-label result (Addendum A, H1–H6). They are reported only in a separate comparison section.
- **Timing:** the LLM judge runs only **after the adjudicated human labels are final** and their files are hashed. The LLM's output therefore cannot influence any human label or adjudication.

## 2. Pairs judged

- **Main run:** every (query, story) pair in the main pools of Addendum A (Parts A and B, about 1,200 pairs). Each pair is judged in its own request, so no context is shared between pairs.
- **Plumbing check:** the pilot pools (about 60 pairs) are run first, only to check requests and parsing.
  - The judge prompt (§3) is **not** changed because of the pilot's agreement.
  - Any change to request formatting is logged under Changes.
- **Repeat run:** a random 20% of the main pairs (`numpy.random.default_rng(20261214)`) are judged a second time in a separate batch, to measure the judge's self-consistency.

## 3. Judge

| Item | Setting |
|---|---|
| Model | `claude-opus-5-5` (Anthropic API). The `model` field of every response and the batch ids are recorded. |
| Interface | Message Batches API |
| Reasoning | Adaptive thinking, which is always on for this model; `output_config.effort = "medium"`, set explicitly |
| Sampling | No temperature or other sampling setting, since this model does not accept them; hence the repeat run in §2 |
| Output | Structured JSON. Part A: `{"grade": 0–3, "same_event": true/false}`; Part B: `{"grade": 0–3}` |
| Max output | 16,000 tokens (thinking counts towards this limit) |
| Fallback | None. No other model is ever substituted, so every LLM label comes from one model |
| Failures | A refusal, error, truncated or unparsable reply is retried once in a new batch. If it fails again, the pair is recorded as missing and counted in the report. |

**Prompt (fixed now).**
- **Guideline text:** the guideline in force when human main labelling starts: `labelling/GUIDELINES.md`, with its SHA-256 logged under Changes.
- **What is removed:** its final section, "Using the tool", which describes keyboard keys. Nothing else is removed.
- **System prompt:**

> You are one of the relevance annotators for a research test collection. Follow the annotator guidelines below exactly, as a careful human annotator would. You will see one query and one story; judge only that story. Answer only with the JSON object requested.
>
> \<guidelines\>
> {GUIDELINES}
> \</guidelines\>

- **User message, Part A:**

> Part A. Query (a summary of one person's experience): {QUERY}
>
> Story:
> {STORY}
>
> Give the grade (0, 1, 2 or 3) following the guidelines, and say whether the story describes the same specific event as the summary.

- **User message, Part B:** the same, with "Part B. Query (a kind of experience): {QUERY}" and without the same-event clause.

**Blinding:** the judge sees only the query and the story, as the annotators did: no system names, ranks, scores, link status or human labels.

## 4. Analysis

| Quantity | Definition |
|---|---|
| Human–human agreement | Cohen's κ, binary (grade ≥ 2), and linear-weighted κ, between A1 and A2 (as in Addendum A §2.5) |
| LLM–human agreement | The same statistics between the LLM and A1, the LLM and A2 (and their mean), and the LLM and the adjudicated labels |
| Self-consistency | κ between the LLM's first and second judgments on the repeated pairs |
| Leniency | Share of pairs at grade ≥ 2: LLM minus adjudicated human |
| System ordering | Kendall's τ between the orderings of the systems that Addendum A scores on T1H and T3, by mean nDCG@10 under LLM labels and under adjudicated human labels, for each query set |
| Same event (Part A) | Cohen's κ between the LLM's and the adjudicated same-event flags; descriptive only, no prediction |

**Intervals:** cluster bootstrap over queries (2,000 resamples, seed 20261029).

## 5. Predictions (fixed before any LLM or human label exists)

| ID | Prediction | Supported if |
|---|---|---|
| L1 | The LLM agrees with each annotator nearly as well as they agree with each other | Mean of κ(LLM, A1) and κ(LLM, A2), binary, ≥ κ(A1, A2) − 0.10 |
| L2 | LLM labels rank systems like human labels | Kendall's τ ≥ 0.80 on T1H **and** on T3 |
| L3 | The LLM is more lenient than the humans | The share of pairs at grade ≥ 2 is higher under the LLM than under the adjudicated labels (bootstrap interval excludes 0) |
| L4 | The judge is self-consistent | Binary κ between the two LLM runs ≥ 0.80 |

**If Addendum A's quality gate fails (human κ < 0.40):** L1 and L2 are reported as untestable.

## 6. Data, cost and disclosure

- **Data sent:** story texts and queries go to the Anthropic API under the authors' account.
  - Hippocorpus is distributed under O-UDA v1.0.
  - No demographic field and no WorkerId is sent.
- **Cost:** before the run, the input size is measured with the API's token counter on the real prompts. The run starts only after the authors approve the resulting written cost estimate.
- **If it cannot run:** if no API access or budget is available before the paper deadline, the study is not run, and the paper says that it was planned and not run.
- **Disclosure:** the paper describes how the LLM labels were produced and checked (§§2–4), and releases the exact prompts and model id, as the SIGIR 2027 resource call requires for model-generated labels.

## Changes

(None yet. Each change is added here with a date and a reason.)
