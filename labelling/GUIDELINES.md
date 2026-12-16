# HippoIR relevance labelling: annotator guidelines

Version 1 (2026-12-16). The scale and rules are fixed by `PROTOCOL_ADDENDUM_A.md` §2. Wording may be clarified after the pilot, with a dated note; the scale does not change.

## What you are doing

You see a **query** and then, one at a time, **stories** that search systems returned for it.
- Each story was written by a crowdworker about an event in their life, or imagined from a short description.
- For each story, decide how useful it would be to a researcher who wants **first-person accounts of the experience the query describes**.

There are two kinds of query:
- **Part A:** a one- to three-sentence summary of one person's experience (for example, "My sister got married last month and I gave a speech at the reception").
- **Part B:** a short description of a *kind* of experience (for example, "A time you felt betrayed by a friend").

## The question to ask

> Would a qualitative researcher collecting accounts of *the experience this query describes* keep this story as an example of it?

- **These may differ:** who, when and where.
- **These must match:** the **core experience**, meaning what happened, and the writer's relation to it.
- **For Part A**, judge against the *kind of experience* in the summary, not only the specific event. A story by someone else about the same kind of experience can be fully relevant.

## The scale

| Grade | Label | Use it when |
|---|---|---|
| **3** | Highly relevant | The story is **centrally about** the experience the query describes. You would quote it as a clear example. |
| **2** | Relevant | The story **clearly contains** the experience, but it is not the main focus; *or* an important detail differs (a friend's wedding instead of a sister's) while the core experience matches. |
| **1** | Marginal | The experience appears **only in passing**, or the story shares only a **broad theme**: the same setting or kind of event, but a different core experience. |
| **0** | Not relevant | None of the above. |

**Worked examples** (these examples are invented, not taken from the corpus):
- **Query:** "My sister got married last month and I gave a speech at the reception."
  - **3:** a story about giving a toast at a sibling's or close friend's wedding.
  - **2:** a story about attending a sibling's wedding, where the speech is not mentioned. Or: a story about a wedding in which the main thread is a family argument, but the writer's sibling's wedding is clearly described.
  - **1:** a story about planning one's *own* wedding, or a story that mentions a wedding in one sentence.
  - **0:** a story about a job interview.
- **Query:** "A time you felt betrayed by a friend."
  - **3:** a story whose main point is that a friend broke the writer's trust.
  - **2:** a story about a falling-out where betrayal is part of it but not the focus.
  - **1:** a story about an argument with a friend with no sense of betrayal.
  - **0:** a story about a holiday trip.

**Same-event checkbox (Part A only).** Tick it if the story appears to describe **the same specific event** as the summary: the same occasion, with matching details. Many relevant stories will *not* be the same event; that is expected.

## Rules

1. **Judge each story on its own.** Do not compare stories with each other, and do not try to guess how many are relevant.
2. **The order is random.** Stories are shuffled, and the order tells you nothing.
3. **Do not look anything up.** Do not consult the benchmark files, run files or code while labelling, and do not discuss specific items with the other annotator until both of you have finished and exported your files.
4. **Read the whole story.** Read enough to be sure; if the relevant part comes late, it still counts.
5. **When torn between two grades,** choose the lower one and, if you like, add a short comment.
6. **Ignore the writing itself.** Spelling, grammar and quality do not matter, and neither does whether the story seems real or imagined.
7. **Take breaks.** Labelling is tiring, and quality drops after about 45 minutes. The tool saves your progress automatically.

## Using the tool

1. Open your personal file (`HippoIR_labelling_<you>.html`) in Chrome, Edge or Firefox. It works offline.
2. **Keys:**
   - `0`–`3` set the grade.
   - `E` toggles same-event (Part A).
   - `Enter` or `→` goes to the next story; `←` goes back.
3. Progress is saved in the browser. To be safe, use **Export CSV** at the end of each session and keep the newest file.
4. When you have finished every item, export the final CSV and send it to the person running the analysis. Do not edit the CSV by hand.
