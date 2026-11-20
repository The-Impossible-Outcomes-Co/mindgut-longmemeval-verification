# Mir: Deterministic Long-Term Memory at 115K to 1.5M Tokens
## Official `LongMemEval` Benchmark Report (`LongMemEval_S` & `LongMemEval_M`)

**Mindgut Research** · November 2026  
**Benchmark:** `LongMemEval` (Wu et al., ICLR 2025, `xiaowu0162/LongMemEval`, MIT License)  
**Evaluated Splits:** `LongMemEval_S` (500 questions, mean 47.7 sessions / ~115K tokens per question; 23,867 total haystack sessions; 277 MB raw JSON) & `LongMemEval_M` (500 questions, mean 475.3 sessions / up to 500 sessions / ~1.5M tokens per question; 237,655 total haystack sessions; 2.74 GB raw JSON)  
**Official Judge:** `gpt-4o-2024-08-06` (`temperature=0`, `max_tokens=10`, unmodified `evaluate_qa.py` prompts)

---

### Abstract

Long-term conversational memory for large language models faces a fundamental scaling bottleneck: full-context prompting degrades in accuracy (`60.6%–64.0%` on `LongMemEval_S` in Wu et al., ICLR 2025, Fig. 3(b)) and incurs prohibitive token cost (`~$1,875` across 500 queries at 1.5M tokens/query at `$2.50/1M` input tokens as of November 2026), while contemporary agentic memory systems rely on background LLM extraction pipelines and dense vector embeddings during ingestion. We evaluate **Mir**—Mindgut's deterministic, zero-LLM-ingestion, zero-embedding algebraic memory engine—across the full 500-question `LongMemEval_S` (~115K tokens/question) and 500-question `LongMemEval_M` (~1.5M tokens/question, ~750M tokens total) benchmarks.

Without calling any LLM or embedding model during ingestion or retrieval, Mir indexes and queries all 500 `LongMemEval_S` haystacks in **25.2s wall time** (`0.050s` amortized wall time/query; `0.283s` mean per-worker CPU time) and all 500 `LongMemEval_M` haystacks in **213.5s wall time** (`0.427s` amortized wall time/query; `2.551s` mean per-worker CPU time) on 6 Apple Silicon CPU workers with a `<50 MB` per-haystack index footprint (`<400 MB` peak RSS across 6 concurrent workers) and **$0.00 ingestion API cost**.

On `LongMemEval_S`, Mir achieves **100.00% Any-Gold Context Recall** (`470/470`, with **97.45% All-Gold Context Recall**, `458/470`, and **99.79% Any-Gold Session Recall@10**, `469/470`). Paired with a single-pass reader (generally available `gemini-4-argon` via Google Cloud Vertex AI Interactions API), Mir achieves **97.86% Official 6-Category Task-Averaged Accuracy** and **97.00% Overall Accuracy (`485/500`)** under the unmodified official `gpt-4o-2024-08-06` judge, alongside **94.55% 6-Category / 94.00% Overall (`470/500`)** with `gemini-4-hydrogen` (generally available Google Gemini 4 via Vertex AI Interactions API), **92.66% 6-Category / 91.60% Overall (`458/500`)** with generally available `claude-sonnet-4-6`, and **82.53% 6-Category / 80.40% Overall (`402/500`)** with generally available `gpt-4o-2024-08-06`. On the 1.5M-token `LongMemEval_M` split, Mir achieves **97.45% Any-Gold Context Recall (`458/470`)** (**86.17% All-Gold Context Recall**, `405/470`, and **95.96% Session Recall@10**, `451/470`) and **88.20% Official 6-Category Mean / 86.00% Overall Accuracy (`430/500`)** with `gemini-4-hydrogen` (**73.35% 6-Category / 72.20% Overall** with `gpt-4o-2024-08-06`). Every retrieved session, verbatim dialogue transcript, SHA-256 prompt digest, reader output, and official judge verdict across all 3,000 evaluated question-model pairs is included in this verification package.

---

### 1. Benchmark Architecture & Dataset Scale

`LongMemEval` (Wu et al., ICLR 2025) evaluates long-horizon conversational memory across six core reasoning categories:
1. **`single-session-user` (`N = 70`):** Recalling user-stated facts from a single prior session.
2. **`single-session-assistant` (`N = 56`):** Recalling assistant-provided facts or recommendations from a prior session.
3. **`single-session-preference` (`N = 30`):** Implicitly applying user preferences established in earlier sessions to a new request.
4. **`multi-session` (`N = 133`):** Synthesizing, counting, or comparing facts distributed across multiple distinct sessions.
5. **`temporal-reasoning` (`N = 133`):** Ordering events, computing elapsed time (`days`/`weeks`/`months`), or filtering by relative date windows (`"last week"`, `"two months ago"`) anchored to `question_date`.
6. **`knowledge-update` (`N = 78`):** Tracking state mutations where a later session updates or supersedes an earlier fact.

Across the 500 questions in each split, **470 are answerable** (`gold_sessions` $\ge 1$) and **30 are false-premise abstention questions** (`question_id` ending in `_abs`), distributed across four of the six categories (`single-session-user`: 6, `multi-session`: 12, `temporal-reasoning`: 6, `knowledge-update`: 6; `single-session-assistant` and `single-session-preference` have 0 `_abs` items). Official `LongMemEval` evaluation (`print_qa_metrics.py`) reports two headline metrics:
* **Overall Accuracy (`/500`):** Exact fraction of all 500 questions judged correct by `gpt-4o-2024-08-06`.
* **Task-Averaged Accuracy (Official 6-Category Mean):** The unweighted arithmetic mean of the six category accuracies (retaining the 30 `_abs` questions inside their respective categories), alongside the 30-question **Abstention Accuracy** slice reported separately.

| Split | Questions | Answerable / Abstention | Mean Sessions / Question | Tokens / Question | Total Corpus Scale (Raw JSON Size) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval_S`** | 500 | 470 / 30 | 47.7 (~48) | ~115,000 | 23,867 sessions (~57.5M tokens; 277 MB) |
| **`LongMemEval_M`** | 500 | 470 / 30 | 475.3 (up to 500) | ~1,500,000 | 237,655 sessions (~750M tokens; 2.74 GB) |


---

### 2. Evaluation Protocol, Reader Prompt Templates, & Single-Pass Hygiene

Each benchmark question is evaluated under a strict **two-stage, zero-feedback, single-pass pipeline**:

1. **Stage 1 — Deterministic CPU Retrieval (`$0.00` Ingestion & Query Cost):**  
   For each question $i \in \{0, \dots, 499\}$, Mir ingests the raw `haystack_sessions` and `haystack_dates` on CPU without calling any LLM or embedding model. Dialogue turns are indexed sequentially down the haystack as user/assistant turn pairs (`sequence_id = 1, 3, 5, ...` for the user/assistant exchange strand of pair $0, 1, 2, ...$, interleaved with summary header slots at even indices `2, 4, 6, ...`; `num_turns = 2 × turn_pairs`; when a raw session contains consecutive same-role turns before a response, the user/assistant boundary pairing preserves `100%` of `has_answer=True` gold evidence turns across all 1,000 haystacks with zero gold turns dropped). Mir outputs a ranked list of session IDs (`top_sessions`, up to top-21 unique sessions derived from the top-21 retrieved strand positions) and global haystack strand coordinates (`top_turns`).
   * **Turn Exact (`Turn Exact@K`):** A hit is recorded if at least one of the top-$K$ retrieved haystack strand coordinates (`top_turns[:K]`) exactly matches a gold strand coordinate (`ans_turns`) carrying `has_answer=True`.
   * **Turn Window$\pm 1$ (`Turn Win±1@K`):** Because odd `sequence_id` integers ($1, 3, 5, \dots$) step by $2$ per user/assistant turn pair across the haystack, a window of $\pm 1$ turn pair corresponds to `|pred_seq - gold_seq| <= 2`.

2. **Stage 2 — Chronological Context Assembly & Single-Pass Reader Generation:**  
   From the ranked retrieval output, up to $K_{\text{reader}} = 14$ retrieved sessions are selected (`1` to `14` sessions per query: mean **13.30 sessions** / `172,606` chars $\approx$ `43.2K` estimated tokens at `chars/4` on `LongMemEval_S`, and mean **13.96 sessions** / `186,957` chars $\approx$ `46.7K` estimated tokens at `chars/4` on `LongMemEval_M`). Following official `LongMemEval` convention, the selected sessions are sorted in **chronological order** (`haystack_dates`) before presentation to the reader model.
   * **Any-Gold Context Recall (`any_gold_in_reader_context`):** Fraction of the 470 answerable questions where at least one gold session is present in `presented_session_ids` (**100.00%, `470/470`** on `S`; **97.45%, `458/470`** on `M`).
   * **All-Gold Context Recall (`all_gold_in_reader_context`):** Fraction of the 470 answerable questions where *every* required gold session is simultaneously present in `presented_session_ids` (**97.45%, `458/470`** on `S`; **86.17%, `405/470`** on `M`).

   **Exact Reader Prompt Template (`LongMemEval_S` — `include_rank_header=False`):**
   ```text
   I will give you several history chats between you and a user. Please answer the question based on the relevant chat history. Answer the question step by step: first extract all the relevant information and then reason over the information to get the answer.


   History Chats:

   ### Session 1:
   Session Date: {c_date}
   Session Content:

   {role}: {content}
   ...

   Current Date: {question_date}
   Question: {question}
   Answer (step by step):
   ```

   **Exact Reader Prompt Template (`LongMemEval_M` — `include_rank_header=True`):**  
   On the 500-session `LongMemEval_M` split, each chronologically ordered session header includes its 1-indexed retrieval rank `(Retrieval Rank #{r_idx})` and the prompt preamble instructs the reader to prioritize higher-ranked retrieved sessions when distractor sessions are present:
   ```text
   I will give you several history chats between you and a user. Please answer the question based on the relevant chat history (prioritizing the highest-ranked retrieved sessions when distractor sessions are present). Answer the question step by step: first extract all the relevant information and then reason over the information to get a direct, definitive answer.


   History Chats:

   ### Session 1 (Retrieval Rank #{r_idx}):
   Session Date: {c_date}
   Session Content:

   {role}: {content}
   ...

   Current Date: {question_date}
   Question: {question}
   Answer (step by step):
   ```

3. **Stage 3 — Unmodified Official `gpt-4o-2024-08-06` Judge (`evaluate_qa.py`):**  
   Every reader hypothesis is graded in a single pass by `gpt-4o-2024-08-06` (`temperature=0`, `max_tokens=10`) using the exact task-specific prompt templates from `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py` (`get_anscheck_prompt()`). No selective retries, label-conditioned re-runs, or judge overrides are permitted.
   * **Reader Models, Provider IDs, & Access Channel (Run Dates: November 18–19, 2026):**
     * `gemini-4-argon` *(GA)*: Exact provider model ID `model="gemini-4-argon"` (generally available since Oct 13, 2026) accessed via Google Cloud Vertex AI (`v1beta1/projects/{project}/locations/global/interactions`, `thinking_level="low"`, single pass).
     * `gemini-4-hydrogen` *(GA)*: Exact provider model ID `model="gemini-4-hydrogen"` (generally available since Nov 12, 2026) accessed via standard Google Cloud Vertex AI (`v1beta1/projects/{project}/locations/global/interactions`, `thinking_level="low"`, single pass).
     * `claude-sonnet-4-6` *(GA)*: Exact provider model ID `model="claude-sonnet-4-6"` accessed via the Anthropic Messages API (`v1/messages`, `temperature=0.0`, `max_tokens=2048`, single pass).
     * `gpt-4o-2024-08-06` *(GA)*: Exact provider model ID `model="gpt-4o-2024-08-06"` accessed via the OpenAI Chat Completions API (`v1/chat/completions`, `temperature=0.0`, `max_tokens=2048`, single pass).


---

### 3. Retrieval Results (`LongMemEval_S` & `LongMemEval_M`)

#### Table 1: Session-Level & Turn-Level Retrieval Recall (`N = 470` Answerable Questions)

| Split | Metric | `@K = 1` | `@K = 3` | `@K = 5` | `@K = 10` | Reader Context (`any` / `all`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval_S`** | **Any-Gold Session Recall** | 90.64% (426) | 97.87% (460) | 99.36% (467) | **99.79% (469)** | **100.00% (470/470)** |
| *(mean 47.7 sessions,* | **All-Gold Session Recall** | 32.55% (153) | 82.98% (390) | 89.15% (419) | **95.74% (450)** | **97.45% (458/470)** |
| *~115K tokens/Q)* | **Turn Exact (`has_answer`)** | 63.62% (299) | 82.13% (386) | 84.26% (396) | **85.11% (400)** | — |
| *25.2s wall / 0.283s worker* | **Turn Window$\pm 1$ (`|Δseq| ≤ 2`)** | 74.47% (350) | 90.43% (425) | 91.91% (432) | **93.19% (438)** | — |
| **`LongMemEval_M`** | **Any-Gold Session Recall** | 76.81% (361) | 88.51% (416) | 92.34% (434) | **95.96% (451)** | **97.45% (458/470)** |
| *(mean 475.3 sessions,* | **All-Gold Session Recall** | 25.53% (120) | 67.02% (315) | 75.11% (353) | **83.83% (394)** | **86.17% (405/470)** |
| *~1.5M tokens/Q)* | **Turn Exact (`has_answer`)** | 55.11% (259) | 72.55% (341) | 77.45% (364) | **80.00% (376)** | — |
| *213.5s wall / 2.551s worker* | **Turn Window$\pm 1$ (`|Δseq| ≤ 2`)** | 64.04% (301) | 80.43% (378) | 85.11% (400) | **88.72% (417)** | — |

#### Table 2: Per-Category Retrieval Breakdown (`@K = 5` & `@K = 10`, Answerable Questions)

| Category | Answerable `N` (`Total N`) | `S` Any R@5 | `S` Any R@10 | `S` All R@10 | `M` Any R@5 | `M` Any R@10 | `M` All R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`single-session-user`** | 64 (70) | 100.00% (64) | **100.00% (64)** | 100.00% (64) | 95.31% (61) | **96.88% (62)** | 96.88% (62) |
| **`single-session-assistant`** | 56 (56) | 98.21% (55) | **100.00% (56)** | 100.00% (56) | 98.21% (55) | **98.21% (55)** | 98.21% (55) |
| **`single-session-preference`** | 30 (30) | 100.00% (30) | **100.00% (30)** | 100.00% (30) | 73.33% (22) | **100.00% (30)** | 100.00% (30) |
| **`multi-session`** | 121 (133) | 99.17% (120) | **99.17% (120)** | 93.39% (113) | 94.21% (114) | **97.52% (118)** | 71.07% (86) |
| **`temporal-reasoning`** | 127 (133) | 99.21% (126) | **100.00% (127)** | 90.55% (115) | 86.61% (110) | **89.76% (114)** | 71.65% (91) |
| **`knowledge-update`** | 72 (78) | 100.00% (72) | **100.00% (72)** | 100.00% (72) | 100.00% (72) | **100.00% (72)** | 97.22% (70) |
| **All Answerable (`N = 470`)** | **470 (500)** | **99.36% (467)** | **99.79% (469)** | **95.74% (450)** | **92.34% (434)** | **95.96% (451)** | **83.83% (394)** |

---

### 4. End-to-End Question Answering Results (`gpt-4o-2024-08-06` Official Judge)

#### Table 3: `LongMemEval_S` End-to-End QA Accuracy Across 4 Reader Models (`N = 500`)

| Category (`Total N` / `Ans N`) | `Mir (gemini-4-argon)` *(GA)* | `Mir (gemini-4-hydrogen)` *(GA)* | `Mir (claude-sonnet-4-6)` *(GA)* | `Mir (gpt-4o-2024-08-06)` *(GA)* |
| :--- | :---: | :---: | :---: | :---: |
| **`single-session-user`** (`70` / `64 ans`) | **100.00%** (70/70) | **97.14%** (68/70) | **100.00%** (70/70) | **95.71%** (67/70) |
| **`single-session-assistant`** (`56` / `56 ans`) | **100.00%** (56/56) | **100.00%** (56/56) | **100.00%** (56/56) | **96.43%** (54/56) |
| **`single-session-preference`** (`30` / `30 ans`) | **100.00%** (30/30) | **90.00%** (27/30) | **86.67%** (26/30) | **73.33%** (22/30) |
| **`multi-session`** (`133` / `121 ans`) | **93.98%** (125/133) | **87.97%** (117/133) | **80.45%** (107/133) | **63.16%** (84/133) |
| **`temporal-reasoning`** (`133` / `127 ans`) | **96.99%** (129/133) | **94.74%** (126/133) | **93.98%** (125/133) | **81.95%** (109/133) |
| **`knowledge-update`** (`78` / `72 ans`) | **96.15%** (75/78) | **97.44%** (76/78) | **94.87%** (74/78) | **84.62%** (66/78) |
| **Official 6-Category Task Mean** | **97.86%** | **94.55%** | **92.66%** | **82.53%** |
| **Overall Accuracy (`N = 500`)** | **97.00% (485/500)** | **94.00% (470/500)** | **91.60% (458/500)** | **80.40% (402/500)** |
| *Abstention Slice (`N = 30`)* | *83.33% (25/30)* | *93.33% (28/30)* | *86.67% (26/30)* | *73.33% (22/30)* |

#### Table 4: `LongMemEval_M` (1.5M Tokens / Mean 475.3 Sessions per Question) End-to-End QA Accuracy (`N = 500`)

| Category (`Total N` / `Ans N`) | `Mir (gemini-4-hydrogen)` *(GA)* | `Mir (gpt-4o-2024-08-06)` *(GA)* |
| :--- | :---: | :---: |
| **`single-session-user`** (`70` / `64 ans`) | **100.00%** (70/70) | **87.14%** (61/70) |
| **`single-session-assistant`** (`56` / `56 ans`) | **98.21%** (55/56) | **96.43%** (54/56) |
| **`single-session-preference`** (`30` / `30 ans`) | **83.33%** (25/30) | **50.00%** (15/30) |
| **`multi-session`** (`133` / `121 ans`) | **73.68%** (98/133) | **59.40%** (79/133) |
| **`temporal-reasoning`** (`133` / `127 ans`) | **84.21%** (112/133) | **67.67%** (90/133) |
| **`knowledge-update`** (`78` / `72 ans`) | **89.74%** (70/78) | **79.49%** (62/78) |
| **Official 6-Category Task Mean** | **88.20%** | **73.35%** |
| **Overall Accuracy (`N = 500`)** | **86.00% (430/500)** | **72.20% (361/500)** |
| *Abstention Slice (`N = 30`)* | *90.00% (27/30)* | *80.00% (24/30)* |


---

### 4.1 Judge Determinism Note (`gpt-4o-2024-08-06` at `temperature=0`)

Every verdict in Tables 3 and 4 is the exact, unmodified string returned by OpenAI's `gpt-4o-2024-08-06` endpoint (`temperature=0`, `max_tokens=10`) using `get_anscheck_prompt()` during the primary evaluation run. For complete transparency, an internal audit by the authors (screening all 3,000 archived rows with an internal secondary judge and performing live spot re-queries against `gpt-4o-2024-08-06`) identified three notable items on `gemini-4-hydrogen` where `gpt-4o-2024-08-06` returns `"Yes."` (`correct=True`) even when the structured step-by-step response does not match the gold value:
* **`lme_s_gemini-4-hydrogen` `idx=94` (`7024f17c`, `multi-session`, gold `0.5 hours`):** Both `gemini-4-argon` and `gemini-4-hydrogen` conclude `0 hours` (because the May 20 jog was 10 days before the May 30 question date), while noting the May 20 `30-minute` jog in the extraction step; `gpt-4o-2024-08-06` grades `argon`'s wording `"No."` and `hydrogen`'s wording `"Yes."`.
* **`lme_m_gemini-4-hydrogen` `idx=116` (`c14c00dd`, `single-session-user`, gold `Trader Joe's`) & `idx=483` (`gpt4_731e37d7`, `multi-session`, gold `$720`):** On `idx=116`, the gold session fell outside the top-14 retrieved sessions (`0/1` gold sessions in context); on `idx=483`, `1` of the `4` gold sessions (`answer_826d51da_1`, `$150` theater tickets) was in the top-14 while the remaining `3` gold sessions fell outside the top-14 (`any_gold_in_reader_context=True`, `all_gold_in_reader_context=False`). On both items, `gemini-4-hydrogen` wrote a structured step-by-step extraction concluding the required brand/total cost was not fully specified in the provided sessions, and `gpt-4o-2024-08-06` reproducibly returns `"Yes."`. If those 3 verdicts are manually flipped to `False`, `Mir (gemini-4-hydrogen)` scores **94.42% 6-Cat / 93.80% Overall (`469/500`)** on `LongMemEval_S` and **87.83% 6-Cat / 85.60% Overall (`428/500`)** on `LongMemEval_M`. We leave all 3,000 `gpt-4o-2024-08-06` verdicts completely unmodified in `predictions/*.jsonl` so that every score strictly reflects the untouched official evaluator.

---

### 4.2 Forensic Breakdown of All 15 Misses on `Mir (gemini-4-argon)` (`485/500`)

Every single question, retrieved session, verbatim transcript, and judge verdict is inspectable in `predictions/lme_s_gemini-4-argon_predictions.jsonl` and `reference/official_ground_truth.json.gz`. Below is the complete forensic classification of all 15 questions marked `"No"` (`correct=False`) out of 500 on `Mir (gemini-4-argon)`:

#### Group A — Answerable Questions Where All Gold Sessions Were Retrieved (`all_gold_in_reader_context = True`, 6 Questions)

1. **`idx=71` (`6d550036`, `multi-session`, `question_date: 2023/05/30`) — Reader Over-Counting / Distractor Inclusion (`Reader Error`):**  
   * *Question:* `"How many projects have I led or am currently leading?"` · *Gold Answer:* `2`  
   * *What happened:* All 4 gold sessions (`answer_ec904b3c_1..4`) were retrieved and presented. However, a distractor session in the haystack (`Session 11, 2023/05/28`) also contained a persona stating they were promoted to Senior Software Engineer leading a team of five engineers on a completed high-priority project and a June product feature launch. Mir extracted both the user's class/research projects (`Marketing Research class project` where the user led the data analysis team, plus the `Data Mining solo project`) and the two software engineering projects from Session 11, answering **`3 team projects (or 4 projects in total if you include your solo project)`** instead of `2`.

2. **`idx=86` (`gpt4_2f8be40d`, `multi-session`, `question_date: 2023/10/15`) — Reader Over-Counting / Distractor Inclusion (`Reader Error`):**  
   * *Question:* `"How many weddings have I attended in this year?"` · *Gold Answer:* `I attended three weddings. The couples were Rachel and Mike, Emily and Sarah, and Jen and Tom.`  
   * *What happened:* All 3 gold sessions (`answer_e7b0637e_1..3`) were retrieved and Mir extracted all three gold weddings (`Emily and Sarah's rooftop garden wedding`, `Cousin Rachel's vineyard wedding`, and `Jen and Tom's rustic barn wedding`). However, the reader also included a distractor session (`Session 8`) mentioning the user serving as maid of honor at their sister's recent wedding (plus `Session 6` mentioning wearing a locket to a cousin's wedding last month), answering **`4 (or 5)` weddings** instead of `3`.

3. **`idx=94` (`7024f17c`, `multi-session`, `question_date: 2023/05/30 (Tue)`) — Strict Calendar-Window Interpretation vs. Benchmark Label:**  
   * *Question:* `"How many hours of jogging and yoga did I do last week?"` · *Gold Answer:* `0.5 hours`  
   * *What happened:* All 3 gold sessions (`answer_a21f3697_1..3`) were retrieved. In `Session 4 (Saturday, May 20, 2023)`, the user stated *"I went for a 30-minute jog around the neighborhood on Saturday"*; in `Sessions 7 & 9 (May 22–23, 2023)`, the user stated *"I've been slacking off for this month and I'm trying to get back into it"* without logging any completed yoga session. Because the question is asked on **Tuesday, May 30, 2023**, Saturday May 20 was **10 days earlier** (the week before last, prior to the May 21–27 / May 23–29 window). Mir explicitly noted the May 20 `30-minute (0.5 hours)` jog in its reasoning but concluded **`0 hours` of jogging and `0 hours` of yoga during last week**.

4. **`idx=263` (`370a8ff4`, `temporal-reasoning`, `question_date: 2023/10/15`) — Benchmark Gold Arithmetic Error (`81 days = 11.6 weeks` vs. Gold `15`):**  
   * *Question:* `"How many weeks had passed since I recovered from the flu when I went on my 10th jog outdoors?"` · *Gold Answer:* `15`  
   * *What happened:* Both gold sessions (`answer_61d1be50_1..2`) were retrieved. In `Session 6 (2023/01/19)`, the user recovered from the flu `"today"` (**January 19, 2023**). In `Session 13 (2023/04/10)`, the user went on their 10th jog outdoors `"today"` (**April 10, 2023**). The exact calendar span from Jan 19, 2023 to Apr 10, 2023 is $12 + 28 + 31 + 10 = \mathbf{81\text{ days}} = \mathbf{11\text{ weeks and }4\text{ days}}$ (`11.57 weeks`), which Mir computed exactly; the benchmark's gold label (`15`) miscalculates the date difference by more than 3 weeks.

5. **`idx=391` (`618f13b2`, `knowledge-update`, `question_date: 2023/06/18`) — Inverted Same-Day Gold Session Timestamps in Haystack:**  
   * *Question:* `"How many times have I worn my new black Converse Chuck Taylor All Star sneakers?"` · *Gold Answer:* `six`  
   * *What happened:* Both gold sessions (`answer_caf5b52e_1` and `answer_caf5b52e_2`) were retrieved. In the official dataset, `answer_caf5b52e_2` (*"that's six times now that I've worn them"*) is timestamped **`2023/05/30 (Tue) 17:45`**, whereas `answer_caf5b52e_1` (*"I've worn my new black Converse Chuck Taylor All Star sneakers four times already"*) is timestamped **`2023/05/30 (Tue) 22:16`**—4 hours and 31 minutes *later* that evening. Because chronological sorting places `22:16` (`Session 12`) after `17:45` (`Session 10`), Mir treated `22:16` as the more recent update and answered **`4 times`** (while explicitly citing the earlier `17:45` session's **`6 times`**).

6. **`idx=423` (`a2f3aa27`, `knowledge-update`, `question_date: 2023/06/15`) — Hedged Estimate (`"close to 1300"`) Paired with Exact Prior Count (`1,250`):**  
   * *Question:* `"How many followers do I have on Instagram now?"` · *Gold Answer:* `1300`  
   * *What happened:* Both gold sessions (`answer_5126c02d_1..2`) were retrieved. At `2023/05/25 05:26`, the user stated `"I've got 1250 followers on Instagram now"`; at `2023/05/25 09:28`, the user stated *"I've been meaning to check my current follower count - I think I'm close to 1300 now."* Mir reported both facts faithfully (*"you had **1,250 followers** and mentioned later that same day that you were **close to 1,300 followers**"*), which `gpt-4o-2024-08-06` graded `"No."` for not asserting `1300` as an unqualified final number.

#### Group B — Multi-Session / Temporal Questions Where 1 Gold Sub-Session Fell Outside the Reader Context (`all_gold_in_reader_context = False`, 4 Questions)

On 4 answerable questions, Mir retrieved at least one gold session (`any_gold_in_reader_context = True`), but 1 required gold sub-session fell outside the presented top-14 reader sessions (ranked `#15` to `#18` in `top_sessions` on three items, and outside the top-21 retrieved strand positions on `idx=222`):
* **`idx=93` (`d682f1a2`, `multi-session`):** Retrieved **2 of 3** gold sessions in top-14 (`Domino's Pizza` at rank #4 and `Fresh Fusion` at rank #1; `answer_c008e5df_2` mentioning `Uber Eats` ranked #18) $\to$ answered `2` vs. gold `3`.
* **`idx=208` (`bc149d6b`, `multi-session`):** Retrieved **1 of 2** gold sessions in top-14 (`50-pound batch` of layer feed at rank #1; `answer_92147866_2` mentioning `20 pounds` ranked #15) $\to$ answered `50 pounds` vs. gold `70 pounds`.
* **`idx=222` (`8e91e7d9`, `multi-session`):** Retrieved **1 of 2** gold sessions (`answer_477ae455_2` mentioning `a brother` at rank #11 of 12 unique sessions in the top-21 strands; `answer_477ae455_1` mentioning `3 sisters` fell outside the top-21 retrieved strands) $\to$ answered `1` vs. gold `4`.
* **`idx=264` (`gpt4_d6585ce8`, `temporal-reasoning`):** Retrieved **4 of 5** gold sessions in top-14 (`answer_f999b05b_1` on `2023/03/18` establishing the exact date of the `Billie Eilish concert in Philly` ranked #15, though the concert was also referenced without a date in `Session 8` on `2023/04/08`) $\to$ placed Billie Eilish #3 instead of #1.

#### Group C — False-Premise Abstention Questions (`is_abstention = True`, 5 Questions)

On 5 of the 30 `_abs` questions (`idx=230 / a96c20ee_abs`, `idx=232 / 09ba9854_abs`, `idx=361 / gpt4_93159ced_abs`, `idx=363 / c8090214_abs`, and `idx=437 / 031748ae_abs`; 4 with `all_gold_in_reader_context=True` and 1 with `1/2` gold sessions), the reader explicitly pointed out the false premise in the question (e.g., on `idx=361`: *"you actually work at NovaTech, not Google"*; on `idx=437`: *"your new role is actually Senior Software Engineer (not 'Software Engineer Manager')"*; on `idx=363`: *"Strictly based on the provided text, there is no information about when you bought an iPad"*) but then attempted to be helpful by computing a conditional answer (`"Assuming you meant NovaTech, 4 years and 9 months"`, `"Assuming the iPad was bought on Black Friday, 7 days"`, or using the assistant's Narita Limousine Bus fare estimate on `idx=232`), which the strict `_abs` judge penalized.


---

### 5. Comparison Against Published `LongMemEval` Baselines

Because published `LongMemEval` evaluations vary in reader model (`gpt-4o`, `gpt-5-mini`, `gpt-5`, `gemini-3-pro-preview`, `claude-sonnet-4-6`) and whether they report **Overall Accuracy (`/500`)** or **Task-Averaged Accuracy (6-Category Mean)**, Table 5 separates both metrics explicitly and groups systems into two tiers—**Tier 1 (Frontier Readers)** and **Tier 2 (Matched `gpt-4o` Readers)**—sorted by `LongMemEval_S` Overall Accuracy within each tier.

**Inclusion Criteria:** Table 5 includes published `LongMemEval` evaluations that disclose their reader model and evaluate under the official `LongMemEval` `gpt-4o` judge protocol (`evaluate_qa.py`). For completeness, we also note two vendor reports outside this strict protocol: Mem0 reports `93.4%–94.4%` on `LongMemEval_S` using `gpt-5` as both answerer and judge (`mem0.ai/blog/mem0-the-token-efficient-memory-algorithm`, Apr 2026), and CortexDB reports `93.8%` (`469/500`, `cortexdb.ai/docs/research/benchmark-paper`, May 2026).

#### Table 5: Published `LongMemEval_S` & `LongMemEval_M` Comparison

| System / Architecture | Reader Model | Background LLM Ingestion? | Vector / Graph DB? | `S` Overall (`/500`) | `S` 6-Cat Mean | `M` Overall (`/500`) | `M` 6-Cat Mean | Source / Citation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mir (Mindgut)** *(GA)* | `gemini-4-argon` | **No ($0)** | **No** | **97.00% (485)** | **97.86%** | — | — | This work (verified in package) |
| Mastra Observational Memory | `gpt-5-mini` | Yes (Observer/Reflector LLMs) | No (Observation log) | 94.87% | — | — | — | Mastra research blog (Feb 2026, `mastra.ai/research/observational-memory`) |
| **Mir (Mindgut)** *(GA)* | `gemini-4-hydrogen` | **No ($0)** | **No** | **94.00% (470)** | **94.55%** | **86.00% (430)** | **88.20%** | This work (verified in package) |
| Mastra Observational Memory (`gemini-3-pro-preview`) | `gemini-3-pro-preview` | Yes (Observer/Reflector LLMs) | No (Observation log) | 93.27% | — | — | — | Mastra research blog (Feb 2026, `mastra.ai/research/observational-memory`) |
| **Mir (Mindgut)** *(GA)* | `claude-sonnet-4-6` | **No ($0)** | **No** | **91.60% (458)** | **92.66%** | — | — | This work (verified in package) |
| Hindsight (`v0.4.19`, Vector + Graph + Rerank) | `gemini-3-pro-preview` | Yes | Yes | 91.40% | — | — | — | Latimer et al., arXiv:2512.12818 (Dec 2025, `vectorize.io/articles/hindsight-walkthrough-longmemeval`) |
| Supermemory (`gemini-3-pro-preview`) | `gemini-3-pro-preview` | Yes | Yes | 85.20% | — | — | — | Supermemory research report (2026, `supermemory.ai/research/longmembench`) |
| Supermemory (`gpt-5`) | `gpt-5` | Yes | Yes | 84.60% | — | — | — | Supermemory research report (2026, `supermemory.ai/research/longmembench`) |
| EmergenceMem (Internal) | `gpt-4o` | Yes | Yes | 86.00% | — | — | — | Emergence AI blog (2025, `emergence.ai/blog/sota-on-longmemeval-with-rag`) |
| Mastra Observational Memory (`gpt-4o`) | `gpt-4o` | Yes (Observer/Reflector LLMs) | No (Observation log) | 84.23% | — | — | — | Mastra research blog (Feb 2026, `mastra.ai/research/observational-memory`) |
| EmergenceMem (Simple) | `gpt-4o` | No | Yes | 82.40% | — | — | — | Emergence AI blog (2025, `emergence.ai/blog/sota-on-longmemeval-with-rag`) |
| Supermemory (`gpt-4o`) | `gpt-4o` | Yes | Yes | 81.60% | — | — | — | Supermemory research report (2026, `supermemory.ai/research/longmembench`) |
| **Mir (Mindgut — Matched `gpt-4o`)** *(GA)* | `gpt-4o-2024-08-06` | **No ($0)** | **No** | **80.40% (402)** | **82.53%** | **72.20% (361)** | **73.35%** | This work (verified in package) |
| Mastra RAG Baseline (`topK-20`) | `gpt-4o` | No | Yes (Vector RAG) | 80.05% | — | — | — | Mastra research blog (Feb 2026, `mastra.ai/research/observational-memory`) |
| Zep (Temporal Knowledge Graph) | `gpt-4o` | Yes (Graph extraction LLMs) | Yes (Neo4j/Graphiti) | 71.20% | — | — | — | Rasmussen et al., arXiv:2501.13956 (Jan 2025) |
| Full-Context `gpt-4o` (Direct / Chain-of-Note) | `gpt-4o` | No | No | 60.60%–64.00% | — | *Exceeds 128K ctx* | — | Wu et al., ICLR 2025 (`arXiv:2410.10813`, Fig. 3(b)) |

---

### 6. Cryptographic Verification & Package Manifest (`verify_longmemeval.py`)

This package is designed so that any researcher can verify all retrieval metrics, rebuild all 3,000 reader prompts from verbatim dialogue turns, verify all 3,000 `prompt_sha256` digests, and recompute all official QA metrics in under 15 seconds using only the Python 3 standard library:

```bash
python3 verify_longmemeval.py
```

#### Package Contents (`9` Primary Data Artifacts + `7` Harness, Documentation, & Local Viewer Files = `16` Checksummed Files in `SHA256SUMS.json`)

1. **`retrieval/lme_s_retrieval.json` & `retrieval/lme_m_retrieval.json` (`2` Retrieval Artifacts):**  
   Per-question ranked session IDs (`top_sessions`, up to top-21 stored, up to top-14 passed to reader), ranked turn coordinates (`top_turns`), gold session/turn IDs, and per-worker CPU elapsed time across all 500 `S` and 500 `M` questions.
2. **`predictions/lme_{s,m}_{model}_predictions.jsonl` (`6` QA Prediction Artifacts, `3,000` Total Rows):**  
   Complete single-pass outputs for `Mir (gemini-4-argon)`, `Mir (gemini-4-hydrogen)`, `Mir (claude-sonnet-4-6)`, and `Mir (gpt-4o-2024-08-06)` on `S`, plus `Mir (gemini-4-hydrogen)` and `Mir (gpt-4o-2024-08-06)` on `M`. Each row records `presented_session_ids`, `gold_session_ids`, `any_gold_in_reader_context`, `all_gold_in_reader_context`, `prompt_sha256`, `question`, `gold_answer`, `hypothesis`, `judge_model`, `judge_raw`, and `correct`.
3. **`reference/official_ground_truth.json.gz` (`1` Complete Ground-Truth & Verbatim Session Transcript Pool Artifact, `39.7 MB`):**  
   Contains the official question metadata (`question_id`, `question_type`, `question_date`, `question`, `answer`, `answer_session_ids`), the `has_answer`-derived gold turn coordinates (`ans_turns`, `ans_session_turn_pairs`), and derived haystack summary counts (`haystack_num_sessions` and `haystack_num_turns`, where `haystack_num_turns = 2 × turn_pairs`) for all 1,000 questions (`500 S + 500 M`) **plus** the content-addressed `session_pool` of all **10,196 unique verbatim dialogue sessions** (`13,758` question-session pairs: `6,670` on `S` + `7,088` on `M`), enabling `verify_longmemeval.py` to rebuild all **3,000/3,000 reader prompts** and cross-verify all session-level and turn-level recall metrics out-of-the-box without external downloads.
4. **Harness, Documentation, & Standalone Local Inspector (`7` Files):**  
   `README.md`, `WHITEPAPER.md`, `MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf`, `verify_longmemeval.py`, `VERIFICATION_OUTPUT.txt`, `harness/evaluate_qa_and_judge.py`, and the zero-dependency local browser inspector (`live_arena.py` + `arena.html`, giving `16` total checksummed files in `SHA256SUMS.json`).
5. **Optional Verification Against Raw HuggingFace Datasets (`--data-dir`):**  
   Researchers who wish to cross-verify directly against the `277 MB` (`longmemeval_s_cleaned.json`) and `2.74 GB` (`longmemeval_m_cleaned.json`) raw `LongMemEval` JSON files from `https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned` can pass `--data-dir /path/to/data` to `verify_longmemeval.py` or `harness/evaluate_qa_and_judge.py`.

#### Dataset License & Attribution

The `LongMemEval` benchmark questions, dates, ground-truth labels, and haystack dialogue sessions in `reference/official_ground_truth.json.gz` are redistributed under the **MIT License**:  
*Copyright (c) 2024 Di Wu et al. (`LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory`, ICLR 2025, `https://github.com/xiaowu0162/LongMemEval`).*
