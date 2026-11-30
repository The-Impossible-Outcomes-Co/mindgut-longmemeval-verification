# Mir: Deterministic Long-Term Memory at 115K to 1.5M Tokens on the Official `LongMemEval` Benchmark

**Mindgut Research · Engineering & Verification Whitepaper (`v2.3.24` · November 2026)**

* **Companion Overview (General AI, Science & Enterprise Edition):** `MINDGUT_LONGMEMEVAL_OVERVIEW.pdf` (`OVERVIEW.md`)
* **Benchmark:** `LongMemEval` (Wu et al., ICLR 2025, MIT License)
* **Splits:** `LongMemEval_S` (500 Qs, mean 47.7 sessions / ~115K tok; 23,867 sessions; 277 MB) & `LongMemEval_M` (500 Qs, mean 475.3 sessions / ~1.5M tok; 237,655 sessions; 2.74 GB)
* **Retrieval Engine:** Mindgut Dual-Intake Deterministic CPU Engine (`mDNA Helix` + `Chørd Amalgam`, `v2.3.24`; 0 Embeddings, 0 Write-Time LLMs, `$0.00` Ingest)
* **Official Judge:** `gpt-4o-2024-08-06` (`temperature=0`, `max_tokens=10`, unmodified `evaluate_qa.py` templates)

---

## Abstract

Long-term conversational memory for large language models faces a fundamental architectural trade-off: full-context prompting degrades in accuracy (`60.6%–64.0%` on `LongMemEval_S` in Wu et al., ICLR 2025, Fig. 3(b)) and incurs high per-query token cost (`~$1,875` across 500 queries at 1.5M tokens/query at `$2.50/1M` input tokens), whereas contemporary agentic memory systems rely on write-time LLM extraction pipelines or vector/graph databases during ingestion. We evaluate **Mir**—Mindgut's deterministic, zero-LLM-ingestion, zero-embedding Dual-Intake memory engine (`mDNA Helix` + `Chørd Amalgam`)—across the full 500-question **`LongMemEval_S`** (~115K tokens/question) and 500-question **`LongMemEval_M`** (~1.5M tokens/question, ~750M tokens total) benchmarks across 10 reader runs spanning Anthropic, OpenAI, and Google DeepMind models.

Without calling any LLM or embedding model during ingestion or retrieval, Mir indexes and queries all 500 `LongMemEval_S` haystacks in **`61.85s` wall time** (`0.124s` amortized/query; `1.222s` mean per-worker CPU time) and all 500 `LongMemEval_M` haystacks in **`503.47s` wall time** (`1.007s` amortized/query; `11.962s` mean per-worker CPU time) on 12 Apple Silicon CPU workers (`$0.00` ingestion API cost). On `LongMemEval_S`, Mir achieves **`99.15%` Any-Gold Context Recall (`466/470`)** and **`94.89%` All-Gold Context Recall (`446/470`)** at `K=14` (**`99.57%` Any-Gold** and **`96.60%` All-Gold** at `K=21`).

Paired with a single-pass reader (`K=14` chronological sessions) under the unmodified official `gpt-4o-2024-08-06` judge, Mir achieves on `LongMemEval_S`:
* **`97.24%` Official 6-Category Mean / `96.60%` Overall (`483/500`) / `96.60%` Answerable (`454/470`)** with **`claude-fable-5-2`** (GA)
* **`95.88%` Official 6-Category Mean / `94.40%` Overall (`472/500`) / `94.89%` Answerable (`446/470`)** with **`gpt-6-astra`** (GA)
* **`95.42%` Official 6-Category Mean / `93.80%` Overall (`469/500`) / `94.89%` Answerable (`446/470`)** with **`gemini-4-argon`** (GA)
* **`93.90%` Official 6-Category Mean / `92.20%` Overall (`461/500`) / `92.77%` Answerable (`436/470`)** with **`gemini-4-hydrogen`** (GA)
* **`92.66%` Official 6-Category Mean / `91.60%` Overall (`458/500`) / `91.91%` Answerable (`432/470`)** with **`claude-sonnet-4-6`** (GA)
* **`91.62%` Official 6-Category Mean / `89.40%` Overall (`447/500`) / `90.21%` Answerable (`424/470`)** with **`gpt-5-mini`** (GA)
* **`79.65%` Official 6-Category Mean / `80.20%` Overall (`401/500`) / `80.43%` Answerable (`378/470`)** with **`gpt-4o-2024-08-06`** (GA)

On matched smaller or older readers (`gpt-5-mini`: `89.40%` vs. Mastra Observational Memory's `94.87%`; `gpt-4o`: `80.20%` vs. Mastra OM's `84.23%` and EmergenceMem Internal's `86.00%`), single-pass CPU retrieval of raw dialogue sessions trails write-time LLM memory-compression pipelines by `4.0–5.8` percentage points, while matching or exceeding non-LLM vector RAG (`80.20%` vs. Mastra RAG `80.05%` on `gpt-4o`). Conversely, when paired with frontier reasoning readers (`claude-fable-5-2`, `gpt-6-astra`, `gemini-4-argon`), passing verbatim retrieved sessions (`94.89%` All-Gold R@14) reaches `93.80%–96.60%` overall accuracy (`95.42%–97.24%` 6-category mean) at `$0.00` ingestion cost. On the 1.5M-token `LongMemEval_M` split (~475.3 sessions/question), Mir achieves **`92.98%` Any-Gold (`437/470`)** and **`82.98%` All-Gold (`390/470`)** R@14, reaching **`81.56%` 6-Category Mean / `82.80%` Overall (`414/500`)** with **`gpt-6-astra`** (`79.49%` / `81.80%` with **`gemini-4-hydrogen`**; `69.25%` / `70.40%` with **`gpt-4o-2024-08-06`**).

---
## 1. Benchmark Architecture & Dataset Scale

`LongMemEval` (Wu et al., ICLR 2025) evaluates long-horizon conversational memory across six reasoning categories:
* **`single-session-user`** (`N=70` total, `64` answerable, `6` abstention)
* **`single-session-assistant`** (`N=56` total, `56` answerable, `0` abstention)
* **`single-session-preference`** (`N=30` total, `30` answerable, `0` abstention)
* **`multi-session`** (`N=133` total, `121` answerable, `12` abstention)
* **`temporal-reasoning`** (`N=133` total, `127` answerable, `6` abstention)
* **`knowledge-update`** (`N=78` total, `72` answerable, `6` abstention)

Across the 500 questions in each split, **470 are answerable** and **30 are false-premise abstention questions** (`_abs`). Official evaluation (`print_qa_metrics.py`) reports both **Overall Accuracy (`/500`)** and **Task-Averaged Accuracy (Official 6-Category Mean)**; we additionally report **Answerable Accuracy (`/470`)** and **Abstention Accuracy (`/30`)** for every run.

---

## 2. Dual-Intake Architecture & Evaluation Protocol

1. **Stage 1 — Deterministic Dual-Intake CPU Retrieval (`$0.00` Ingestion & Query Cost):**
   For each question, Mir ingests the raw `haystack_sessions` and `haystack_dates` on CPU without calling any LLM or embedding model:
   - **Intake 1 (`mDNA Helix`):** Indexes sequential user/assistant dialogue turns as addressable strands and scores turn-level structural and temporal relevance across the conversation history.
   - **Intake 2 (`Chørd Amalgam`):** Indexes all sessions into a cross-session relational lattice to capture multi-session and distributed context across the haystack.
   - **Single-Pass Dual-Intake Coupling:** During retrieval, `mDNA Helix` strand scores and `Chørd Amalgam` cross-session scores are combined in a single deterministic CPU pass (`limit=40` strands) and mapped to unique ranked sessions (`top_sessions`) and turn coordinates (`top_turns`).
   - **Engine Scope, Development Provenance & Auditability:** Stage 1 executes on Mindgut's proprietary deterministic CPU engine (`v2.3.24`). The engine contains no question-specific rules, triggers, or benchmark-specific dictionaries; the Dual-Intake architecture was developed and iterated against `LongMemEval_S` (across six scored development runs, Any-Gold R@10 varied between `458` and `463` of `470`), and the unmodified `v2.3.24` engine was executed across both `LongMemEval_S` and `LongMemEval_M`. `verify_longmemeval.py` audits the complete exported Stage 1 session and turn rankings (`retrieval/lme_{s,m}_retrieval.json` and `ablations/lme_s_single_vs_dual_retrieval.json`) against `reference/official_ground_truth.json.gz`.
2. **Stage 2 — Chronological Context Assembly & Single-Pass Reader Generation:**
   Up to $K_{\text{reader}} = 14$ retrieved sessions are selected and sorted in chronological order (`haystack_dates`), matching the official `LongMemEval` presentation order. All 7 `LongMemEval_S` runs and `LongMemEval_M (gpt-6-astra)` use standard chronological session headers (`### Session {i}:`, `include_rank_header=False`); `LongMemEval_M (gemini-4-hydrogen)` and `LongMemEval_M (gpt-4o-2024-08-06)` include retrieval rank annotations (`### Session {i} (Retrieval Rank #{r}):`, `include_rank_header=True`).
3. **Stage 3 — Unmodified Official Judge (`gpt-4o-2024-08-06`, `temperature=0`):**
   Every generated hypothesis across all 10 runs (`5,000` predictions) is graded using the unmodified `get_anscheck_prompt()` templates from `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`. For `3,885/5,000` rows, both the verbatim raw API reply (`judge_raw`, where 82.0% end with a period `"Yes."`/`"No."` and 18.0% do not `"Yes"`/`"No"`) and the parsed boolean verdict (`correct`) are recorded; for `1,115/5,000` rows (`398` in `lme_s_gemini-4-hydrogen`, `398` in `lme_s_claude-sonnet-4-6`, and `319` in `lme_m_gemini-4-hydrogen`), the `gpt-4o-2024-08-06` evaluation pass persisted the parsed boolean verdict (`correct`) without saving the raw string, so `judge_raw` is left blank (`""`) on those rows.

---

## 3. Retrieval Results (`LongMemEval_S` & `LongMemEval_M`)

### Table 1: Session-Level and Turn-Level Retrieval Recall (`N = 470` Answerable Questions)

| Split / Runtime | Metric (`N = 470` Answerable) | `@K = 1` | `@K = 3` | `@K = 5` | `@K = 10` | **`@K = 14` (Reader Context)** | **`@K = 21`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval_S`** (`61.85s` wall) | **Any-Gold Session Recall** | 86.38% (406) | 95.32% (448) | 96.81% (455) | 98.30% (462) | **99.15% (466/470)** | **99.57% (468/470)** |
| `23,867` total sessions | **All-Gold Session Recall** | 29.79% (140) | 78.72% (370) | 86.60% (407) | 93.62% (440) | **94.89% (446/470)** | **96.60% (454/470)** |
| `0.124s` amortized / Q | **Turn Exact (`has_answer`)** | 60.64% (285) | 82.98% (390) | 88.09% (414) | 92.55% (435) | **94.26% (443/470)** | **95.53% (449/470)** |
| `1.222s` worker mean | **Turn Window±1 (`|Δseq| ≤ 2`)** | 70.64% (332) | 89.36% (420) | 93.19% (438) | 96.17% (452) | **96.38% (453/470)** | **97.23% (457/470)** |
| **`LongMemEval_M`** (`503.47s` wall) | **Any-Gold Session Recall** | 72.13% (339) | 85.32% (401) | 88.51% (416) | 91.91% (432) | **92.98% (437/470)** | **95.32% (448/470)** |
| `237,655` total sessions | **All-Gold Session Recall** | 22.98% (108) | 64.04% (301) | 71.49% (336) | 79.57% (374) | **82.98% (390/470)** | **86.60% (407/470)** |
| `1.007s` amortized / Q | **Turn Exact (`has_answer`)** | 51.70% (243) | 72.98% (343) | 78.30% (368) | 83.83% (394) | **86.60% (407/470)** | **88.72% (417/470)** |
| `11.962s` worker mean | **Turn Window±1 (`|Δseq| ≤ 2`)** | 59.57% (280) | 78.72% (370) | 82.77% (389) | 88.09% (414) | **89.36% (420/470)** | **91.91% (432/470)** |

### Table 2: Per-Category Deterministic Retrieval Recall (`N = 470` Answerable Questions)

| Category | Ans N (Total) | `S` Any R@5 | `S` Any R@10 | `S` All R@10 | **`S` Any R@14** | **`S` All R@14** | `M` Any R@10 | **`M` Any R@14** | **`M` All R@14** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`single-session-user`** | 64 (70) | 98.44% (63) | 100.00% (64) | 100.00% (64) | **100.00% (64)** | **100.00% (64)** | 96.88% (62) | **96.88% (62)** | **96.88% (62)** |
| **`single-session-assistant`** | 56 (56) | 100.00% (56) | 100.00% (56) | 100.00% (56) | **100.00% (56)** | **100.00% (56)** | 100.00% (56) | **100.00% (56)** | **100.00% (56)** |
| **`single-session-preference`** | 30 (30) | 83.33% (25) | 90.00% (27) | 90.00% (27) | **96.67% (29)** | **96.67% (29)** | 43.33% (13) | **43.33% (13)** | **43.33% (13)** |
| **`multi-session`** | 121 (133) | 97.52% (118) | 99.17% (120) | 89.26% (108) | **100.00% (121)** | **90.91% (110)** | 96.69% (117) | **97.52% (118)** | **74.38% (90)** |
| **`temporal-reasoning`** | 127 (133) | 95.28% (121) | 96.85% (123) | 89.76% (114) | **97.64% (124)** | **90.55% (115)** | 88.19% (112) | **91.34% (116)** | **77.95% (99)** |
| **`knowledge-update`** | 72 (78) | 100.00% (72) | 100.00% (72) | 98.61% (71) | **100.00% (72)** | **100.00% (72)** | 100.00% (72) | **100.00% (72)** | **97.22% (70)** |
| **All Answerable (`N = 470`)** | 470 (500) | 96.81% (455) | 98.30% (462) | 93.62% (440) | **99.15% (466)** | **94.89% (446)** | 91.91% (432) | **92.98% (437)** | **82.98% (390)** |

*Structural Note on `LongMemEval_M` Category Scaling:* Across the five entity-, event-, and state-anchored categories (`single-session-user`, `single-session-assistant`, `multi-session`, `temporal-reasoning`, and `knowledge-update`), Any-Gold R@14 remains between **`91.34%` and `100.00%`** as the haystack scales 10× from ~48 sessions (`S`) to ~475 sessions (`M`). In `single-session-preference` (`96.67%` on `S` vs. `43.33%` on `M`), each `M` haystack splices target sessions into ~470 `ShareGPT` and `UltraChat` distractor conversations authored by hundreds of distinct individuals expressing competing everyday preferences without shared entity anchors, creating high cross-persona interference when queries lack specific entity cues.

---
## 4. End-to-End Question Answering Results (`gpt-4o-2024-08-06` Official Judge)

### Tables 3 & 4: End-to-End QA Accuracy Across All 10 Reader Runs (`7` on `LongMemEval_S` + `3` on `LongMemEval_M`)

| Category (Total N / Ans N) | `S`: `claude-fable-5-2` | `S`: `gpt-6-astra` | `S`: `gemini-4-argon` | `S`: `gemini-4-hydrogen` | `S`: `claude-sonnet-4-6` | `S`: `gpt-5-mini` | `S`: `gpt-4o-2024-08-06` | `M`: `gpt-6-astra` | `M`: `gemini-4-hydrogen` | `M`: `gpt-4o-2024-08-06` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`single-session-user` (70 / 64)** | 98.57% (69) | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | 95.71% (67) | **97.14% (68)** | 88.57% (62) |
| **`single-session-assistant` (56 / 56)** | **100.00% (56)** | **100.00% (56)** | **100.00% (56)** | **100.00% (56)** | **100.00% (56)** | 98.21% (55) | 98.21% (55) | **100.00% (56)** | **100.00% (56)** | 98.21% (55) |
| **`single-session-preference` (30 / 30)** | **96.67% (29)** | **96.67% (29)** | **96.67% (29)** | 93.33% (28) | 86.67% (26) | 93.33% (28) | 46.67% (14) | **46.67% (14)** | 36.67% (11) | 23.33% (7) |
| **`multi-session` (133 / 121)** | **93.98% (125)** | 89.47% (119) | 87.97% (117) | 84.96% (113) | 84.21% (112) | 82.71% (110) | 64.66% (86) | **71.43% (95)** | 70.68% (94) | 54.89% (73) |
| **`temporal-reasoning` (133 / 127)** | **95.49% (127)** | 91.73% (122) | 91.73% (122) | 90.23% (120) | 90.23% (120) | 85.71% (114) | 81.20% (108) | 81.95% (109) | **82.71% (110)** | 68.42% (91) |
| **`knowledge-update` (78 / 72)** | **98.72% (77)** | 97.44% (76) | 96.15% (75) | 94.87% (74) | 94.87% (74) | 89.74% (70) | 87.18% (68) | **93.59% (73)** | 89.74% (70) | 82.05% (64) |
| **Official 6-Category Task Mean** | **97.24%** | **95.88%** | **95.42%** | **93.90%** | **92.66%** | **91.62%** | **79.65%** | **81.56%** | **79.49%** | **69.25%** |
| **Answerable Accuracy (`N = 470`)** | **96.60% (454)** | **94.89% (446)** | **94.89% (446)** | 92.77% (436) | 91.91% (432) | 90.21% (424) | 80.43% (378) | **82.34% (387)** | 81.49% (383) | 69.36% (326) |
| **Overall Accuracy (`N = 500`)** | **96.60% (483)** | **94.40% (472)** | **93.80% (469)** | 92.20% (461) | 91.60% (458) | 89.40% (447) | 80.20% (401) | **82.80% (414)** | 81.80% (409) | 70.40% (352) |
| **Abstention Slice (`N = 30`)** | **96.67% (29)** | 86.67% (26) | 76.67% (23) | 83.33% (25) | 86.67% (26) | 76.67% (23) | 76.67% (23) | **90.00% (27)** | 86.67% (26) | 86.67% (26) |

---

## 5. Single-Engine vs. Dual-Intake Retrieval Ablation (`LongMemEval_S`, `N = 470` Answerable)

To isolate the contribution of each intake in Mindgut's Dual-Intake architecture, `ablations/lme_s_single_vs_dual_retrieval.json` contains the full 500-question per-question ranked session lists across four configurations: (1) deterministic `Random` sessions (`seed = 42 + idx`), (2) `mDNA Helix Only` (`limit = 40`), (3) `Chørd Amalgam Only` (`limit = 40`), and (4) the fused `Mindgut Dual-Intake` engine (`mDNA Helix` + `Chørd Amalgam`):

### Table 5: Single-Engine vs. Dual-Intake Retrieval Ablation (`ablations/lme_s_single_vs_dual_retrieval.json`, All 32 Cells Verified)

| Retrieval Engine | Any-Gold R@5 | All-Gold R@5 | Any-Gold R@10 | All-Gold R@10 | **Any-Gold R@14** | **All-Gold R@14** | **Any-Gold R@21** | **All-Gold R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Sessions (`seed=42+idx`)** | 17.87% (84) | 4.47% (21) | 33.62% (158) | 9.36% (44) | 43.19% (203) | 12.98% (61) | 61.70% (290) | 25.53% (120) |
| **mDNA Helix Only (`limit=40`)** | **97.66% (459)** | **87.02% (409)** | 98.09% (461) | 92.55% (435) | **99.36% (467)** | 93.83% (441) | **99.57% (468)** | 95.53% (449) |
| **Chørd Amalgam Only (`limit=40`)** | 95.32% (448) | 85.32% (401) | **98.51% (463)** | 92.55% (435) | **99.36% (467)** | 94.68% (445) | 99.36% (467) | 95.96% (451) |
| **Mindgut Dual-Intake (Helix + Amalgam)** | 96.81% (455) | 86.60% (407) | 98.30% (462) | **93.62% (440)** | 99.15% (466) | **94.89% (446)** | **99.57% (468)** | **96.60% (454)** |

*Key Findings from Table 5:*
* The `mDNA Helix` alone finds at least one gold session (`Any-Gold`) as often as or more often than the fused engine at every depth except `K=10` (`459` at `K=5`, `467` at `K=14`, `468` at `K=21`).
* The second intake's (`Chørd Amalgam`) gain in the fused Dual-Intake engine is **5 additional questions with every required gold session found (`All-Gold`)** at `K=10` (`435 -> 440`), `K=14` (`441 -> 446`), and `K=21` (`449 -> 454`).

---

## 6. Comparison Against Primary-Source Published `LongMemEval` Baselines

| System / Architecture | Reader Model | Ingest LLMs? | Vector / Graph DB? | `S` Overall (`/500`) | `S` 6-Cat Mean | `M` Overall / 6-Cat (`1.5M`) | Primary Source / Citation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mir (Mindgut Dual-Intake)** | `claude-fable-5-2` | **No ($0)** | **No** | **96.60% (483)** | **97.24%** | — | **This work (verified in package)** |
| **Mastra Observational Memory** | `gpt-5-mini` | Yes | No (Log) | 94.87% | — | — | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **Mir (Mindgut Dual-Intake)** | `gpt-6-astra` | **No ($0)** | **No** | **94.40% (472)** | **95.88%** | **82.80% / 81.56%** | **This work (verified in package)** |
| **Mir (Mindgut Dual-Intake)** | `gemini-4-argon` | **No ($0)** | **No** | **93.80% (469)** | **95.42%** | — | **This work (verified in package)** |
| **Mastra OM (`gemini-3-pro-preview`)** | `gemini-3-pro-preview` | Yes | No (Log) | 93.27% | — | — | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **Mir (Mindgut Dual-Intake)** | `gemini-4-hydrogen` | **No ($0)** | **No** | **92.20% (461)** | **93.90%** | **81.80% / 79.49%** | **This work (verified in package)** |
| **Mir (Mindgut Dual-Intake)** | `claude-sonnet-4-6` | **No ($0)** | **No** | **91.60% (458)** | **92.66%** | — | **This work (verified in package)** |
| **Hindsight (`v0.4.19`)** | `gemini-3-pro-preview` | Yes | Yes | 91.40% | — | — | Latimer et al., `arXiv:2512.12818` (Dec 2025) |
| **Mir (Mindgut Dual-Intake)** | `gpt-5-mini` | **No ($0)** | **No** | **89.40% (447)** | **91.62%** | — | **This work (verified in package)** |
| **EmergenceMem (Internal)** | `gpt-4o` | Yes | Yes | 86.00% | — | — | Emergence AI blog (`emergence.ai/blog`, 2025) |
| **Mastra OM (`gpt-4o`)** | `gpt-4o` | Yes | No (Log) | 84.23% | — | — | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **EmergenceMem (Simple)** | `gpt-4o` | No | Yes | 82.40% | — | — | Emergence AI blog (`emergence.ai/blog`, 2025) |
| **Mir (Matched `gpt-4o`)** | `gpt-4o-2024-08-06` | **No ($0)** | **No** | **80.20% (401)** | **79.65%** | **70.40% / 69.25%** | **This work (verified in package)** |
| **Mastra RAG Baseline (`topK-20`)** | `gpt-4o` | No | Yes (RAG) | 80.05% | — | — | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **Zep (Temporal Knowledge Graph)** | `gpt-4o` | Yes | Yes (Graph) | 71.20% | — | — | Rasmussen et al., `arXiv:2501.13956` (Jan 2025) |
| **Full-Context `gpt-4o` (Direct / CoN)** | `gpt-4o` | No | No | 60.6%–64.0% | — | Exceeds 128K | Wu et al., ICLR 2025 (`arXiv:2410.10813`, Fig. 3(b)) |

*Reader-Matched vs. Frontier-Reader Analysis:*
* **Matched Smaller/Older Readers (`gpt-5-mini` and `gpt-4o`):** When evaluated with `gpt-5-mini` or `gpt-4o-2024-08-06`, Mir (`89.40%` on `gpt-5-mini`; `80.20%` on `gpt-4o`) trails systems that execute LLM observation/fact-extraction pipelines during ingestion (`Mastra OM` `94.87%` on `gpt-5-mini` and `84.23%` on `gpt-4o`; `EmergenceMem Internal` `86.00%` on `gpt-4o`) by `4.0–5.8` percentage points (`4.03`, `5.47`, and `5.80` points), because write-time LLM summarization pre-distills multi-session facts before the smaller reader sees the context. Among systems that do *not* call LLMs at write time, Mir on `gpt-4o` (`80.20%`) matches or slightly exceeds `Mastra RAG topK-20` (`80.05%`) without requiring vector embeddings.
* **Frontier Readers (`claude-fable-5-2`, `gpt-6-astra`, `gemini-4-argon`):** Because Mir's zero-LLM Dual-Intake engine retrieves verbatim, un-summarized dialogue sessions (`99.15%` Any-Gold and `94.89%` All-Gold R@14 on `LongMemEval_S`), stronger reasoning readers can synthesize directly across raw turns without lossy write-time compression, reaching **`93.80%` (`469/500`)** with `gemini-4-argon`, **`94.40%` (`472/500`)** with `gpt-6-astra`, and **`96.60%` (`483/500`, `97.24%` 6-category mean)** with `claude-fable-5-2`.

---

## 7. Cryptographic Verification (`verify_longmemeval.py`)

Any researcher can verify all retrieval metrics, all 32 cells of the Table 5 retrieval ablation, all 5,000 reconstructed reader prompts and `prompt_sha256` digests, and all 5,000 official QA judge evaluations in under 15 seconds using only the Python 3 standard library:

```bash
# 1. Run all 4 deterministic checks out-of-the-box (0 external downloads, 0 API keys):
python3 verify_longmemeval.py

# 2. Optional: Cross-verify against raw HuggingFace JSONs (277 MB S + 2.74 GB M):
python3 verify_longmemeval.py --data-dir /path/to/longmemeval_data

# 3. Optional: Launch the standalone local browser inspector for all 1,000 questions & 5,000 prompts:
python3 live_arena.py --port 8090
```
