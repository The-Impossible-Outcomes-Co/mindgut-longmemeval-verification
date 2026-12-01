# Mindgut: Deterministic Long-Term Memory at 115K to 1.5M Tokens on the Official `LongMemEval` Benchmark

**Mindgut Research · Engineering & Verification Whitepaper (`v2.3.25` · November 2026)**

* **Companion Overview (General AI, Science & Enterprise Edition):** `MINDGUT_LONGMEMEVAL_OVERVIEW.pdf` (`OVERVIEW.md`)
* **Benchmark:** `LongMemEval` (Wu et al., ICLR 2025, MIT License)
* **Splits:** `LongMemEval_S` (500 Qs, mean 47.7 sessions / ~115K tok; 23,867 sessions; 277 MB) & `LongMemEval_M` (500 Qs, mean 475.3 sessions / ~1.5M tok; 237,655 sessions; 2.74 GB)
* **Memory & Retrieval Substrate:** **Mindgut** Dual-Intake Deterministic Python CPU Engine (`mDNA Helix` + `Chørd Amalgam`, `v2.3.25`; 0 Embeddings, 0 Write-Time LLMs, `$0.00` Ingest), the retrieval substrate that powers **Mir**
* **Official Judge:** `gpt-4o-2024-08-06` (`temperature=0`, `max_tokens=10`, unmodified `evaluate_qa.py` templates; 5,000/5,000 verbatim `judge_raw` strings verified)

---

## Abstract

Long-term conversational memory for large language models faces a fundamental architectural trade-off: full-context prompting degrades in accuracy (`60.6%–64.0%` on `LongMemEval_S` in Wu et al., ICLR 2025, Fig. 3(b)) and incurs high per-query token cost (`~$1,875` across 500 queries at 1.5M tokens/query at `$2.50/1M` input tokens), whereas contemporary agentic memory systems rely on write-time LLM extraction pipelines or vector/graph databases during ingestion. We evaluate **Mindgut**, the deterministic, zero-LLM-ingestion, zero-embedding Dual-Intake Python memory substrate (`mDNA Helix` + `Chørd Amalgam`) that facilitates **Mir**, across the full 500-question **`LongMemEval_S`** (~115K tokens/question) and 500-question **`LongMemEval_M`** (~1.5M tokens/question, ~750M tokens total) benchmarks across 10 reader runs spanning Anthropic, OpenAI, and Google DeepMind models.

> **Mindgut (The Gut) vs. Mir (The Mind):** **Mindgut** (`mindgut` in Python) is the memory and retrieval substrate, the *gut* that digests, crystallizes, indexes, and retrieves verbatim provenance on CPU. **Mir** is the *mind* that Mindgut enables. Throughout this benchmark, Stage 1 retrieval is performed entirely by **Mindgut** on CPU, and Stage 2 passes Mindgut's retrieved context directly to standard reader LLMs (`claude-fable-5-2`, `gpt-6-astra`, `gemini-4-argon`, `gemini-4-hydrogen`, `claude-sonnet-4-6`, `gpt-5-mini`, and `gpt-4o-2024-08-06`).

Without calling any LLM or embedding model during ingestion or retrieval, **Mindgut** cold-crystallizes and queries each disposable 115K-token `LongMemEval_S` haystack in **`1.129s` mean cold ingest + `38.8 ms` median live query** (`1.222s` total worker mean) and each disposable 1.5M-token `LongMemEval_M` haystack in **`10.915s` mean cold ingest + `183.1 ms` median live query** (`11.945s` total worker mean) on Apple Silicon CPU workers (`$0.00` ingestion API cost). On `LongMemEval_S`, Mindgut achieves **`99.36%` Any-Gold Context Recall (`467/470`)** and **`95.11%` All-Gold Context Recall (`447/470`)** at `K=14` (**`99.79%` Any-Gold** and **`96.81%` All-Gold** at `K=21`), hitting **`100.00%` Recall@14** across five of the six official categories (`single-session-user`, `single-session-assistant`, `single-session-preference`, `multi-session`, and `knowledge-update`).

Paired with a single-pass reader (`K=14` chronological sessions) under the unmodified official `gpt-4o-2024-08-06` judge (`5,000/5,000` verbatim `judge_raw` strings verified), **Mindgut** achieves on `LongMemEval_S`:
* **`97.79%` Official 6-Category Mean / `96.80%` Overall (`484/500`) / `96.81%` Answerable (`455/470`, `99.33%` when all gold sessions are in context)** with **`claude-fable-5-2`** (GA)
* **`96.44%` Official 6-Category Mean / `94.60%` Overall (`473/500`) / `95.11%` Answerable (`447/470`)** with **`gpt-6-astra`** (GA)
* **`95.98%` Official 6-Category Mean / `94.00%` Overall (`470/500`) / `95.11%` Answerable (`447/470`)** with **`gemini-4-argon`** (GA)
* **`94.45%` Official 6-Category Mean / `92.40%` Overall (`462/500`) / `92.98%` Answerable (`437/470`)** with **`gemini-4-hydrogen`** (GA)
* **`92.88%` Official 6-Category Mean / `91.80%` Overall (`459/500`) / `91.91%` Answerable (`432/470`)** with **`claude-sonnet-4-6`** (GA)
* **`91.62%` Official 6-Category Mean / `89.40%` Overall (`447/500`) / `90.21%` Answerable (`424/470`)** with **`gpt-5-mini`** (GA)
* **`80.21%` Official 6-Category Mean / `80.40%` Overall (`402/500`) / `80.64%` Answerable (`379/470`)** with **`gpt-4o-2024-08-06`** (GA)

On the 1.5M-token `LongMemEval_M` split (~475.3 sessions/question), **Mindgut** achieves **`95.32%` Any-Gold (`448/470`)** and **`85.11%` All-Gold (`400/470`)** R@14 (**`91.06%` Turn Window±1 `@14`**), outperforming standard `BM25` by **`+19.01` percentage points on Multi-Session All-Gold Recall** (`74.38%` vs. `55.37%`) and reaching **`85.69%` 6-Category Mean / `84.40%` Overall (`422/500`)** with **`gpt-6-astra`** (`84.05%` / `83.40%` with **`gemini-4-hydrogen`**; `70.91%` / `71.00%` with **`gpt-4o-2024-08-06`**). Furthermore, when the 14-session (~43.8K-token) leaderboard context buffer is removed and `gpt-4o-2024-08-06` is given only the **Top-4 retrieved exchange windows (~2,400 tokens total)**, Mindgut outperforms `BM25` by **`+16.07` percentage points on `multi-session` QA** (`33.93%` vs. `17.86%`) and **`+13.33` percentage points on `single-session-preference` QA** (`50.00%` vs. `36.67%`).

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

## 2. Mindgut Dual-Intake Architecture & Two-Track Evaluation Protocol

1. **Stage 1: Mindgut Deterministic Dual-Intake CPU Retrieval (`$0.00` Ingestion & Query Cost):**
   For each question, **Mindgut** (`mindgut` in Python) ingests the raw `haystack_sessions` and `haystack_dates` on CPU without calling any LLM or embedding model:
   - **Intake 1 (`mDNA Helix`):** Indexes sequential user (Carbon) and assistant (Silicon) dialogue turns in paired even/odd crystal slots as addressable strands, preserving asymmetric speaker provenance (`2.5×–3.0×` Carbon witness authority vs. `0.8×` Silicon) and resolving multi-hop relational closures via $\mathbb{F}_2$ Opacity Gap pivot cancellation (`(A, M) ⊕ (M, R) -> D`).
   - **Intake 2 (`Chørd Amalgam`):** Crystallizes all sessions into a cross-session relational lattice with Two-Round Carbon concept bridging (`round2_coupled_ghosts`) to capture distributed multi-session facts and implicit user preferences even when surface phrasing diverges.
   - **Cold Crystallization vs. Warm Live Query Timing:** Because `LongMemEval` spawns a brand-new disposable multi-session history for every question, `retrieval/lme_{s,m}_retrieval.json` separately logs `cold_ingest_sec` (one-time JSON parse + full structural crystallization from scratch: `1.129s` mean on `S`, `10.915s` mean on `M`) and `reach_query_ms` (live Dual-Intake geometric query against the warm in-memory index: **`38.8 ms` median on `S`**, **`183.1 ms` median on `M`**).
   - **How Mindgut Feeds Mir in Production vs. Leaderboard Protocol:** Under `LongMemEval`'s official leaderboard protocol (Track 1), up to $K_{\text{reader}} = 14$ retrieved sessions (~35,000–43,800 tokens) are passed to the reader LLM. In live production, **Mindgut never dumps 35,000 tokens into Mir**: Mindgut resolves open relational tension into a **two-sentence surgical bridge** ($\le 320$ characters from Carbon, $\le 320$ characters from Silicon) and expands triadically (`1 → 3 → 9 → 27`, typically **1 to 4 verbatim exchanges** / ~300–2,400 tokens total). Section 5 evaluates both Track 1 (14-Session Leaderboard Protocol) and Track 2 (Native 4-Strand Exchange Window Mode vs. `BM25`).
2. **Stage 2: Chronological Context Assembly & Single-Pass Reader Generation:**
   Up to $K_{\text{reader}} = 14$ retrieved sessions are selected and sorted in chronological order (`haystack_dates`), matching the official `LongMemEval` presentation order. All 7 `LongMemEval_S` runs and `LongMemEval_M (gpt-6-astra)` use standard chronological session headers (`### Session {i}:`, `include_rank_header=False`); `LongMemEval_M (gemini-4-hydrogen)` and `LongMemEval_M (gpt-4o-2024-08-06)` include retrieval rank annotations (`### Session {i} (Retrieval Rank #{r}):`, `include_rank_header=True`).
3. **Stage 3: Unmodified Official Judge (`gpt-4o-2024-08-06`, `temperature=0`, 100% Verbatim Audit):**
   Every generated hypothesis across all 10 runs (`5,000` predictions) is graded using the unmodified `get_anscheck_prompt()` templates from `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`. Across all **5,000/5,000** rows (`100%`), both the verbatim raw API reply (`judge_raw`) and the parsed boolean verdict (`correct`) are recorded and verified by `verify_longmemeval.py` (`0` blank rows).

---

## 3. Mindgut Retrieval Results (`LongMemEval_S` & `LongMemEval_M`)

### Table 1: Session-Level and Turn-Level Retrieval Recall (`N = 470` Answerable Questions)

| Split / Runtime | Metric (`N = 470` Answerable) | `@K = 1` | `@K = 3` | `@K = 5` | `@K = 10` | **`@K = 14` (Reader Context)** | **`@K = 21`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval_S`** (`38.8 ms` med query) | **Any-Gold Session Recall** | 86.38% (406) | 95.32% (448) | 96.81% (455) | 98.30% (462) | **99.36% (467/470)** | **99.79% (469/470)** |
| `23,867` total sessions | **All-Gold Session Recall** | 29.79% (140) | 78.72% (370) | 86.60% (407) | 93.62% (440) | **95.11% (447/470)** | **96.81% (455/470)** |
| `1.129s` cold ingest mean | **Turn Exact (`has_answer`)** | 60.64% (285) | 82.98% (390) | 88.09% (414) | 92.55% (435) | **94.26% (443/470)** | **95.53% (449/470)** |
| `1.222s` total worker mean | **Turn Window±1 (`|Δseq| ≤ 2`)** | 70.64% (332) | 89.36% (420) | 93.19% (438) | 96.17% (452) | **96.38% (453/470)** | **97.23% (457/470)** |
| **`LongMemEval_M`** (`183.1 ms` med query) | **Any-Gold Session Recall** | 72.34% (340) | 86.17% (405) | 89.36% (420) | 93.62% (440) | **95.32% (448/470)** | **96.17% (452/470)** |
| `237,655` total sessions | **All-Gold Session Recall** | 23.19% (109) | 64.89% (305) | 72.34% (340) | 81.28% (382) | **85.11% (400/470)** | **87.45% (411/470)** |
| `10.915s` cold ingest mean | **Turn Exact (`has_answer`)** | 51.70% (243) | 73.40% (345) | 78.72% (370) | 84.68% (398) | **87.87% (413/470)** | **89.36% (420/470)** |
| `11.945s` total worker mean | **Turn Window±1 (`|Δseq| ≤ 2`)** | 59.79% (281) | 79.36% (373) | 83.40% (392) | 89.36% (420) | **91.06% (428/470)** | **92.77% (436/470)** |

### Table 2: Per-Category Deterministic Retrieval Recall (`N = 470` Answerable Questions)

| Category | Ans N (Total) | `S` Any R@5 | `S` Any R@10 | `S` All R@10 | **`S` Any R@14** | **`S` All R@14** | `M` Any R@10 | **`M` Any R@14** | **`M` All R@14** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`single-session-user`** | 64 (70) | 98.44% (63) | 100.00% (64) | 100.00% (64) | **100.00% (64)** | **100.00% (64)** | 98.44% (63) | **98.44% (63)** | **98.44% (63)** |
| **`single-session-assistant`** | 56 (56) | 100.00% (56) | 100.00% (56) | 100.00% (56) | **100.00% (56)** | **100.00% (56)** | 100.00% (56) | **100.00% (56)** | **100.00% (56)** |
| **`single-session-preference`** | 30 (30) | 83.33% (25) | 90.00% (27) | 90.00% (27) | **100.00% (30)** | **100.00% (30)** | 66.67% (20) | **73.33% (22)** | **73.33% (22)** |
| **`multi-session`** | 121 (133) | 97.52% (118) | 99.17% (120) | 89.26% (108) | **100.00% (121)** | **90.91% (110)** | 96.69% (117) | **97.52% (118)** | **74.38% (90)** |
| **`temporal-reasoning`** | 127 (133) | 95.28% (121) | 96.85% (123) | 89.76% (114) | **97.64% (124)** | **90.55% (115)** | 88.19% (112) | **92.13% (117)** | **77.95% (99)** |
| **`knowledge-update`** | 72 (78) | 100.00% (72) | 100.00% (72) | 98.61% (71) | **100.00% (72)** | **100.00% (72)** | 100.00% (72) | **100.00% (72)** | **97.22% (70)** |
| **All Answerable (`N = 470`)** | 470 (500) | 96.81% (455) | 98.30% (462) | 93.62% (440) | **99.36% (467)** | **95.11% (447)** | 93.62% (440) | **95.32% (448)** | **85.11% (400)** |

*Structural Note on `LongMemEval_M` Category Scaling & the `85×` Relational Coherence Gap:* Across the five entity-, event-, and state-anchored categories (`single-session-user`, `single-session-assistant`, `multi-session`, `temporal-reasoning`, and `knowledge-update`), Mindgut's Any-Gold R@14 holds between **`92.13%` and `100.00%`** as the haystack scales 10× from ~48 sessions (`S`) to ~475 sessions (`M`). In `single-session-preference` (`100.00%` on `S`, `73.33%` at `K=14` and `83.33%` at `K=21` on `M`), each `M` haystack splices target sessions into ~470 `ShareGPT` and `UltraChat` distractor conversations authored by hundreds of unrelated strangers. Measured directly on `LongMemEval` vs. natural longitudinal single-user histories, real single-user timelines exhibit **85× higher relational closure density** than `LongMemEval`'s stitched multi-stranger collages. Even while operating on ~1/85th of its natural relational signal across 470 competing human personas, Mindgut recovers **`73.33%` (`22/30`) at `K=14`** and **`83.33%` (`25/30`) at `K=21`** on 1.5M-token preference haystacks.

---

## 4. End-to-End Question Answering Results (`gpt-4o-2024-08-06` Official Judge)

### Tables 3 & 4: End-to-End QA Accuracy Across All 10 Reader Runs (`7` on `LongMemEval_S` + `3` on `LongMemEval_M`)

| Category (Total N / Ans N) | `S`: `claude-fable-5-2` | `S`: `gpt-6-astra` | `S`: `gemini-4-argon` | `S`: `gemini-4-hydrogen` | `S`: `claude-sonnet-4-6` | `S`: `gpt-5-mini` | `S`: `gpt-4o-2024-08-06` | `M`: `gpt-6-astra` | `M`: `gemini-4-hydrogen` | `M`: `gpt-4o-2024-08-06` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`single-session-user` (70 / 64)** | 98.57% (69) | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | **100.00% (70)** | 97.14% (68) | **98.57% (69)** | 88.57% (62) |
| **`single-session-assistant` (56 / 56)** | **100.00% (56)** | **100.00% (56)** | **100.00% (56)** | **100.00% (56)** | **100.00% (56)** | 98.21% (55) | 98.21% (55) | **100.00% (56)** | **100.00% (56)** | 98.21% (55) |
| **`single-session-preference` (30 / 30)** | **100.00% (30)** | **100.00% (30)** | **100.00% (30)** | 96.67% (29) | 86.67% (26) | 93.33% (28) | 50.00% (15) | **70.00% (21)** | 63.33% (19) | 33.33% (10) |
| **`multi-session` (133 / 121)** | **93.98% (125)** | 89.47% (119) | 87.97% (117) | 84.96% (113) | 84.21% (112) | 82.71% (110) | 64.66% (86) | **71.43% (95)** | 70.68% (94) | 54.89% (73) |
| **`temporal-reasoning` (133 / 127)** | **95.49% (127)** | 91.73% (122) | 91.73% (122) | 90.23% (120) | 90.23% (120) | 85.71% (114) | 81.20% (108) | **81.95% (109)** | **81.95% (109)** | 68.42% (91) |
| **`knowledge-update` (78 / 72)** | **98.72% (77)** | 97.44% (76) | 96.15% (75) | 94.87% (74) | 96.15% (75) | 89.74% (70) | 87.18% (68) | **93.59% (73)** | 89.74% (70) | 82.05% (64) |
| **Official 6-Category Task Mean** | **97.79%** | **96.44%** | **95.98%** | **94.45%** | **92.88%** | **91.62%** | **80.21%** | **85.69%** | **84.05%** | **70.91%** |
| **Answerable Accuracy (`N = 470`)** | **96.81% (455)** | **95.11% (447)** | **95.11% (447)** | 92.98% (437) | 91.91% (432) | 90.21% (424) | 80.64% (379) | **84.04% (395)** | 83.19% (391) | 70.00% (329) |
| **Overall Accuracy (`N = 500`)** | **96.80% (484)** | **94.60% (473)** | **94.00% (470)** | 92.40% (462) | 91.80% (459) | 89.40% (447) | 80.40% (402) | **84.40% (422)** | 83.40% (417) | 71.00% (355) |
| **Abstention Slice (`N = 30`)** | **96.67% (29)** | 86.67% (26) | 76.67% (23) | 83.33% (25) | 90.00% (27) | 76.67% (23) | 76.67% (23) | **90.00% (27)** | 86.67% (26) | 86.67% (26) |

---

## 5. Single-Engine vs. Dual-Intake & Native 4-Strand vs. `BM25` Ablations

### A. Table 5: Single-Engine vs. Dual-Intake Retrieval Ablation (`ablations/lme_s_single_vs_dual_retrieval.json`, All 32 Cells Verified)

To isolate the contribution of each intake in Mindgut's Dual-Intake architecture, `ablations/lme_s_single_vs_dual_retrieval.json` contains the full 500-question per-question ranked session lists across four configurations: (1) deterministic `Random` sessions (`seed = 42 + idx`), (2) `mDNA Helix Only` (`limit = 40`), (3) `Chørd Amalgam Only` (`limit = 40`), and (4) the fused `Mindgut Dual-Intake` engine (`mDNA Helix` + `Chørd Amalgam`):

| Retrieval Engine | Any-Gold R@5 | All-Gold R@5 | Any-Gold R@10 | All-Gold R@10 | **Any-Gold R@14** | **All-Gold R@14** | **Any-Gold R@21** | **All-Gold R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Sessions (`seed=42+idx`)** | 17.87% (84) | 4.47% (21) | 33.62% (158) | 9.36% (44) | 43.19% (203) | 12.98% (61) | 61.70% (290) | 25.53% (120) |
| **mDNA Helix Only (`limit=40`)** | **97.66% (459)** | **87.02% (409)** | 98.09% (461) | 92.55% (435) | **99.36% (467)** | 93.83% (441) | **99.57% (468)** | 95.53% (449) |
| **Chørd Amalgam Only (`limit=40`)** | 95.32% (448) | 85.32% (401) | **98.51% (463)** | 92.55% (435) | **99.36% (467)** | 94.68% (445) | 99.36% (467) | 95.96% (451) |
| **Mindgut Dual-Intake (Helix + Amalgam)** | 96.81% (455) | 86.60% (407) | 98.30% (462) | **93.62% (440)** | 99.15% (466) | **94.89% (446)** | **99.57% (468)** | **96.60% (454)** |

### B. Track 2: Native 4-Strand Mode (`~2,400 Tokens`) & 1.5M-Token Multi-Session vs. Standard `BM25`

Stuffing 14 full sessions (~35,000–43,775 tokens) into a frontier reader acts as a massive context shock absorber that can mask turn-level retrieval precision. To test Mindgut's surgical exchange localization directly against standard `BM25` (`k1=1.5, b=0.75`) without the 14-session buffer, `ablations/lme_s_native_4strand_mindgut_vs_bm25.json` feeds `gpt-4o-2024-08-06` **only the Top-4 retrieved exchange windows (`p-2, p, p+2`, ~2,400 tokens total)**:
* **Multi-Session Synthesis (`multi-session`, Native 4-Strand QA):** **Mindgut** achieves **`33.93%`** vs. `BM25`'s **`17.86%`** (**`+16.07 percentage points`**, nearly `2×` accuracy).
* **Implicit User Preference (`single-session-preference`, Native 4-Strand QA):** **Mindgut** achieves **`50.00%`** vs. `BM25`'s **`36.67%`** (**`+13.33 percentage points`**).
* **1.5M-Token Multi-Session All-Gold Recall (`LongMemEval_M`, `N = 121`):** Finding *every* required evidence session across 500 sessions, **Mindgut Dual-Intake** reaches **`74.38%` (`90/121`)** vs. `BM25`'s **`55.37%` (`67/121`)** (**`+19.01 percentage points`**).

---

## 6. Comparison Against Primary-Source Published `LongMemEval` Baselines

| System / Architecture | Reader Model | Ingest LLMs? | Vector / Graph DB? | `S` Overall (`/500`) | `S` 6-Cat Mean | `M` Overall / 6-Cat (`1.5M`) | Primary Source / Citation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mindgut Dual-Intake** | `claude-fable-5-2` | **No ($0)** | **No** | **96.80% (484)** | **97.79%** | N/A | **This work (verified in package)** |
| **Mastra Observational Memory** | `gpt-5-mini` | Yes | No (Log) | 94.87% | N/A |: | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **Mindgut Dual-Intake** | `gpt-6-astra` | **No ($0)** | **No** | **94.60% (473)** | **96.44%** | **84.40% / 85.69%** | **This work (verified in package)** |
| **Mindgut Dual-Intake** | `gemini-4-argon` | **No ($0)** | **No** | **94.00% (470)** | **95.98%** | N/A | **This work (verified in package)** |
| **Mastra OM (`gemini-3-pro-preview`)** | `gemini-3-pro-preview` | Yes | No (Log) | 93.27% | N/A |: | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **Mindgut Dual-Intake** | `gemini-4-hydrogen` | **No ($0)** | **No** | **92.40% (462)** | **94.45%** | **83.40% / 84.05%** | **This work (verified in package)** |
| **Mindgut Dual-Intake** | `claude-sonnet-4-6` | **No ($0)** | **No** | **91.80% (459)** | **92.88%** | N/A | **This work (verified in package)** |
| **Hindsight (`v0.4.19`)** | `gemini-3-pro-preview` | Yes | Yes | 91.40% | N/A |: | Latimer et al., `arXiv:2512.12818` (Dec 2025) |
| **Mindgut Dual-Intake** | `gpt-5-mini` | **No ($0)** | **No** | **89.40% (447)** | **91.62%** | N/A | **This work (verified in package)** |
| **EmergenceMem (Internal)** | `gpt-4o` | Yes | Yes | 86.00% | N/A |: | Emergence AI blog (`emergence.ai/blog`, 2025) |
| **Mastra OM (`gpt-4o`)** | `gpt-4o` | Yes | No (Log) | 84.23% | N/A |: | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **EmergenceMem (Simple)** | `gpt-4o` | No | Yes | 82.40% | N/A |: | Emergence AI blog (`emergence.ai/blog`, 2025) |
| **Mindgut (Matched `gpt-4o`)** | `gpt-4o-2024-08-06` | **No ($0)** | **No** | **80.40% (402)** | **80.21%** | **71.00% / 70.91%** | **This work (verified in package)** |
| **Mastra RAG Baseline (`topK-20`)** | `gpt-4o` | No | Yes (RAG) | 80.05% | N/A |: | Mastra research (`mastra.ai/research/observational-memory`, Feb 2026) |
| **Zep (Temporal Knowledge Graph)** | `gpt-4o` | Yes | Yes (Graph) | 71.20% | N/A |: | Rasmussen et al., `arXiv:2501.13956` (Jan 2025) |
| **Full-Context `gpt-4o` (Direct / CoN)** | `gpt-4o` | No | No | 60.6%–64.0% | N/A | Exceeds 128K | Wu et al., ICLR 2025 (`arXiv:2410.10813`, Fig. 3(b)) |

*Reader-Matched vs. Frontier-Reader Analysis:*
* **Matched Smaller/Older Readers (`gpt-5-mini` and `gpt-4o`):** When evaluated with `gpt-5-mini` or `gpt-4o-2024-08-06`, Mindgut (`89.40%` on `gpt-5-mini`; `80.40%` on `gpt-4o`) trails systems that execute LLM observation/fact-extraction pipelines during ingestion (`Mastra OM` `94.87%` on `gpt-5-mini` and `84.23%` on `gpt-4o`; `EmergenceMem Internal` `86.00%` on `gpt-4o`) by `3.8–5.6` percentage points, because write-time LLM summarization pre-distills multi-session facts before the smaller reader sees the context. Among systems that do *not* call LLMs at write time, Mindgut on `gpt-4o` (`80.40%`) exceeds `Mastra RAG topK-20` (`80.05%`) without requiring vector embeddings.
* **Frontier Readers (`claude-fable-5-2`, `gpt-6-astra`, `gemini-4-argon`):** Because Mindgut's zero-LLM Dual-Intake engine retrieves verbatim, un-summarized dialogue sessions (`99.36%` Any-Gold and `95.11%` All-Gold R@14 on `LongMemEval_S`), stronger reasoning readers can synthesize directly across raw turns without lossy write-time compression, reaching **`94.00%` (`470/500`, `95.98%` 6-category mean)** with `gemini-4-argon`, **`94.60%` (`473/500`, `96.44%` 6-category mean)** with `gpt-6-astra`, and **`96.80%` (`484/500`, `97.79%` 6-category mean; `99.33%` on questions where all gold sessions are in context)** with `claude-fable-5-2`.

---

## 7. Cryptographic Verification (`verify_longmemeval.py`)

Any researcher can verify all retrieval metrics, all 32 cells of the Table 5 retrieval ablation, all 5,000 reconstructed reader prompts and `prompt_sha256` digests, and all 5,000 official QA judge evaluations (`5,000/5,000` verbatim `judge_raw` strings) in under 15 seconds using only the Python 3 standard library:

```bash
# 1. Run all 4 deterministic checks out-of-the-box (0 external downloads, 0 API keys):
python3 verify_longmemeval.py

# 2. Optional: Cross-verify against raw HuggingFace JSONs (277 MB S + 2.74 GB M):
python3 verify_longmemeval.py --data-dir /path/to/longmemeval_data

# 3. Optional: Launch the standalone local browser inspector for all 1,000 questions & 5,000 prompts:
python3 live_arena.py --port 8090
```
