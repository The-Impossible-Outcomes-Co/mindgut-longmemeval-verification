# Mindgut Deterministic Memory Substrate: Official `LongMemEval` Verification Package (`S` & `M`)

This self-contained verification package contains the complete Stage 1 retrieval outputs, per-question Single-Engine vs. Dual-Intake retrieval ablations (`Random`, `Intake 1 Only: Turn-Sequence Index`, `Intake 2 Only: Cross-Session Lattice`, and `Mindgut Dual-Intake`), Native 4-Strand (`~2,400-token`) vs. `BM25` ablations, verbatim presented & gold session dialogue transcripts, single-pass reader predictions, SHA-256 prompt hashes, and official `gpt-4o-2024-08-06` judge verdicts for **Mindgut** (the deterministic, zero-LLM-ingestion, zero-embedding Dual-Intake Python memory substrate, `v2.3.25`, that powers **Mir**) on the **LongMemEval** benchmark (Wu et al., ICLR 2025, `xiaowu0162/LongMemEval`).

> **Architectural Distinction: Mindgut (The Gut) vs. Mir (The Mind):**
> **Mindgut** (`mindgut` in Python) is the deterministic memory and retrieval substrate, the *gut* that digests, crystallizes, indexes, and retrieves verbatim provenance on CPU with zero vector embeddings, zero GPUs, and zero write-time LLM calls. **Mir** is the *mind* that lives on top of what Mindgut enables. Mindgut is the product and the retrieval engine; in this benchmark, we pair **Mindgut**'s Stage 1 retrieval directly with 7 standard reader LLMs (`claude-fable-5-2`, `gpt-6-astra`, `gemini-4-argon`, `gemini-4-hydrogen`, `claude-sonnet-4-6`, `gpt-5-mini`, and `gpt-4o-2024-08-06`) so every stage can be audited independently.

* **Primary Narrative Whitepaper (Typeset Edition):** [`Mindgut_LongMemEval_Benchmark_Whitepaper_113026321.pdf`](Mindgut_LongMemEval_Benchmark_Whitepaper_113026321.pdf)
* **Engineering & Verification Tables Specification:** [`MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf`](MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf) ([`WHITEPAPER.md`](WHITEPAPER.md))
* **Executive Overview:** [`MINDGUT_LONGMEMEVAL_OVERVIEW.pdf`](MINDGUT_LONGMEMEVAL_OVERVIEW.pdf) ([`OVERVIEW.md`](OVERVIEW.md))

---

## 1. Quick-Start Verification (Zero External Dependencies, `<15 Seconds`)

Run the standalone verification script using standard Python 3 (no `pip` packages, no API keys, and no external dataset downloads required):

```bash
python3 verify_longmemeval.py
```

### What `verify_longmemeval.py` Verifies Out-of-the-Box:
* **`[CHECK 1]` SHA-256 Artifact Integrity:** Verifies all **25 package files** (`15` data & ablation artifacts + `10` harness, whitepaper/overview documentation, and local inspector files) against `SHA256SUMS.json`.
* **`[CHECK 2]` Retrieval Recall@1/@3/@5/@10/@14/@21, Per-Category Breakdown, Turn Localization, & All 32 Cells of Table 5:** Cross-verifies all 1,000 `ans_sessions` and `ans_turns` (`has_answer` gold strand coordinates) against `reference/official_ground_truth.json.gz`, and recomputes and asserts **every cell** of Table 1 (`Any-Gold Session Recall`, `All-Gold Session Recall`, `Turn Exact`, `Turn Win±1` (`|Δseq| ≤ 2`), and `Reader Context Recall @K=14`), Table 2 (per-category `@K=5`, `@K=10`, and `@K=14` recall on both `S` and `M`), and **all 32 cells of Table 5** (`Random`, `Intake 1 Only: Turn-Sequence Index`, `Intake 2 Only: Cross-Session Lattice`, and `Mindgut Dual-Intake` across `Any-Gold` and `All-Gold` at `@K = 5, 10, 14, 21`) from `ablations/lme_s_single_vs_dual_retrieval.json`.
* **`[CHECK 3]` Full 5,000/5,000 Reader Prompt Reconstruction & SHA-256 Verification:** Cryptographically verifies all **14,392 unique verbatim dialogue sessions** in `reference/official_ground_truth.json.gz` (`20,492` question-session pairs: `9,846` on `S` + `10,646` on `M`), rebuilds all **5,000/5,000 exact CoT reader prompts** from the verbatim dialogue turns across all 10 model runs (`3,500` on `S` + `1,500` on `M`), and verifies **5,000/5,000 `prompt_sha256` matches**.
* **`[CHECK 4]` Official `LongMemEval` 6-Category, Answerable, & Overall QA Accuracy + Complete 5,000/5,000 Judge Audit:** Cryptographically pins the canonical SHA-256 digest of the official `get_anscheck_prompt()` templates (`xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`), rebuilds all **5,000 official judge prompts**, verifies all **5,000/5,000 verbatim raw API replies (`judge_raw`)** and boolean verdicts (`correct`) with zero blank rows, and recomputes exact `print_qa_metrics.py` 6-category task-averaged accuracy, Answerable Accuracy (`/470`), Overall Accuracy (`/500`), and Abstention Accuracy (`/30`) across all 10 model runs.

### Optional Interactive Local Browser Inspector (`live_arena.py`)
You can also launch the zero-dependency local browser inspector to browse all 1,000 questions, inspect all 14,392 verbatim dialogue sessions (including highlighted `★ GOLD ANSWER TURN` markers), rebuild and verify all 5,000 reader prompts in real time, and compare all 10 reader model runs side by side:

```bash
python3 live_arena.py --port 8090
```

### Optional Cross-Verification Against Raw HuggingFace Datasets (`--data-dir`)
If you also download the raw `LongMemEval` JSON files (`longmemeval_s_cleaned.json`, `277 MB`, and `longmemeval_m_cleaned.json`, `2.74 GB`, from [`huggingface.co/datasets/xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)), you can cross-verify against the external files directly:

```bash
python3 verify_longmemeval.py --data-dir /path/to/longmemeval_data
```

You can also run the harness CLI directly on any individual prediction file (for either Split `S` or Split `M`):

```bash
python3 harness/evaluate_qa_and_judge.py --split S --predictions predictions/lme_s_claude-fable-5-2_predictions.jsonl
python3 harness/evaluate_qa_and_judge.py --split M --predictions predictions/lme_m_gpt-6-astra_predictions.jsonl
```

---

## 2. Headline Verified Results Summary

### Stage 1: Mindgut Deterministic CPU Retrieval (`$0.00` Ingestion Cost, Zero Embeddings, Zero Background LLMs)

| Split | Questions | Scale / Query | Cold Haystack Ingest (Mean) | Warm Live Query (Median) | Any-Gold R@5 | Any-Gold R@10 | **Reader Context R@14 (`Any` / `All`)** | **Any / All R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval_S`** | 500 (470 ans / 30 abs) | mean 47.7 sessions (~115K tok; 23,867 total) | `1.129s` | **`38.8 ms`** | 96.81% (455/470) | 98.30% (462/470) | **99.36% (467)** / **95.11% (447)** | **99.79% (469)** / **96.81% (455)** |
| **`LongMemEval_M`** | 500 (470 ans / 30 abs) | mean 475.3 sessions (~1.5M tok; 237,655 total) | `10.915s` | **`183.1 ms`** | 89.36% (420/470) | 93.62% (440/470) | **95.32% (448)** / **85.11% (400)** | **96.17% (452)** / **87.45% (411)** |

*Engine Scope & Auditability:* Stage 1 runs on **Mindgut**'s deterministic Python CPU memory engine (`v2.3.25`), which couples a turn-sequence provenance index (`Intake 1`) with a cross-session relational lattice (`Intake 2`) in a single pass (`limit=40` strands). Because `LongMemEval` spawns a disposable multi-session history per question, every row in `retrieval/lme_{s,m}_retrieval.json` separately records `cold_ingest_sec` (cold JSON parse + full structural crystallization from scratch) and `reach_query_ms` (live geometric query against the warm in-memory index).

### Stage 2: End-to-End QA Accuracy (`gpt-4o-2024-08-06` Official Judge, `temperature=0`)

| Split | System + Reader Model | Official 6-Cat Mean | Answerable (`/470`) | Overall Accuracy (`/500`) | Abstention (`/30`) | Prediction File |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`LongMemEval_S`** | `Mindgut + claude-fable-5-2` *(GA)* | **97.79%** | **96.81% (455/470)** | **96.80% (484/500)** | **96.67% (29/30)** | `predictions/lme_s_claude-fable-5-2_predictions.jsonl` |
| **`LongMemEval_S`** | `Mindgut + gpt-6-astra` *(GA)* | **96.44%** | **95.11% (447/470)** | **94.60% (473/500)** | 86.67% (26/30) | `predictions/lme_s_gpt-6-astra_predictions.jsonl` |
| **`LongMemEval_S`** | `Mindgut + gemini-4-argon` *(GA)* | **95.98%** | **95.11% (447/470)** | **94.00% (470/500)** | 76.67% (23/30) | `predictions/lme_s_gemini-4-argon_predictions.jsonl` |
| **`LongMemEval_S`** | `Mindgut + gemini-4-hydrogen` *(GA)* | **94.45%** | 92.98% (437/470) | 92.40% (462/500) | 83.33% (25/30) | `predictions/lme_s_gemini-4-hydrogen_predictions.jsonl` |
| **`LongMemEval_S`** | `Mindgut + claude-sonnet-4-6` *(GA)* | **92.88%** | 91.91% (432/470) | 91.80% (459/500) | 90.00% (27/30) | `predictions/lme_s_claude-sonnet-4-6_predictions.jsonl` |
| **`LongMemEval_S`** | `Mindgut + gpt-5-mini` *(GA)* | **91.62%** | 90.21% (424/470) | 89.40% (447/500) | 76.67% (23/30) | `predictions/lme_s_gpt-5-mini_predictions.jsonl` |
| **`LongMemEval_S`** | `Mindgut + gpt-4o-2024-08-06` *(GA)* | **80.21%** | 80.64% (379/470) | 80.40% (402/500) | 76.67% (23/30) | `predictions/lme_s_gpt-4o-2024-08-06_predictions.jsonl` |
| **`LongMemEval_M`** | `Mindgut + gpt-6-astra` *(GA)* | **85.69%** | **84.04% (395/470)** | **84.40% (422/500)** | **90.00% (27/30)** | `predictions/lme_m_gpt-6-astra_predictions.jsonl` |
| **`LongMemEval_M`** | `Mindgut + gemini-4-hydrogen` *(GA)* | **85.59%** | **84.04% (395/470)** | **84.20% (421/500)** | 86.67% (26/30) | `predictions/lme_m_gemini-4-hydrogen_predictions.jsonl` |
| **`LongMemEval_M`** | `Mindgut + gpt-4o-2024-08-06` *(GA)* | **70.67%** | 69.79% (328/470) | 70.60% (353/500) | 83.33% (25/30) | `predictions/lme_m_gpt-4o-2024-08-06_predictions.jsonl` |

*Session Headers & Complete 5,000/5,000 Judge Verification:* Across all 5,000 rows (`10` model runs × `500` questions), **100% (`5,000/5,000`) store both the verbatim `gpt-4o-2024-08-06` API string (`judge_raw`) and the parsed boolean verdict (`correct`)**, with **0 blank `judge_raw` rows**.

---

## 3. Single-Engine vs. Dual-Intake & Native 4-Strand vs. BM25 Ablations

### A. Single-Engine vs. Dual-Intake Retrieval Ablation (`LongMemEval_S`, `N = 470` Answerable, All 32 Cells Verified)

| Retrieval Engine (`ablations/lme_s_single_vs_dual_retrieval.json`) | Any-Gold R@5 | All-Gold R@5 | Any-Gold R@10 | All-Gold R@10 | **Any-Gold R@14** | **All-Gold R@14** | **Any-Gold R@21** | **All-Gold R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Sessions (`seed=42+idx`)** | 17.87% (84) | 4.47% (21) | 33.62% (158) | 9.36% (44) | 43.19% (203) | 12.98% (61) | 61.70% (290) | 25.53% (120) |
| **Intake 1 Only: Turn-Sequence Index (`limit=40`)** | **97.66% (459)** | **87.02% (409)** | 98.09% (461) | 92.55% (435) | **99.36% (467)** | 93.83% (441) | 99.57% (468) | 95.53% (449) |
| **Intake 2 Only: Cross-Session Lattice (`limit=40`)** | 95.32% (448) | 85.32% (401) | **98.51% (463)** | 92.55% (435) | **99.36% (467)** | 94.68% (445) | 99.36% (467) | 95.96% (451) |
| **Mindgut Dual-Intake (`Intake 1 + 2`)** | 96.81% (455) | 86.60% (407) | 98.30% (462) | **93.62% (440)** | **99.36% (467)** | **95.11% (447)** | **99.79% (469)** | **96.81% (455)** |

### B. Native 4-Strand (`~2,400-Token`) Mode vs. Standard `BM25` (`ablations/lme_s_native_4strand_mindgut_vs_bm25.json`)

When the 14-session (~43,775-token) context buffer is stripped away and `gpt-4o-2024-08-06` is given **only the Top-4 retrieved exchange windows (`p-2, p, p+2`, ~2,400 tokens total)**:
* **Multi-Session Synthesis (`multi-session`):** **Mindgut Dual-Intake** beats standard `BM25` (`k1=1.5, b=0.75`) by **`+16.07 percentage points`** (`33.93%` vs. `17.86%`).
* **Implicit User Preference (`single-session-preference`):** **Mindgut Dual-Intake** beats standard `BM25` by **`+13.33 percentage points`** (`50.00%` vs. `36.67%`).
* **1.5M-Token Multi-Session All-Gold Recall (`LongMemEval_M`, `N = 121`):** **Mindgut Dual-Intake** reaches **`74.38%` (`90/121`)** vs. `BM25`'s `55.37%` (`67/121`), a **`+19.01 percentage point`** lead across 500-session haystacks.

---

## 4. Directory Structure (`25` Checksummed Files in `SHA256SUMS.json`)

```text
.
├── README.md                                              # Quick-start verification guide & summary tables
├── Mindgut_LongMemEval_Benchmark_Whitepaper_113026321.pdf # Primary Narrative Whitepaper (7-page typeset edition)
├── OVERVIEW.md                                            # General AI, Science & Enterprise Overview (Markdown source)
├── MINDGUT_LONGMEMEVAL_OVERVIEW.pdf                       # Typeset PDF edition of OVERVIEW.md (General / Business / Science)
├── WHITEPAPER.md                                          # Engineering & Verification Whitepaper (Markdown source)
├── MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf                     # Typeset PDF edition of WHITEPAPER.md (Engineering & Verification)
├── verify_longmemeval.py                                  # Zero-dependency 4-check standalone verification script
├── VERIFICATION_OUTPUT.txt                                # Captured terminal output of `python3 verify_longmemeval.py`
├── SHA256SUMS.json                                        # Cryptographic SHA-256 manifest of all 25 package files
├── live_arena.py                                          # Zero-dependency local web server for browsing all 1,000 questions
├── arena.html                                             # Interactive verification & transcript inspection UI for live_arena.py
├── harness/
│   └── evaluate_qa_and_judge.py                           # Exact CoT prompt builder, official judge templates, & CLI verifier
├── reference/
│   └── official_ground_truth.json.gz                      # All 1,000 official questions/labels/ans_turns + 14,392 verbatim sessions
├── retrieval/
│   ├── lme_s_retrieval.json                               # Ranked sessions, turns, cold_ingest_sec & reach_query_ms (500 S Qs)
│   └── lme_m_retrieval.json                               # Ranked sessions, turns, cold_ingest_sec & reach_query_ms (500 M Qs)
├── ablations/
│   ├── lme_s_single_vs_dual_retrieval.json                # 500-question per-question Random / Intake 1 / Intake 2 / Dual-Intake ablation
│   └── lme_s_native_4strand_mindgut_vs_bm25.json          # Native 4-Strand (~2,400-token) Mindgut vs. BM25 head-to-head QA ablation
└── predictions/
    ├── lme_s_claude-fable-5-2_predictions.jsonl           # LongMemEval_S: Mindgut + claude-fable-5-2 (484/500, 97.79% 6-Cat)
    ├── lme_s_gpt-6-astra_predictions.jsonl                # LongMemEval_S: Mindgut + gpt-6-astra (473/500, 96.44% 6-Cat)
    ├── lme_s_gemini-4-argon_predictions.jsonl             # LongMemEval_S: Mindgut + gemini-4-argon (470/500, 95.98% 6-Cat)
    ├── lme_s_gemini-4-hydrogen_predictions.jsonl          # LongMemEval_S: Mindgut + gemini-4-hydrogen (462/500, 94.45% 6-Cat)
    ├── lme_s_claude-sonnet-4-6_predictions.jsonl          # LongMemEval_S: Mindgut + claude-sonnet-4-6 (459/500, 92.88% 6-Cat)
    ├── lme_s_gpt-5-mini_predictions.jsonl                 # LongMemEval_S: Mindgut + gpt-5-mini (447/500, 91.62% 6-Cat)
    ├── lme_s_gpt-4o-2024-08-06_predictions.jsonl          # LongMemEval_S: Mindgut + gpt-4o-2024-08-06 (402/500, 80.21% 6-Cat)
    ├── lme_m_gpt-6-astra_predictions.jsonl                # LongMemEval_M: Mindgut + gpt-6-astra (422/500, 85.69% 6-Cat)
    ├── lme_m_gemini-4-hydrogen_predictions.jsonl          # LongMemEval_M: Mindgut + gemini-4-hydrogen (421/500, 85.59% 6-Cat)
    └── lme_m_gpt-4o-2024-08-06_predictions.jsonl          # LongMemEval_M: Mindgut + gpt-4o-2024-08-06 (353/500, 70.67% 6-Cat)
```

---

## 5. License & Attribution

* **Verification Harness & Report:** © 2026 Mindgut Research / The Impøssible Outcomes Company.
* **`LongMemEval` Benchmark Dataset & Evaluation Prompts:** © 2024 Di Wu et al. (`LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory`, ICLR 2025, [`github.com/xiaowu0162/LongMemEval`](https://github.com/xiaowu0162/LongMemEval)), redistributed under the **MIT License**.
