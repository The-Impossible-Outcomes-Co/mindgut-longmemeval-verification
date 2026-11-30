# Mindgut Deterministic Memory Engine — Official `LongMemEval` Verification Package (`S` & `M`)

This self-contained verification package contains the complete Stage 1 retrieval outputs, per-question Single-Engine vs. Dual-Intake retrieval ablations (`Random`, `mDNA Helix Only`, `Chørd Amalgam Only`, and `Mindgut Dual-Intake`), verbatim presented & gold session dialogue transcripts, single-pass reader predictions, SHA-256 prompt hashes, and official `gpt-4o-2024-08-06` judge verdicts for **Mir** (Mindgut's deterministic, zero-LLM-ingestion, zero-embedding Dual-Intake memory engine, `v2.3.24`) on the **LongMemEval** benchmark (Wu et al., ICLR 2025, `xiaowu0162/LongMemEval`).

---

## 1. Quick-Start Verification (Zero External Dependencies, `<15 Seconds`)

Run the standalone verification script using standard Python 3 (no `pip` packages, no API keys, and no external dataset downloads required):

```bash
python3 verify_longmemeval.py
```

### What `verify_longmemeval.py` Verifies Out-of-the-Box:
* **`[CHECK 1]` SHA-256 Artifact Integrity:** Verifies all **23 package files** (`14` data & ablation artifacts + `9` harness, whitepaper/overview documentation, and local inspector files) against `SHA256SUMS.json`.
* **`[CHECK 2]` Retrieval Recall@1/@3/@5/@10/@14/@21, Per-Category Breakdown, Turn Localization, & All 32 Cells of Table 5:** Cross-verifies all 1,000 `ans_sessions` and `ans_turns` (`has_answer` gold strand coordinates) against `reference/official_ground_truth.json.gz`, and recomputes and asserts **every cell** of Table 1 (`Any-Gold Session Recall`, `All-Gold Session Recall`, `Turn Exact`, `Turn Win±1` (`|Δseq| ≤ 2`), and `Reader Context Recall @K=14`), Table 2 (per-category `@K=5`, `@K=10`, and `@K=14` recall on both `S` and `M`), and **all 32 cells of Table 5** (`Random`, `mDNA Helix Only`, `Chørd Amalgam Only`, and `Mindgut Dual-Intake` across `Any-Gold` and `All-Gold` at `@K = 5, 10, 14, 21`) from `ablations/lme_s_single_vs_dual_retrieval.json`.
* **`[CHECK 3]` Full 5,000/5,000 Reader Prompt Reconstruction & SHA-256 Verification:** Cryptographically verifies all **14,365 unique verbatim dialogue sessions** in `reference/official_ground_truth.json.gz` (`20,444` question-session pairs: `9,844` on `S` + `10,600` on `M`), rebuilds all **5,000/5,000 exact CoT reader prompts** from the verbatim dialogue turns across all 10 model runs (`3,500` on `S` + `1,500` on `M`), and verifies **5,000/5,000 `prompt_sha256` matches**.
* **`[CHECK 4]` Official `LongMemEval` 6-Category, Answerable, & Overall QA Accuracy + Judge Audit:** Cryptographically pins the canonical SHA-256 digest of the official `get_anscheck_prompt()` templates (`xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`), rebuilds all **5,000 official judge prompts**, verifies the `3,885` verbatim raw API replies (`judge_raw`) and `1,115` boolean-recorded verdicts (`correct`), and recomputes exact `print_qa_metrics.py` 6-category task-averaged accuracy, Answerable Accuracy (`/470`), Overall Accuracy (`/500`), and Abstention Accuracy (`/30`) across all 10 model runs.

### Optional Interactive Local Browser Inspector (`live_arena.py`)
You can also launch the zero-dependency local browser inspector to browse all 1,000 questions, inspect all 14,365 verbatim dialogue sessions (including highlighted `★ GOLD ANSWER TURN` markers), rebuild and verify all 5,000 reader prompts in real time, and compare all 10 reader model runs side by side:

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

### Stage 1: Deterministic CPU Retrieval (`$0.00` Ingestion Cost, Zero Embeddings, Zero Background LLMs)

| Split | Questions | Scale / Query | Wall Time (12 CPU Workers) | Mean Worker Latency | Any-Gold R@5 | Any-Gold R@10 | **Reader Context R@14 (`Any` / `All`)** | **Any / All R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval_S`** | 500 (470 ans / 30 abs) | mean 47.7 sessions (~115K tok; 23,867 total) | **61.85s** (`0.124s/Q`) | `1.222s` | 96.81% (455/470) | 98.30% (462/470) | **99.15% (466)** / **94.89% (446)** | **99.57% (468)** / **96.60% (454)** |
| **`LongMemEval_M`** | 500 (470 ans / 30 abs) | mean 475.3 sessions (~1.5M tok; 237,655 total) | **503.47s** (`1.007s/Q`) | `11.962s` | 88.51% (416/470) | 91.91% (432/470) | **92.98% (437)** / **82.98% (390)** | **95.32% (448)** / **86.60% (407)** |

*Engine Scope & Auditability:* Stage 1 runs on Mindgut's proprietary deterministic CPU engine (`v2.3.24`), which couples `mDNA Helix` turn-level indexing with the `Chørd Amalgam` cross-session relational lattice in a single pass (`limit=40` strands). `verify_longmemeval.py` audits the complete exported Stage 1 session and turn rankings (`retrieval/lme_{s,m}_retrieval.json` and `ablations/lme_s_single_vs_dual_retrieval.json`) against `reference/official_ground_truth.json.gz`.

### Stage 2: End-to-End QA Accuracy (`gpt-4o-2024-08-06` Official Judge, `temperature=0`)

| Split | Reader Model | Official 6-Cat Mean | Answerable (`/470`) | Overall Accuracy (`/500`) | Abstention (`/30`) | Prediction File |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`LongMemEval_S`** | `Mir (claude-fable-5-2)` *(GA)* | **97.24%** | **96.60% (454/470)** | **96.60% (483/500)** | **96.67% (29/30)** | `predictions/lme_s_claude-fable-5-2_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (gpt-6-astra)` *(GA)* | **95.88%** | **94.89% (446/470)** | **94.40% (472/500)** | 86.67% (26/30) | `predictions/lme_s_gpt-6-astra_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (gemini-4-argon)` *(GA)* | **95.42%** | **94.89% (446/470)** | **93.80% (469/500)** | 76.67% (23/30) | `predictions/lme_s_gemini-4-argon_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (gemini-4-hydrogen)` *(GA)* | **93.90%** | 92.77% (436/470) | 92.20% (461/500) | 83.33% (25/30) | `predictions/lme_s_gemini-4-hydrogen_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (claude-sonnet-4-6)` *(GA)* | **92.66%** | 91.91% (432/470) | 91.60% (458/500) | 86.67% (26/30) | `predictions/lme_s_claude-sonnet-4-6_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (gpt-5-mini)` *(GA)* | **91.62%** | 90.21% (424/470) | 89.40% (447/500) | 76.67% (23/30) | `predictions/lme_s_gpt-5-mini_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (gpt-4o-2024-08-06)` *(GA)* | **79.65%** | 80.43% (378/470) | 80.20% (401/500) | 76.67% (23/30) | `predictions/lme_s_gpt-4o-2024-08-06_predictions.jsonl` |
| **`LongMemEval_M`** | `Mir (gpt-6-astra)` *(GA)* | **81.56%** | **82.34% (387/470)** | **82.80% (414/500)** | **90.00% (27/30)** | `predictions/lme_m_gpt-6-astra_predictions.jsonl` |
| **`LongMemEval_M`** | `Mir (gemini-4-hydrogen)` *(GA)* | **79.49%** | 81.49% (383/470) | 81.80% (409/500) | 86.67% (26/30) | `predictions/lme_m_gemini-4-hydrogen_predictions.jsonl` |
| **`LongMemEval_M`** | `Mir (gpt-4o-2024-08-06)` *(GA)* | **69.25%** | 69.36% (326/470) | 70.40% (352/500) | 86.67% (26/30) | `predictions/lme_m_gpt-4o-2024-08-06_predictions.jsonl` |

*Session Headers & Judge Recording Notes:* All 7 `LongMemEval_S` runs and `LongMemEval_M (gpt-6-astra)` use standard chronological session headers (`### Session {i}:`, `include_rank_header=False`); `LongMemEval_M (gemini-4-hydrogen)` and `LongMemEval_M (gpt-4o-2024-08-06)` include retrieval rank annotations (`### Session {i} (Retrieval Rank #{r}):`, `include_rank_header=True`). Across all 5,000 rows, `3,885` store both the verbatim `gpt-4o-2024-08-06` API string (`judge_raw`) and the parsed boolean verdict (`correct`), while `1,115` rows (`398` in `lme_s_gemini-4-hydrogen`, `398` in `lme_s_claude-sonnet-4-6`, and `319` in `lme_m_gemini-4-hydrogen`) persisted the parsed boolean verdict (`correct`) without saving the raw string, so `judge_raw` is left blank (`""`) on those rows.

---

## 3. Single-Engine vs. Dual-Intake Retrieval Ablation (`LongMemEval_S`, `N = 470` Answerable, All 32 Cells Verified)

| Retrieval Engine (`ablations/lme_s_single_vs_dual_retrieval.json`) | Any-Gold R@5 | All-Gold R@5 | Any-Gold R@10 | All-Gold R@10 | **Any-Gold R@14** | **All-Gold R@14** | **Any-Gold R@21** | **All-Gold R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Sessions (`seed=42+idx`)** | 17.87% (84) | 4.47% (21) | 33.62% (158) | 9.36% (44) | 43.19% (203) | 12.98% (61) | 61.70% (290) | 25.53% (120) |
| **mDNA Helix Only (`limit=40`)** | **97.66% (459)** | **87.02% (409)** | 98.09% (461) | 92.55% (435) | **99.36% (467)** | 93.83% (441) | **99.57% (468)** | 95.53% (449) |
| **Chørd Amalgam Only (`limit=40`)** | 95.32% (448) | 85.32% (401) | **98.51% (463)** | 92.55% (435) | **99.36% (467)** | 94.68% (445) | 99.36% (467) | 95.96% (451) |
| **Mindgut Dual-Intake (Helix + Amalgam)** | 96.81% (455) | 86.60% (407) | 98.30% (462) | **93.62% (440)** | 99.15% (466) | **94.89% (446)** | **99.57% (468)** | **96.60% (454)** |

---

## 4. Directory Structure (`23` Checksummed Files in `SHA256SUMS.json`)

```text
.
├── README.md                                              # Quick-start verification guide & summary tables
├── OVERVIEW.md                                            # General AI, Science & Enterprise Overview (Markdown source)
├── MINDGUT_LONGMEMEVAL_OVERVIEW.pdf                       # Typeset PDF edition of OVERVIEW.md (General / Business / Science)
├── WHITEPAPER.md                                          # Engineering & Verification Whitepaper (Markdown source)
├── MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf                     # Typeset PDF edition of WHITEPAPER.md (Engineering & Verification)
├── verify_longmemeval.py                                  # Zero-dependency 4-check standalone verification script
├── VERIFICATION_OUTPUT.txt                                # Captured terminal output of `python3 verify_longmemeval.py`
├── SHA256SUMS.json                                        # Cryptographic SHA-256 manifest of all 23 package files
├── live_arena.py                                          # Zero-dependency local web server for browsing all 1,000 questions
├── arena.html                                             # Interactive verification & transcript inspection UI for live_arena.py
├── harness/
│   └── evaluate_qa_and_judge.py                           # Exact CoT prompt builder, official judge templates, & CLI verifier
├── reference/
│   └── official_ground_truth.json.gz                      # All 1,000 official questions/labels/ans_turns + 14,365 verbatim sessions
├── retrieval/
│   ├── lme_s_retrieval.json                               # Ranked sessions & turns for all 500 LongMemEval_S questions
│   └── lme_m_retrieval.json                               # Ranked sessions & turns for all 500 LongMemEval_M questions
├── ablations/
│   └── lme_s_single_vs_dual_retrieval.json                # 500-question per-question Random / Helix / Amalgam / Dual-Intake ablation
└── predictions/
    ├── lme_s_claude-fable-5-2_predictions.jsonl           # LongMemEval_S: Mir + claude-fable-5-2 (483/500, 97.24% 6-Cat)
    ├── lme_s_gpt-6-astra_predictions.jsonl                # LongMemEval_S: Mir + gpt-6-astra (472/500, 95.88% 6-Cat)
    ├── lme_s_gemini-4-argon_predictions.jsonl             # LongMemEval_S: Mir + gemini-4-argon (469/500, 95.42% 6-Cat)
    ├── lme_s_gemini-4-hydrogen_predictions.jsonl          # LongMemEval_S: Mir + gemini-4-hydrogen (461/500, 93.90% 6-Cat)
    ├── lme_s_claude-sonnet-4-6_predictions.jsonl          # LongMemEval_S: Mir + claude-sonnet-4-6 (458/500, 92.66% 6-Cat)
    ├── lme_s_gpt-5-mini_predictions.jsonl                 # LongMemEval_S: Mir + gpt-5-mini (447/500, 91.62% 6-Cat)
    ├── lme_s_gpt-4o-2024-08-06_predictions.jsonl          # LongMemEval_S: Mir + gpt-4o-2024-08-06 (401/500, 79.65% 6-Cat)
    ├── lme_m_gpt-6-astra_predictions.jsonl                # LongMemEval_M: Mir + gpt-6-astra (414/500, 81.56% 6-Cat)
    ├── lme_m_gemini-4-hydrogen_predictions.jsonl          # LongMemEval_M: Mir + gemini-4-hydrogen (409/500, 79.49% 6-Cat)
    └── lme_m_gpt-4o-2024-08-06_predictions.jsonl          # LongMemEval_M: Mir + gpt-4o-2024-08-06 (352/500, 69.25% 6-Cat)
```

---

## 5. License & Attribution

* **Verification Harness & Report:** © 2026 Mindgut Research.
* **`LongMemEval` Benchmark Dataset & Evaluation Prompts:** © 2024 Di Wu et al. (`LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory`, ICLR 2025, [`github.com/xiaowu0162/LongMemEval`](https://github.com/xiaowu0162/LongMemEval)), redistributed under the **MIT License**.
