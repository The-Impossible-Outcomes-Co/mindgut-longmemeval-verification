# Mindgut Deterministic Memory Engine — Official `LongMemEval` Verification Package (`S` & `M`)

This self-contained verification package contains the complete retrieval outputs, verbatim presented & gold session dialogue transcripts, single-pass reader predictions, SHA-256 prompt hashes, and official `gpt-4o-2024-08-06` judge verdicts for **Mir** (Mindgut's deterministic, zero-LLM-ingestion, zero-embedding algebraic memory engine) on the **LongMemEval** benchmark (Wu et al., ICLR 2025, `xiaowu0162/LongMemEval`).

---

## 1. Quick-Start Verification (Zero External Dependencies, `<15 Seconds`)

Run the standalone verification script using standard Python 3 (no `pip` packages, no API keys, and no external dataset downloads required):

```bash
python3 verify_longmemeval.py
```

### What `verify_longmemeval.py` Verifies Out-of-the-Box:
* **`[CHECK 1]` SHA-256 Artifact Integrity:** Verifies all **16 package files** (`9` primary data artifacts + `7` harness, documentation, and local inspector files) against `SHA256SUMS.json`.
* **`[CHECK 2]` Retrieval Recall@1/@3/@5/@10, Per-Category Breakdown, & Turn-Level Localization:** Cross-verifies all 1,000 `ans_sessions` and `ans_turns` (`has_answer` gold strand coordinates) against `reference/official_ground_truth.json.gz`, and recomputes and asserts every cell of Table 1 (`Any-Gold Session Recall`, `All-Gold Session Recall`, `Turn Exact`, `Turn Win±1` (`|Δseq| ≤ 2`), and `Reader Context Recall`) and Table 2 (per-category `@K=5` and `@K=10` recall) across all 470 answerable questions and 30 abstention questions on both `LongMemEval_S` and `LongMemEval_M`.
* **`[CHECK 3]` Full 3,000/3,000 Reader Prompt Reconstruction & Zero-Leakage Audit:** Cryptographically verifies all **10,196 unique verbatim dialogue sessions** in `reference/official_ground_truth.json.gz` (`13,758` question-session pairs: `6,670` on `S` + `7,088` on `M`, including all `126` unretrieved gold sessions across `S` and `M`, covering all `40,566` prediction-file session references), rebuilds all **3,000/3,000 exact CoT reader prompts** from the verbatim dialogue turns, verifies **3,000/3,000 `prompt_sha256` matches**, and confirms zero evaluation label leakage.
* **`[CHECK 4]` Official `LongMemEval` 6-Category & Overall QA Accuracy + Judge Prompt Audit:** Cryptographically pins the canonical SHA-256 digest of the official `get_anscheck_prompt()` templates (`xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`), rebuilds all **3,000 official judge prompts**, and verifies exact `print_qa_metrics.py` 6-category task-averaged accuracy, Overall Accuracy (`/500`), and Abstention Accuracy (`/30`) across all 6 model runs (Tables 3 & 4).

### Optional Interactive Local Browser Inspector (`live_arena.py`)
You can also launch the zero-dependency local browser inspector to browse all 1,000 questions, inspect all 10,196 verbatim dialogue sessions (including highlighted `★ GOLD ANSWER TURN` markers), rebuild and verify all 3,000 reader prompts in real time, and compare all 4 reader models side by side:

```bash
python3 live_arena.py --port 8090
```

### Optional Cross-Verification Against Raw HuggingFace Datasets (`--data-dir`)
If you also download the raw `LongMemEval` JSON files (`longmemeval_s_cleaned.json`, `277 MB`, and `longmemeval_m_cleaned.json`, `2.74 GB`, from [`huggingface.co/datasets/xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)), you can cross-verify against the external files directly (note: loading the `2.74 GB` `longmemeval_m_cleaned.json` via `json.load` requires ~6–8 GB available RAM):

```bash
python3 verify_longmemeval.py --data-dir /path/to/longmemeval_data
```

You can also run the harness CLI directly on any individual prediction file (for either Split `S` or Split `M`):

```bash
python3 harness/evaluate_qa_and_judge.py --split S --predictions predictions/lme_s_gemini-4-argon_predictions.jsonl
python3 harness/evaluate_qa_and_judge.py --split M --predictions predictions/lme_m_gemini-4-hydrogen_predictions.jsonl
```

---

## 2. Headline Verified Results Summary

### Stage 1: Deterministic CPU Retrieval (`$0.00` Ingestion Cost, Zero Embeddings, Zero Background LLMs)

| Split | Questions | Scale / Query | Wall Time (6 CPU Workers) | Mean Worker Latency | Any-Gold R@5 | Any-Gold R@10 | Context Recall (`Any` / `All`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval_S`** | 500 (470 ans / 30 abs) | mean 47.7 sessions (~115K tok; 23,867 total) | **25.2s** (`0.050s/Q`) | `0.283s` | 99.36% (467/470) | **99.79% (469/470)** | **100.00% (470)** / **97.45% (458)** |
| **`LongMemEval_M`** | 500 (470 ans / 30 abs) | mean 475.3 sessions (~1.5M tok; 237,655 total) | **213.5s** (`0.427s/Q`) | `2.551s` | 92.34% (434/470) | **95.96% (451/470)** | **97.45% (458)** / **86.17% (405)** |

### Stage 2: End-to-End QA Accuracy (`gpt-4o-2024-08-06` Official Judge, `temperature=0`)

| Split | Reader Model | Official 6-Cat Mean | Overall Accuracy (`/500`) | Abstention (`/30`) | Prediction File |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`LongMemEval_S`** | `Mir (gemini-4-argon)` *(GA)* | **97.86%** | **97.00% (485/500)** | 83.33% (25/30) | `predictions/lme_s_gemini-4-argon_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (gemini-4-hydrogen)` *(GA)* | **94.55%** | **94.00% (470/500)** | 93.33% (28/30) | `predictions/lme_s_gemini-4-hydrogen_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (claude-sonnet-4-6)` *(GA)* | **92.66%** | **91.60% (458/500)** | 86.67% (26/30) | `predictions/lme_s_claude-sonnet-4-6_predictions.jsonl` |
| **`LongMemEval_S`** | `Mir (gpt-4o-2024-08-06)` *(GA)* | **82.53%** | **80.40% (402/500)** | 73.33% (22/30) | `predictions/lme_s_gpt-4o-2024-08-06_predictions.jsonl` |
| **`LongMemEval_M`** | `Mir (gemini-4-hydrogen)` *(GA)* | **88.20%** | **86.00% (430/500)** | 90.00% (27/30) | `predictions/lme_m_gemini-4-hydrogen_predictions.jsonl` |
| **`LongMemEval_M`** | `Mir (gpt-4o-2024-08-06)` *(GA)* | **73.35%** | **72.20% (361/500)** | 80.00% (24/30) | `predictions/lme_m_gpt-4o-2024-08-06_predictions.jsonl` |

*Provider API Model IDs, Access Channel, & Run Dates (Nov 18–19, 2026):* `model="gemini-4-argon"` (GA since Oct 13, 2026) and `model="gemini-4-hydrogen"` (GA since Nov 12, 2026) accessed via standard Google Cloud Vertex AI (`v1beta1/projects/{project}/locations/global/interactions`, `thinking_level="low"`, single pass) under a standard commercial Google Cloud account (no private NDA or restricted early-access program); `model="claude-sonnet-4-6"` via Anthropic Messages API (`v1/messages`, `temperature=0.0`, single pass); `model="gpt-4o-2024-08-06"` via OpenAI Chat Completions API (`v1/chat/completions`, `temperature=0.0`, single pass).

---

## 3. Directory Structure (`16` Checksummed Files in `SHA256SUMS.json`)

```text
.
├── README.md                                              # Quick-start verification guide & summary tables
├── WHITEPAPER.md                                          # Full technical whitepaper (Markdown source)
├── MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf                     # Full typeset technical whitepaper (PDF, synced with WHITEPAPER.md)
├── verify_longmemeval.py                                  # Zero-dependency 4-check standalone verification script
├── VERIFICATION_OUTPUT.txt                                # Captured terminal output of `python3 verify_longmemeval.py`
├── SHA256SUMS.json                                        # Cryptographic SHA-256 manifest of all 16 package files
├── live_arena.py                                          # Zero-dependency local web server for browsing all 1,000 questions
├── arena.html                                             # Interactive verification & transcript inspection UI for live_arena.py
├── harness/
│   └── evaluate_qa_and_judge.py                           # Exact CoT prompt builder, official judge templates, & CLI verifier
├── reference/
│   └── official_ground_truth.json.gz                      # All 1,000 official questions/labels/ans_turns + 10,196 verbatim sessions
├── retrieval/
│   ├── lme_s_retrieval.json                               # Ranked sessions & turns for all 500 LongMemEval_S questions
│   └── lme_m_retrieval.json                               # Ranked sessions & turns for all 500 LongMemEval_M questions
└── predictions/
    ├── lme_s_gemini-4-argon_predictions.jsonl             # LongMemEval_S: Mir + gemini-4-argon (485/500, 97.86% 6-Cat)
    ├── lme_s_gemini-4-hydrogen_predictions.jsonl          # LongMemEval_S: Mir + gemini-4-hydrogen (470/500, 94.55% 6-Cat)
    ├── lme_s_claude-sonnet-4-6_predictions.jsonl          # LongMemEval_S: Mir + claude-sonnet-4-6 (458/500, 92.66% 6-Cat)
    ├── lme_s_gpt-4o-2024-08-06_predictions.jsonl          # LongMemEval_S: Mir + gpt-4o-2024-08-06 (402/500, 82.53% 6-Cat)
    ├── lme_m_gemini-4-hydrogen_predictions.jsonl          # LongMemEval_M: Mir + gemini-4-hydrogen (430/500, 88.20% 6-Cat)
    └── lme_m_gpt-4o-2024-08-06_predictions.jsonl          # LongMemEval_M: Mir + gpt-4o-2024-08-06 (361/500, 73.35% 6-Cat)
```

---

## 4. License & Attribution

* **Verification Harness & Report:** © 2026 Mindgut Research.
* **`LongMemEval` Benchmark Dataset & Evaluation Prompts:** © 2024 Di Wu et al. (`LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory`, ICLR 2025, [`github.com/xiaowu0162/LongMemEval`](https://github.com/xiaowu0162/LongMemEval)), redistributed under the **MIT License**.
