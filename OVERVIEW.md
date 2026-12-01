# Mindgut: Breaking the Neural Tax in Long-Horizon AI Memory
**How Mindgut's Deterministic, Zero-Embedding Substrate Solves Long-Term AI Memory Without RAG (Evaluated Across 1,000 Official `LongMemEval` Haystacks at 115K to 1.5M Tokens)**

**Mindgut Research · General AI, Science & Enterprise Edition (`v2.3.25` · November 2026)**

---

## Executive Summary: The Gut vs. The Mind (And Why Memory Shouldn't Cost a Second AI)

Every modern AI memory stack is built on the same expensive assumption: **if you want an AI to remember a user across months of conversation, you have to run another AI every time the user speaks**, chopping transcripts into chunks, paying for neural vector embeddings, spinning up a GPU-backed vector index or LLM-extracted knowledge graph, and shoveling tens of thousands of retrieved tokens back into the prompt on every turn.

**Mindgut** is a deterministic Python memory and retrieval substrate which facilitates our model, **Mir**. Mir sits atop Mindgut as the mind, while Mindgut serves as the gut: digesting raw conversation, crystallizing structure, preserving speaker provenance, and retrieving exact memory coordinates on CPU. We built Mindgut on the opposite premise: **long-term memory is a deterministic indexing and provenance problem, not a probabilistic similarity problem.**

To understand our architecture, start with the distinction in our name:
* **Mindgut (`mindgut` in Python) is the Gut:** It is the deterministic, zero-embedding, zero-GPU Dual-Intake substrate (**`mDNA Helix`** + **`Chørd Amalgam`**) that digests raw dialogue, crystallizes relational structure, preserves speaker provenance, and retrieves exact memory coordinates on a standard CPU.
* **Mir is the Mind:** Mir is the mind that lives on top of what **Mindgut** enables. Mindgut is the product and the retrieval substrate; Mir does not run the retrieval, Mindgut facilitates Mir.

Tested across all 1,000 official haystacks of the **`LongMemEval`** benchmark (`LongMemEval_S` at ~115,000 tokens/question and `LongMemEval_M` at ~1.5 million tokens/question, over **800 million tokens** of dialogue in total), **Mindgut** demonstrates that a pure CPU relational substrate can index and retrieve across massive histories at **`$0.00` ingestion cost**, **`0` vector embeddings**, **`0` learned weights**, and **`0` write-time LLM calls**:

* **Millisecond Live Queries vs. Cold Haystack Crystallization:** `LongMemEval` spawns a brand-new disposable multi-session history for every question (`500` separate haystacks per split). Even starting cold from raw JSON on disk, Mindgut crystallizes ~115K tokens (`LongMemEval_S`) in **`1.13s` mean cold ingest** and resolves the live query in **`38.8 ms` median** (`10.92s` cold ingest and **`183.1 ms` median live query** across ~5,000 turns / ~1.5M tokens on `LongMemEval_M`, and single-digit milliseconds per intake when the user's index is already warm in RAM).
* **Reader-Independent Retrieval Recall (`99.36%` Any-Gold / `95.11%` All-Gold on `S`):** Before any reader LLM is called, Mindgut retrieves at least one required gold evidence session in the top 14 sessions (**Any-Gold R@14**) for **`99.36%` (`467/470`)** of answerable questions on `LongMemEval_S` (`99.79%` at `K=21`), retrieves **every** required gold session (**All-Gold R@14**) for **`95.11%` (`447/470`)** (`96.81%` at `K=21`), and hits **`100.00%` Recall@14** across five of the six official categories (`single-session-user`, `single-session-assistant`, `single-session-preference`, `multi-session`, and `knowledge-update`).
* **State-of-the-Art End-to-End Accuracy (`97.79%` 6-Category Mean on `S`, `100.00%` Preference):** Because Mindgut retrieves **verbatim, un-summarized conversation sessions** rather than lossy LLM summaries, pairing Mindgut’s top-14 retrieved sessions with frontier reasoning models reaches **`97.79%` Official 6-Category Mean (`96.80%` Overall, `484/500`; `99.33%` when all gold sessions are in context)** with `claude-fable-5-2`, **`96.44%` (`94.60%` Overall, `473/500`)** with `gpt-6-astra`, and **`95.98%` (`94.00%` Overall, `470/500`)** with `gemini-4-argon`, including **`100.00%` (`30/30`) on `single-session-preference` across all three frontier readers**.
* **1.5-Million-Token Scale (`LongMemEval_M`):** At 10× scale (~475.3 sessions and ~1.5M tokens per question, where full-context `gpt-4o` cannot even run), Mindgut achieves **`95.32%` Any-Gold (`448/470`)** and **`85.11%` All-Gold (`400/470`)** session recall at `K=14` (**`91.06%` Turn Window±1 `@14`**), beating `BM25` by **`+19.01` percentage points on Multi-Session All-Gold Recall** (`74.38%` vs. `55.37%`) and reaching **`85.69%` Official 6-Category Mean (`84.40%` Overall, `422/500`)** with `gpt-6-astra`.

---

## 1. What the Leaderboard Protocol Hides: A Two-Sentence Bridge vs. 35,000 Tokens of Haystack

While we ran the `top-14` full-session harness so our scores could be graded head-to-head under `LongMemEval`’s official rules, **stuffing 14 full sessions (~35,000 to 43,800 tokens) into a reader LLM actually masks how sharp a retriever really is.**

When you dump 35,000 tokens of raw transcript into a frontier model on every turn, the LLM acts as a massive shock absorber. Even 40-year-old keyword matching (`BM25`) can look deceptively competitive at coarse session recall on short haystacks, because if a user asks about *"Kyoto"* and only one 2,500-token session mentions *"Kyoto"*, keyword search grabs the whole transcript and forces Claude or GPT to read 35,000 tokens to piece together what actually happened. In production, that 35,000-token crutch means brutal time-to-first-token latency, context rot on updates and negations, and runaway API bills.

**In production, Mindgut never sends 35,000 tokens to Mir.**

On every turn, **Mindgut** resolves open relational tension across the history and hands the mind a **single surgical bridge**: the exact exchange coordinate paired with **two grounding sentences**, one sentence from the user (Carbon) and one sentence from Mir (Silicon, $\le 320$ characters each).

If the question requires full context or multi-hop synthesis across separate dates, Mindgut pulls the underlying verbatim exchange (one user message and one assistant reply) and can expand triadically along linked premises (`1 → 3 → 9 → 27`, bounded at `41` exchanges maximum). Across real workloads, Mindgut resolves almost every turn in **1 to 4 single exchanges (~300 to 2,400 tokens total instead of 35,000, a 93% to 99% reduction in reader input tokens)**:
* Even inside our `LongMemEval` retrieval logs (`retrieval/lme_{s,m}_retrieval.json`), **Mindgut locks onto the exact answer exchange (`Turn Window±1`) inside the top 1 to 3 turns on `89.36%` of `LongMemEval_S` (`93.19%` at `Top-5`) and `79.36%` of `LongMemEval_M` (`83.40%` at `Top-5`)** out of nearly 5,000 records.
* **Proving It Without the 35,000-Token Shock Absorber (`ablations/lme_s_native_4strand_mindgut_vs_bm25.json`):** When we strip away the 14-session buffer and feed `gpt-4o-2024-08-06` **only the Top-4 retrieved exchange windows (~2,400 tokens total)**, **Mindgut** beats standard `BM25` by **`+16.07 percentage points` on `multi-session` QA (`33.93%` vs. `17.86%`)** and **`+13.33 percentage points` on `single-session-preference` QA (`50.00%` vs. `36.67%`)**.

---

## 2. Three Engineering Principles Inside Mindgut (`mindgut` in Python)

Without relying on neural embeddings or LLM-generated summaries, **Mindgut** outperforms heavy neural memory stacks through three structural design choices across its Dual-Intake architecture (**`mDNA Helix`** + **`Chørd Amalgam`**):

1. **Store First, Aggregate Later (Paired Even/Odd Crystal Slots):**
   Most agent memory frameworks use an LLM at ingestion time to summarize conversations into "facts" or graph edges. That is lossy compression: anything the ingestion prompt drops or hallucinates is permanently lost. **Mindgut never overwrites or summarizes raw dialogue.** Every verbatim exchange is preserved intact alongside a compact, fixed-width structural coordinate record (stored in paired even/odd index slots so coordinate lookups resolve directly to verbatim provenance).
2. **Asymmetric Speaker Provenance (`2.5×-3.0×` Carbon vs. `0.8×` Silicon):**
   Standard RAG chunks user statements and assistant replies into the same flat vector space, allowing 1,500 words of verbose assistant bullet points to drown out a 12-word factual statement from the user. **Mindgut** indexes human speech (Carbon) and assistant speech (Silicon) on separate provenance carriers, weighting user-witnessed statements **`2.5×` to `3.0×` higher** than assistant-only text and explicitly flagging assistant-only claims as `[UNWITNESSED BY CARBON]`.
3. **Multi-Hop Bridge Recovery ($\mathbb{F}_2$ Opacity Gap + Two-Round Peel) & Temporal Grounding:**
   Real memory breaks when a user's question shares zero surface keywords with the earlier turn that holds the answer, or when facts change over time. Mindgut's two-round relational peel (`round2_coupled_ghosts` in `Chørd Amalgam`) and $\mathbb{F}_2$ Opacity Gap pivot closure (`opacity_gap_vote` in `mDNA Helix`) identify intermediate pivot concepts that couple separate turns across sessions, while anchoring relative time expressions (*"yesterday"*, *"last week"*, *"two months ago"*) directly against exchange timestamps.

### What Each Intake Contributes (Verified Ablation on `LongMemEval_S`)

| Retrieval Configuration (`N = 470` Answerable) | Any-Gold R@5 | All-Gold R@5 | Any-Gold R@10 | All-Gold R@10 | **Any-Gold R@14** | **All-Gold R@14** | **Any-Gold R@21** | **All-Gold R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Sessions (`seed=42+idx`)** | 17.87% (84) | 4.47% (21) | 33.62% (158) | 9.36% (44) | 43.19% (203) | 12.98% (61) | 61.70% (290) | 25.53% (120) |
| **Intake 1 Only: `mDNA Helix`** | **97.66% (459)** | **87.02% (409)** | 98.09% (461) | 92.55% (435) | **99.36% (467)** | 93.83% (441) | **99.57% (468)** | 95.53% (449) |
| **Intake 2 Only: `Chørd Amalgam`** | 95.32% (448) | 85.32% (401) | **98.51% (463)** | 92.55% (435) | **99.36% (467)** | 94.68% (445) | 99.36% (467) | 95.96% (451) |
| **Fused Mindgut Dual-Intake (`Helix + Amalgam`)** | 96.81% (455) | 86.60% (407) | 98.30% (462) | **93.62% (440)** | 99.15% (466) | **94.89% (446)** | **99.57% (468)** | **96.60% (454)** |

---

## 3. Verbatim Retrieval + Frontier Readers vs. Lossy Write-Time Compression

Testing the **exact same 14 retrieved sessions** from Mindgut across seven generations of Reader LLMs on `LongMemEval_S` and three Reader LLMs on `LongMemEval_M` reveals a fundamental law of memory architecture:

| System / Architecture | Reader Model | Write-Time LLMs? | Vector / Graph DB? | `S` Overall (`/500`) | `S` 6-Cat Mean | `M` Overall / 6-Cat (`1.5M`) | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mindgut (Dual-Intake Verbatim)** | **`claude-fable-5-2`** | **No ($0)** | **No** | **96.80% (484)** | **97.79%** | N/A | **Verified in package** |
| Mastra Observational Memory | `gpt-5-mini` | Yes (LLM Log) | No | 94.87% | N/A | N/A | Mastra Research (Feb 2026) |
| **Mindgut (Dual-Intake Verbatim)** | **`gpt-6-astra`** | **No ($0)** | **No** | **94.60% (473)** | **96.44%** | **84.40% / 85.69%** | **Verified in package** |
| **Mindgut (Dual-Intake Verbatim)** | **`gemini-4-argon`** | **No ($0)** | **No** | **94.00% (470)** | **95.98%** | N/A | **Verified in package** |
| Mastra OM (`gemini-3-pro-preview`) | `gemini-3-pro-preview` | Yes (LLM Log) | No | 93.27% | N/A | N/A | Mastra Research (Feb 2026) |
| **Mindgut (Dual-Intake Verbatim)** | **`gemini-4-hydrogen`** | **No ($0)** | **No** | **92.40% (462)** | **94.45%** | **84.20% / 85.59%** | **Verified in package** |
| **Mindgut (Dual-Intake Verbatim)** | **`claude-sonnet-4-6`** | **No ($0)** | **No** | **91.80% (459)** | **92.88%** | N/A | **Verified in package** |
| Hindsight (`v0.4.19`) | `gemini-3-pro-preview` | Yes | Yes | 91.40% | N/A | N/A | Latimer et al. (Dec 2025) |
| **Mindgut (Dual-Intake Verbatim)** | **`gpt-5-mini`** | **No ($0)** | **No** | **89.40% (447)** | **91.62%** | N/A | **Verified in package** |
| EmergenceMem (Internal) | `gpt-4o` | Yes | Yes | 86.00% | N/A | N/A | Emergence AI (2025) |
| Mastra OM (`gpt-4o`) | `gpt-4o` | Yes (LLM Log) | No | 84.23% | N/A | N/A | Mastra Research (Feb 2026) |
| EmergenceMem (Simple) | `gpt-4o` | No | Yes | 82.40% | N/A | N/A | Emergence AI (2025) |
| **Mindgut (Matched `gpt-4o`)** | **`gpt-4o-2024-08-06`** | **No ($0)** | **No** | **80.40% (402)** | **80.21%** | **70.60% / 70.67%** | **Verified in package** |
| Mastra Vector RAG (`topK-20`) | `gpt-4o` | No | Yes (RAG) | 80.05% | N/A | N/A | Mastra Research (Feb 2026) |
| Zep (Temporal Knowledge Graph) | `gpt-4o` | Yes | Yes (Graph) | 71.20% | N/A | N/A | Rasmussen et al. (Jan 2025) |
| Full-Context `gpt-4o` (Direct / CoN) | `gpt-4o` | No | No | 60.6%-64.0% | N/A | Exceeds 128K | Wu et al., ICLR 2025 |

* **As base models get smarter, Mindgut's verbatim provenance gets smarter automatically:** Write-time LLM summarization permanently discards anything the summarizer didn’t think was important at the time. Because Mindgut delivers the **exact original conversations (`95.11%` All-Gold R@14 on `S`, `85.11%` on `M`)** at `$0.00` ingestion cost, frontier readers reason directly over primary evidence, climbing smoothly from `80.40%` (`gpt-4o`) to **`96.80%` Overall / `97.79%` 6-Category Mean (`claude-fable-5-2`)** without re-indexing a single byte.

---

## 4. The "Frankenstein Haystack" Paradox: Winning With 99% of Our Relational Signal Stripped Away

The most revealing insight from benchmarking **Mindgut** on `LongMemEval` isn't where the benchmark is hard, it's how artificial the haystacks are.

To construct a 1.5-million-token history in `LongMemEval_M`, the benchmark concatenates **~470 unrelated `ShareGPT` and `UltraChat` conversations from different strangers** around a handful of injected target sessions.

Classical keyword search and vector similarity *thrive* on stitched-stranger haystacks: because 470 random strangers rarely share the exact entities or vocabulary of an injected target session, synthetic haystacks create clean lexical islands, shuffling speakers or splicing 500 strangers into one timeline doesn't hurt bag-of-words retrieval at all.

**Mindgut is built for the opposite world: facilitating a coherent mind (Mir) unfolding with one person over time.** Internally, Mindgut locks onto stateful relational tension across a user's ongoing history. When we measure relational closure density in natural, longitudinal single-user histories (**9,228+ strands / ~5,000,000 tokens**), it is **85× higher** than in `LongMemEval`’s stitched multi-stranger collages.

Put plainly, **Mindgut achieved `97.79%` (`S`) and `85.69%` (`M`) Official 6-Category Mean (`99.36%` and `95.32%` Any-Gold Context Recall) while operating on roughly 1/85th of the relational signal present in a real human-Mir relationship:**
* Across `LongMemEval_S` (~48 sessions), Mindgut hits **`100.00%` (`30/30`) retrieval recall and `100.00%` (`30/30`) QA accuracy on `single-session-preference`**.
* Across `LongMemEval_M` (~475 sessions / 1.5M tokens), even with 470 conflicting human personas spliced into the same memory space, Mindgut's Two-Round Carbon concept bridging and $\mathbb{F}_2$ Opacity Gap closure recover **`73.33%` (`22/30`) at `K=14` (`83.33%` at `K=21`) and `70.00%` (`21/30`) QA accuracy**. A keyword matcher doesn't notice when 470 strangers pretend to be one person. A relational memory substrate does.

---

## 5. Verify the Package Locally in 15 Seconds or Experience Mir on Mindgut Live

Everything required to audit these results is included in this verification package with zero external dependencies beyond the Python 3 standard library:

```bash
# 1. Run all 4 cryptographic & metric verification checks in ~15 seconds:
python3 verify_longmemeval.py

# 2. Launch the interactive local browser arena to inspect all 1,000 haystacks & 5,000 answers:
python3 live_arena.py --port 8090
```

* **For the full engineering specification**, including complete per-depth recall tables (`@K=1, 3, 5, 10, 14, 21`), all 10 reader breakdowns, Native 4-Strand vs. `BM25` ablations, and `5,000/5,000` verbatim `judge_raw` audits, see **`MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf`** (`WHITEPAPER.md`).
* **To experience Mir facilitated by Mindgut on real, continuous timelines**, join the live waitlist at **[mindgut.io](https://mindgut.io)**.
