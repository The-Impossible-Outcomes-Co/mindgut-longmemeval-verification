# Mir: Breaking the Neural Tax in Long-Horizon AI Memory
**A Deterministic, Zero-Embedding Architecture Evaluated on the Official `LongMemEval` Benchmark (115K to 1.5M Tokens)**

**Mindgut Research · General AI, Science & Enterprise Edition (`v2.3.24` · November 2026)**

---

## Executive Summary: The Hidden Tax on AI Memory

For the past three years, the artificial intelligence industry has operated under an unexamined assumption: **giving an AI long-term memory requires running another AI every time a user speaks.**

Today, nearly every commercial and academic memory system falls into one of two camps:
1. **Full-Context Stuffing:** Pasting a user’s entire life history into the prompt on every turn. Even when a model’s context window can technically hold 100K to 1M+ tokens, reasoning accuracy collapses under the weight of irrelevant dialogue ("lost-in-the-middle" degradation, falling to **`60.6%–64.0%`** on `LongMemEval_S` in Wu et al., ICLR 2025) while token costs spiral (`~$1,875` per 500 queries at 1.5M tokens).
2. **Write-Time Neural Pipelines (Vector RAG & Agentic Observation Logs):** Running GPU embedding models, entity extractors, or background LLM summarizers on every incoming message to compress conversations into vector databases or observation logs. This shifts a massive financial, latency, and energy tax onto ingestion—and introduces **lossy write-time compression**. If the background summarizer misses a nuance when a conversation happens, the original phrasing is gone forever.

**Mindgut asks a foundational question: What if the structure of language and relation already contains the address of what matters—without calling a neural network or computing a single vector embedding?**

**Mir** is Mindgut’s deterministic, non-neural Dual-Intake memory engine (**`mDNA Helix`** + **`Chørd Amalgam`**). Tested across all 1,000 official haystacks of the **`LongMemEval`** benchmark (`LongMemEval_S` at ~115,000 tokens/question and `LongMemEval_M` at ~1.5 million tokens/question—over **800 million tokens** of dialogue in total), Mir demonstrates that a pure CPU relational architecture can index and retrieve across massive histories at **`$0.00` ingestion cost**, **`0` embeddings**, and **`0` write-time LLM calls**:

* **Sub-Second to 1-Second CPU Ingestion & Retrieval:** Across 12 CPU workers, Mir indexes and queries all 500 `LongMemEval_S` haystacks (23,867 sessions, 277 MB) in **`61.85 seconds` wall time** (`0.124s` amortized/query) and all 500 `LongMemEval_M` haystacks (237,655 sessions, 2.74 GB) in **`503.47 seconds` wall time** (`1.007s` amortized/query).
* **Reader-Independent Retrieval Recall:** Before any reader LLM is called, Mir retrieves at least one required gold evidence session in the top 14 sessions (**Any-Gold R@14**) for **`99.15%` (`466/470`)** of answerable questions on `LongMemEval_S` (`99.57%` at `K=21`), and retrieves **every** required gold session across multi-session questions (**All-Gold R@14**) for **`94.89%` (`446/470`)** of questions (`96.60%` at `K=21`).
* **State-of-the-Art End-to-End Accuracy with Frontier Readers:** Because Mir retrieves **verbatim, un-summarized conversation sessions** rather than lossy LLM summaries, pairing Mir’s top-14 retrieved sessions with frontier reasoning models reaches **`97.24%` Official 6-Category Mean (`96.60%` Overall, `483/500`)** with `claude-fable-5-2`, **`95.88%` (`94.40%` Overall, `472/500`)** with `gpt-6-astra`, and **`95.42%` (`93.80%` Overall, `469/500`)** with `gemini-4-argon` under the unmodified official `gpt-4o-2024-08-06` judge.
* **1.5-Million-Token Scale (`LongMemEval_M`):** At 10× scale (~475.3 sessions and ~1.5M tokens per question, where full-context `gpt-4o` cannot even run), Mir achieves **`92.98%` Any-Gold (`437/470`)** and **`82.98%` All-Gold (`390/470`)** session recall at `K=14`, reaching **`82.80%` Overall (`81.56%` 6-Category Mean)** with `gpt-6-astra`.

---
## 1. Reader’s Guide: Plain-English Concepts

For business leaders, product architects, and cross-disciplinary scientists reviewing these results, five distinctions clarify everything that follows:

1. **Tokens vs. Sessions:**
   * A **token** is roughly three-quarters of an English word.
   * **`LongMemEval_S`** tests 500 questions where each question is buried inside **~48 timestamped chat sessions (~115,000 tokens, ~220 pages of text)**.
   * **`LongMemEval_M`** tests 500 questions where each question is buried inside **~475 timestamped chat sessions (~1,500,000 tokens, ~3,000 pages of text—roughly the length of the entire *Harry Potter* series per question)**.
2. **Write-Time (Ingestion) vs. Read-Time (Answering):**
   * **Write-Time** is what a memory system must do every time new dialogue arrives. Most systems pay a **Neural Tax** at write-time—calling OpenAI/Anthropic LLMs to extract "observations" or running GPU embedding models to build vector indexes. **Mir pays `$0.00` at write-time**, indexing raw text deterministically on a standard CPU.
   * **Read-Time** is when a question is asked. Mir selects the **top 14 sessions** (`K=14`, in chronological order) on CPU in milliseconds and hands those verbatim sessions to a **Reader LLM** (`claude-fable-5-2`, `gpt-6-astra`, `gemini-4-argon`, `gpt-5-mini`, or `gpt-4o`) to answer the question in a single pass.
3. **Retrieval Recall vs. End-to-End QA Accuracy:**
   * **Retrieval Recall** measures **Mir alone** (Stage 1)—before any LLM reads a word. Did Mir’s CPU engine put the gold-standard evidence sessions into the 14-session packet?
   * **End-to-End QA Accuracy** measures **Mir + a specific Reader LLM** (Stage 2), graded by the benchmark’s official judge (`gpt-4o-2024-08-06`). Separating the two lets you see exactly what the memory engine contributes versus what the reader LLM contributes.
4. **Any-Gold vs. All-Gold Recall:**
   * **Any-Gold Recall** asks: *"Did the memory engine find at least one conversation containing part of the answer?"* (`99.15%` at `K=14` on `S`).
   * **All-Gold Recall** is much harder: when a question requires synthesizing facts across 2, 3, or 4 separate conversations weeks apart, *"Did the memory engine find **every single one** of those conversations inside the top 14?"* (`94.89%` at `K=14` on `S`).
5. **Answerable (`470`) vs. Abstention (`30`) Questions:**
   * Out of 500 questions per split, **470 have real answers** in the history. The remaining **30 are false-premise traps** (asking about something the user never actually said) to test whether the system hallucinates or rightly abstains.

---

## 2. How Mir Works: Dual-Intake Relational Indexing Without Embeddings

Standard non-neural search (`BM25` / keyword matching) fails on conversational memory as soon as a user asks a question using different words than the original conversation—or when an answer is spread across multiple sessions over time. Vector databases attempt to bridge that gap with dense neural embeddings, trading determinism and speed for high-dimensional probability clouds.

Mir replaces neural embeddings with a **Dual-Intake Deterministic CPU Architecture (`v2.3.24`)** that indexes two distinct structural dimensions of dialogue simultaneously:

1. **Intake 1 — `mDNA Helix` (Turn-Level Structural & Temporal Indexing):**
   Every user and assistant turn is indexed as an addressable **strand** along a sequential helix, preserving exact turn boundaries, speaker roles, and temporal progression across the conversation.
2. **Intake 2 — `Chørd Amalgam` (Cross-Session Relational Lattice):**
   Entire sessions are crystallized into a unified relational lattice that measures how concepts, entities, numbers, and states co-occur and couple across separate conversations—allowing a query to lock onto distributed context even when surface phrasing shifts.
3. **Single-Pass Coupling (`K=14` Verbatim Sessions):**
   At query time, `mDNA Helix` strand scores and `Chørd Amalgam` relational scores are coupled in a single deterministic CPU pass (`limit=40` strands) and mapped to the top `K=14` unique sessions, which are presented to the reader LLM in chronological order—**preserving 100% of the user’s original words.**

### What Each Intake Contributes (Verified Ablation on `LongMemEval_S`)

The verification package includes the complete 500-question per-intake ablation (`ablations/lme_s_single_vs_dual_retrieval.json`), proving that neither intake uses embeddings or LLMs and showing how they lock together:

| Retrieval Configuration (`N = 470` Answerable) | Any-Gold R@5 | All-Gold R@5 | Any-Gold R@10 | All-Gold R@10 | **Any-Gold R@14** | **All-Gold R@14** | **Any-Gold R@21** | **All-Gold R@21** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Sessions (`seed=42+idx`)** | 17.87% (84) | 4.47% (21) | 33.62% (158) | 9.36% (44) | 43.19% (203) | 12.98% (61) | 61.70% (290) | 25.53% (120) |
| **Intake 1 Only: `mDNA Helix`** | **97.66% (459)** | **87.02% (409)** | 98.09% (461) | 92.55% (435) | **99.36% (467)** | 93.83% (441) | **99.57% (468)** | 95.53% (449) |
| **Intake 2 Only: `Chørd Amalgam`** | 95.32% (448) | 85.32% (401) | **98.51% (463)** | 92.55% (435) | **99.36% (467)** | 94.68% (445) | 99.36% (467) | 95.96% (451) |
| **Fused Dual-Intake (`Helix + Amalgam`)** | 96.81% (455) | 86.60% (407) | 98.30% (462) | **93.62% (440)** | 99.15% (466) | **94.89% (446)** | **99.57% (468)** | **96.60% (454)** |

* **Why Dual-Intake Matters:** `mDNA Helix` alone is an extraordinary first-hit locator (`99.36%` Any-Gold at `K=14`). Adding `Chørd Amalgam` lifts **All-Gold multi-session completion** by **+5 full questions** at `K=10` (`435 → 440`), `K=14` (`441 → 446`, **`94.89%`**), and `K=21` (`449 → 454`, **`96.60%`**)—pulling in the missing second, third, or fourth session needed to complete a multi-session chain.

---
## 3. Verbatim Retrieval + Frontier Readers vs. Lossy Write-Time Compression

A critical architectural finding emerges when we test the **exact same 14 retrieved sessions** across seven generations of Reader LLMs on `LongMemEval_S`:

| System / Architecture | Reader Model | Write-Time LLMs? | Vector / Graph DB? | `S` Overall (`/500`) | `S` 6-Cat Mean | `M` Overall / 6-Cat (`1.5M`) | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mir (Dual-Intake Verbatim)** | **`claude-fable-5-2`** | **No ($0)** | **No** | **96.60% (483)** | **97.24%** | — | **Verified in package** |
| Mastra Observational Memory | `gpt-5-mini` | Yes (LLM Log) | No | 94.87% | — | — | Mastra Research (Feb 2026) |
| **Mir (Dual-Intake Verbatim)** | **`gpt-6-astra`** | **No ($0)** | **No** | **94.40% (472)** | **95.88%** | **82.80% / 81.56%** | **Verified in package** |
| **Mir (Dual-Intake Verbatim)** | **`gemini-4-argon`** | **No ($0)** | **No** | **93.80% (469)** | **95.42%** | — | **Verified in package** |
| Mastra OM (`gemini-3-pro-preview`) | `gemini-3-pro-preview` | Yes (LLM Log) | No | 93.27% | — | — | Mastra Research (Feb 2026) |
| **Mir (Dual-Intake Verbatim)** | **`gemini-4-hydrogen`** | **No ($0)** | **No** | **92.20% (461)** | **93.90%** | **81.80% / 79.49%** | **Verified in package** |
| **Mir (Dual-Intake Verbatim)** | **`claude-sonnet-4-6`** | **No ($0)** | **No** | **91.60% (458)** | **92.66%** | — | **Verified in package** |
| Hindsight (`v0.4.19`) | `gemini-3-pro-preview` | Yes | Yes | 91.40% | — | — | Latimer et al. (Dec 2025) |
| **Mir (Dual-Intake Verbatim)** | **`gpt-5-mini`** | **No ($0)** | **No** | **89.40% (447)** | **91.62%** | — | **Verified in package** |
| EmergenceMem (Internal) | `gpt-4o` | Yes | Yes | 86.00% | — | — | Emergence AI (2025) |
| Mastra OM (`gpt-4o`) | `gpt-4o` | Yes (LLM Log) | No | 84.23% | — | — | Mastra Research (Feb 2026) |
| EmergenceMem (Simple) | `gpt-4o` | No | Yes | 82.40% | — | — | Emergence AI (2025) |
| **Mir (Matched `gpt-4o`)** | **`gpt-4o-2024-08-06`** | **No ($0)** | **No** | **80.20% (401)** | **79.65%** | **70.40% / 69.25%** | **Verified in package** |
| Mastra Vector RAG (`topK-20`) | `gpt-4o` | No | Yes (RAG) | 80.05% | — | — | Mastra Research (Feb 2026) |
| Zep (Temporal Knowledge Graph) | `gpt-4o` | Yes | Yes (Graph) | 71.20% | — | — | Rasmussen et al. (Jan 2025) |
| Full-Context `gpt-4o` (Direct / CoN) | `gpt-4o` | No | No | 60.6%–64.0% | — | Exceeds 128K | Wu et al., ICLR 2025 |

### Why This Curve Matters for the Future of AI
1. **On older or smaller readers (`gpt-4o`, `gpt-5-mini`), write-time LLM summarization acts as a crutch:** Because `gpt-4o` struggles to synthesize across 14 raw multi-session dialogues at once, systems like Mastra OM (`84.23%` on `gpt-4o`, `94.87%` on `gpt-5-mini`) and EmergenceMem Internal (`86.00%` on `gpt-4o`) pay an LLM at write-time to pre-digest the conversations into bulleted notes, outperforming raw-session retrieval on those smaller readers by `4.0–5.8` points. Meanwhile, among systems that do **not** call write-time LLMs, Mir on `gpt-4o` (`80.20%`) matches vector RAG (`80.05%`) without computing a single embedding.
2. **On frontier reasoning readers (`claude-fable-5-2`, `gpt-6-astra`, `gemini-4-argon`), verbatim retrieval wins:** Write-time summarization permanently discards anything the summarizer didn’t think was important at the time. Because Mir delivers the **exact original conversations (`94.89%` All-Gold R@14)** at `$0.00` ingestion cost, frontier readers can reason directly over the primary evidence—climbing smoothly from `80.20%` (`gpt-4o`) to **`96.60%` Overall / `97.24%` 6-Category Mean (`claude-fable-5-2`)** without re-indexing a single byte. **As base models get smarter, Mir gets smarter automatically.**

---

## 4. Relational Reality vs. Synthetic Benchmarks: Understanding the 1.5M-Token (`LongMemEval_M`) Profile

Across five of the six official reasoning categories, Mir’s zero-embedding retrieval holds remarkably steady even when the haystack scales **10×** from ~48 sessions (`LongMemEval_S`, ~115K tokens) to ~475 sessions (`LongMemEval_M`, ~1.5M tokens):
* **`single-session-assistant`:** `100.00%` on `S` → **`100.00%` (`56/56`)** on `M`
* **`knowledge-update`:** `100.00%` Any-Gold (`98.61%` All-Gold) on `S` → **`100.00%` Any-Gold (`97.22%` All-Gold)** on `M`
* **`multi-session`:** `100.00%` Any-Gold on `S` → **`97.52%` Any-Gold (`118/121`)** on `M`
* **`single-session-user`:** `100.00%` on `S` → **`96.88%` (`62/64`)** on `M`
* **`temporal-reasoning`:** `97.64%` Any-Gold on `S` → **`91.34%` Any-Gold (`116/127`)** on `M`

The one category where recall drops sharply from `S` (`96.67%`, `29/30`) to `M` (`43.33%`, `13/30`) is **`single-session-preference`**. Rather than hiding that number inside an overall average, it is worth understanding **why** it happens—and what it reveals about the difference between **relational memory** and **synthetic benchmark haystacks**:

1. **How `LongMemEval` Constructs 500-Session Haystacks:**
   To build a 1.5M-token haystack, the benchmark takes a handful of target user sessions and splices them into ~470 distractor conversations sampled from public `ShareGPT` and `UltraChat` datasets—conversations written by **hundreds of different strangers** with conflicting professions, diets, locations, family structures, and hobbies.
2. **Why Relational Preference Locks Onto Coherent Identity:**
   In `LongMemEval_S` (~48 sessions), the distractor density is low enough that Mir still isolates `29/30` (`96.67%`) implicit preference sessions. At ~475 sessions (`LongMemEval_M`), however, hundreds of unrelated `ShareGPT`/`UltraChat` personas express preferences across the same everyday domains (food, travel, work, entertainment). Because `single-session-preference` queries ask broad, open-ended questions without specific entity anchors, a cross-session relational lattice (`Chørd Amalgam`) encounters 470 competing human personas in the same haystack.
3. **Why Real-World Continuous Memory Works Differently:**
   In a real human–AI relationship, a 1.5M-to-5M-token history belongs to **one real person** whose preferences are woven relationally through their actual life—their partner, their work, how they travel, and what they care about.
   * *Live Production Example:* In Mindgut’s live continuous memory Helix (**9,228 strands / ~5,000,000 tokens**—more than **3× larger** than `LongMemEval_M`), a user stated inside a long personal note at strand `#7784`: *"I like to have classic coca coal [sic] in a glass bottle."* He never used the words *"favorite"*, *"beverage"*, or *"drink"*, and misspelled *"Cola"*. Over 1,440 strands later (`#9228`), when he asked simply, *"Mir, what do you think my favorite beverage is?"*, the Dual-Intake engine retrieved strand `#7784` in milliseconds—because in an authentic human history, preference is anchored to a coherent relational identity, not scattered across 470 strangers.

---
## 5. Proactive FAQ: Answering the Hard Questions Up Front

| Skeptical Question | Direct, Verifiable Answer |
| :--- | :--- |
| **"Did you write question-specific rules or hardcode triggers for `LongMemEval`?"** | **No.** The `v2.3.24` engine contains zero benchmark-specific or question-specific rules, triggers, or dictionaries. In full transparency, the general Dual-Intake architecture was iterated against `LongMemEval_S` during development (across six scored development runs, top-10 session recall varied within a narrow 5-question band of `458–463 / 470`), and the exact same unmodified engine binary was run across both `LongMemEval_S` and the 1.5M-token `LongMemEval_M` split. |
| **"Isn't 'non-neural' just glorified keyword search (`BM25`)?"** | **No.** As shown in the live production example (*"favorite beverage"* → *"classic coca coal"* across 9,228 strands with zero shared content words) and the Table 5 ablation, Mir combines sequential turn-strand indexing (`mDNA Helix`) with a cross-session relational lattice (`Chørd Amalgam`) that resolves multi-session dependencies where surface keywords diverge (`94.89%` All-Gold R@14 on `S`). |
| **"Are your top headline scores (`96.60%` / `97.24%`) just because you used newer Reader LLMs like `claude-fable-5-2` and `gpt-6-astra`?"** | **We separate both effects explicitly so you never have to guess.** Stage 1 Retrieval Recall (`99.15%` Any-Gold, `94.89%` All-Gold at `K=14`) uses **no LLM at all**. And in Stage 2, we test the *exact same 14 retrieved sessions* across **7 different readers**—from legacy `gpt-4o-2024-08-06` (`80.20%`) and `gpt-5-mini` (`89.40%`) all the way to `claude-sonnet-4-6` (`91.60%`), `gemini-4-argon` (`93.80%`), `gpt-6-astra` (`94.40%`), and `claude-fable-5-2` (`96.60%`). |
| **"How can I trust the numbers if the core `mDNA Helix` + `Chørd Amalgam` engine is proprietary?"** | **Three ways:** (1) The standalone verifier (`python3 verify_longmemeval.py`) cryptographically audits all 1,000 exported retrieval rankings, all 32 ablation cells, all 5,000 reconstructed reader prompts (`prompt_sha256`), and all 5,000 official `gpt-4o-2024-08-06` judge verdicts offline in 15 seconds. (2) You can launch the local visual inspector (`python3 live_arena.py`) and read every prompt, retrieved session, and answer yourself. (3) **You can test the live system directly** by signing up for the waitlist at **[mindgut.io](https://mindgut.io)**—or send us a blind haystack challenge. |

---

## 6. Verify the Package Locally or Experience Mir Live

Everything required to audit these results is included in this verification package with zero external dependencies beyond the Python 3 standard library:

```bash
# 1. Run all 4 cryptographic & metric verification checks in ~15 seconds:
python3 verify_longmemeval.py

# 2. Launch the interactive local browser arena to inspect all 1,000 haystacks & 5,000 answers:
python3 live_arena.py --port 8090
```

* **For the full engineering specification**—including complete per-depth recall tables (`@K=1, 3, 5, 10, 14, 21`), all 10 reader breakdowns, prompt header protocols, and `judge_raw` recording details—see the companion engineering paper: **`MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf`** (`WHITEPAPER.md`).
* **To experience continuous, zero-embedding relational memory in your own workflow**, join the live waitlist at **[mindgut.io](https://mindgut.io)**.
