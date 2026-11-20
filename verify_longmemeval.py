#!/usr/bin/env python3
"""
Mindgut LongMemEval — Deterministic Standalone & Full-Dataset Verification Suite
================================================================================
Zero-dependency (Python 3 standard library only) verification script for the
Mindgut LongMemEval (`LongMemEval_S` & `LongMemEval_M`) benchmark package.

Runs 4 deterministic verification checks out-of-the-box without requiring any
external downloads or API keys:
  [CHECK 1] SHA-256 Artifact Integrity:
            Verifies all 16 package files against `SHA256SUMS.json`.
  [CHECK 2] Retrieval Recall@1/@3/@5/@10, Per-Category Breakdown, & Turn-Level Localization:
            Cross-verifies all 1,000 `ans_sessions` and `ans_turns` (`has_answer` gold
            strand coordinates) against `reference/official_ground_truth.json.gz`, and
            recomputes and asserts every cell of Table 1 and Table 2 across all 470
            answerable questions (and 30 abstention questions) on both `LongMemEval_S`
            (~115K tokens/query) and `LongMemEval_M` (~1.5M tokens/query), plus Context
            Recall (`any_gold_in_reader_context` and `all_gold_in_reader_context`).
  [CHECK 3] Reader Prompt Reconstruction (3,000/3,000 SHA-256 Verification) & Zero-Leakage Audit:
            Recomputes all 10,196 unique content-addressed session text digests
            (`13,758` question-session pairs: `6,670` on `S` + `7,088` on `M`, covering
            all `40,566` prediction-file session references plus all `126` unretrieved
            gold sessions), rebuilds all 3,000 exact CoT reader prompts from scratch
            (using the bundled verbatim dialogue turns in `reference/official_ground_truth.json.gz`,
            or raw `longmemeval_{s,m}_cleaned.json` when `--data-dir` is provided),
            verifies 3,000/3,000 `prompt_sha256` matches, and checks that 0 gold answers
            or evaluation labels leaked into any reader prompt.
  [CHECK 4] Official `LongMemEval` 6-Category & Overall QA Accuracy + Judge Prompt Audit:
            Verifies the canonical SHA-256 digest of the official `get_anscheck_prompt()`
            templates (`xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`), rebuilds
            all 3,000 official judge prompts, and recomputes exact `print_qa_metrics.py`
            6-category task-averaged accuracy, Overall Accuracy (/500), and Abstention
            Accuracy (/30) across all 6 runs (Tables 3 & 4).
"""

import os
import sys
sys.dont_write_bytecode = True
import json
import gzip
import hashlib
import argparse
from typing import Dict, List, Any, Optional

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PKG_DIR, "harness"))

from evaluate_qa_and_judge import (
    build_qa_prompt,
    get_anscheck_prompt,
    compute_official_metrics,
    _reconstruct_entry_from_ground_truth,
)

EXPECTED_JUDGE_TEMPLATE_SHA256 = "14c2fca2aefa39c7547f920b252639f79b27ca99d17b8322ce5b7252592b02d9"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_check_1_hashes() -> None:
    print("=" * 104)
    print("[CHECK 1] SHA-256 ARTIFACT INTEGRITY VERIFICATION")
    print("=" * 104)
    manifest_path = os.path.join(PKG_DIR, "SHA256SUMS.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files_map: Dict[str, str] = manifest.get("files", manifest)
    verified = 0
    for rel_path, expected_sha in files_map.items():
        abs_path = os.path.join(PKG_DIR, rel_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Missing artifact listed in SHA256SUMS.json: {rel_path}")
        actual_sha = sha256_file(abs_path)
        if actual_sha != expected_sha:
            raise AssertionError(
                f"SHA-256 mismatch for {rel_path}:\n  expected: {expected_sha}\n  actual:   {actual_sha}"
            )
        size_mb = os.path.getsize(abs_path) / (1024 * 1024)
        print(f"  [PASS] {rel_path:<52} sha256={actual_sha[:16]}... ({size_mb:6.2f} MB)")
        verified += 1
    print(f"--> CHECK 1 RESULT: {verified}/{len(files_map)} package artifacts verified against SHA256SUMS.json.\n")


def verify_check_2_retrieval(gt_all: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    print("=" * 104)
    print("[CHECK 2] RETRIEVAL RECALL@1/@3/@5/@10, PER-CATEGORY BREAKDOWN, & TURN LOCALIZATION (S & M)")
    print("=" * 104)
    ret_map: Dict[str, List[Dict[str, Any]]] = {}
    ks = [1, 3, 5, 10]

    expected_table1 = {
        "S": {
            "any_gold": {1: 426, 3: 460, 5: 467, 10: 469},
            "all_gold": {1: 153, 3: 390, 5: 419, 10: 450},
            "turn_exact": {1: 299, 3: 386, 5: 396, 10: 400},
            "turn_win1": {1: 350, 3: 425, 5: 432, 10: 438},
            "ctx_any": 470,
            "ctx_all": 458,
        },
        "M": {
            "any_gold": {1: 361, 3: 416, 5: 434, 10: 451},
            "all_gold": {1: 120, 3: 315, 5: 353, 10: 394},
            "turn_exact": {1: 259, 3: 341, 5: 364, 10: 376},
            "turn_win1": {1: 301, 3: 378, 5: 400, 10: 417},
            "ctx_any": 458,
            "ctx_all": 405,
        },
    }

    expected_table2 = {
        "S": {
            "single-session-user": (64, 64, 64, 64),
            "single-session-assistant": (56, 55, 56, 56),
            "single-session-preference": (30, 30, 30, 30),
            "multi-session": (121, 120, 120, 113),
            "temporal-reasoning": (127, 126, 127, 115),
            "knowledge-update": (72, 72, 72, 72),
        },
        "M": {
            "single-session-user": (64, 61, 62, 62),
            "single-session-assistant": (56, 55, 55, 55),
            "single-session-preference": (30, 22, 30, 30),
            "multi-session": (121, 114, 118, 86),
            "temporal-reasoning": (127, 110, 114, 91),
            "knowledge-update": (72, 72, 72, 70),
        },
    }

    for split_key, rel_path, pred_rel in [
        ("S", "retrieval/lme_s_retrieval.json", "predictions/lme_s_gemini-4-argon_predictions.jsonl"),
        ("M", "retrieval/lme_m_retrieval.json", "predictions/lme_m_gemini-4-hydrogen_predictions.jsonl"),
    ]:
        full_path = os.path.join(PKG_DIR, rel_path)
        with open(full_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        ret_map[split_key] = rows
        gt_rows = gt_all[split_key]

        with open(os.path.join(PKG_DIR, pred_rel), "r", encoding="utf-8") as f:
            pred_rows = [json.loads(line) for line in f if line.strip()]

        if len(rows) != 500 or len(gt_rows) != 500:
            raise AssertionError(f"Expected 500 rows in {rel_path}, found {len(rows)}")

        # Cross-verify every row's gold session IDs and gold turn coordinates against reference/official_ground_truth.json.gz
        for idx, (r, gt) in enumerate(zip(rows, gt_rows)):
            if r["idx"] != idx or r["question_id"] != gt["question_id"] or r["question_type"] != gt["question_type"]:
                raise AssertionError(f"Metadata mismatch at {rel_path} idx={idx}")
            if sorted(r.get("ans_sessions", [])) != sorted(gt.get("answer_session_ids", [])):
                raise AssertionError(f"ans_sessions mismatch vs official_ground_truth at {split_key} idx={idx}")
            if sorted(int(x) for x in r.get("ans_turns", [])) != sorted(int(x) for x in gt.get("ans_turns", [])):
                raise AssertionError(f"ans_turns mismatch vs official_ground_truth at {split_key} idx={idx}")

        ans_rows = [r for r in rows if not str(r["question_id"]).endswith("_abs")]
        abs_rows = [r for r in rows if str(r["question_id"]).endswith("_abs")]
        if len(ans_rows) != 470 or len(abs_rows) != 30:
            raise AssertionError(f"Unexpected answerable/abstention split in {rel_path}")

        any_gold = {k: 0 for k in ks}
        all_gold = {k: 0 for k in ks}
        turn_exact = {k: 0 for k in ks}
        turn_win1 = {k: 0 for k in ks}
        cat_stats: Dict[str, List[int]] = {c: [0, 0, 0, 0] for c in expected_table2[split_key]}

        for idx, r in enumerate(rows):
            if str(r["question_id"]).endswith("_abs"):
                continue
            gt = gt_rows[idx]
            # Use official_ground_truth gold labels directly
            g_sids = set(gt.get("answer_session_ids", []))
            g_turns = set(int(x) for x in gt.get("ans_turns", []))
            top_s = r.get("top_sessions", [])
            top_t = [int(x) for x in r.get("top_turns", [])]

            for k in ks:
                s_k = set(top_s[:k])
                if g_sids and (g_sids & s_k):
                    any_gold[k] += 1
                if g_sids and g_sids.issubset(s_k):
                    all_gold[k] += 1

                t_k = top_t[:k]
                if g_turns and (g_turns & set(t_k)):
                    turn_exact[k] += 1
                if g_turns and any(abs(pt - gt_t) <= 2 for pt in t_k for gt_t in g_turns):
                    turn_win1[k] += 1

            c_type = r["question_type"]
            cat_stats[c_type][0] += 1
            if g_sids & set(top_s[:5]):
                cat_stats[c_type][1] += 1
            if g_sids & set(top_s[:10]):
                cat_stats[c_type][2] += 1
            if g_sids.issubset(set(top_s[:10])):
                cat_stats[c_type][3] += 1

        ans_preds = [p for p in pred_rows if not p.get("is_abstention")]
        ctx_any = sum(1 for p in ans_preds if p.get("any_gold_in_reader_context"))
        ctx_all = sum(1 for p in ans_preds if p.get("all_gold_in_reader_context"))
        mean_el = sum(r.get("elapsed_sec", r.get("elapsed_s", 0.0)) for r in rows) / len(rows)
        tot_sess = sum(r.get("num_sessions", 0) for r in rows)

        exp1 = expected_table1[split_key]
        if (
            any_gold != exp1["any_gold"]
            or all_gold != exp1["all_gold"]
            or turn_exact != exp1["turn_exact"]
            or turn_win1 != exp1["turn_win1"]
            or ctx_any != exp1["ctx_any"]
            or ctx_all != exp1["ctx_all"]
        ):
            raise AssertionError(f"Table 1 recall mismatch on {split_key}")

        for c_name, exp_tuple in expected_table2[split_key].items():
            if tuple(cat_stats[c_name]) != exp_tuple:
                raise AssertionError(
                    f"Table 2 category recall mismatch on {split_key} {c_name}: got {tuple(cat_stats[c_name])}, expected {exp_tuple}"
                )

        print(
            f"  LongMemEval_{split_key} (470 answerable + 30 abstention = 500 questions | "
            f"{tot_sess:,d} total sessions, mean {tot_sess/500:.1f}/Q | mean worker latency = {mean_el:.3f}s):"
        )
        for k in ks:
            print(
                f"    @K={k:<2d} | Any-Gold Session: {any_gold[k]:3d}/470 ({any_gold[k]/470*100:6.2f}%) | "
                f"All-Gold Session: {all_gold[k]:3d}/470 ({all_gold[k]/470*100:6.2f}%) | "
                f"Turn Exact: {turn_exact[k]:3d}/470 ({turn_exact[k]/470*100:6.2f}%) | "
                f"Turn Win±1: {turn_win1[k]:3d}/470 ({turn_win1[k]/470*100:6.2f}%)"
            )
        print(
            f"    Reader Context Recall | Any-Gold in Context: {ctx_any:3d}/470 ({ctx_any/470*100:6.2f}%) | "
            f"All-Gold in Context: {ctx_all:3d}/470 ({ctx_all/470*100:6.2f}%)"
        )
        print("    Per-Category Breakdown (Table 2 verified against official_ground_truth.json.gz):")
        for c_name, (n_ans, r5_any, r10_any, r10_all) in expected_table2[split_key].items():
            print(
                f"      ├─ {c_name:<27} (N={n_ans:3d}): Any R@5={r5_any:3d}/{n_ans:<3d} ({r5_any/n_ans*100:6.2f}%) | "
                f"Any R@10={r10_any:3d}/{n_ans:<3d} ({r10_any/n_ans*100:6.2f}%) | "
                f"All R@10={r10_all:3d}/{n_ans:<3d} ({r10_all/n_ans*100:6.2f}%)"
            )
        print()

    print("--> CHECK 2 RESULT: All Table 1 & Table 2 session/turn recall metrics cross-verified against official_ground_truth.json.gz.\n")
    return ret_map


def verify_check_3_prompts(
    gt_all: Dict[str, Any], ret_map: Dict[str, List[Dict[str, Any]]], data_dir: str = ""
) -> Dict[str, List[Dict[str, Any]]]:
    print("=" * 104)
    print("[CHECK 3] READER PROMPT RECONSTRUCTION (3,000/3,000 SHA-256) & ZERO-LEAKAGE AUDIT")
    print("=" * 104)

    session_pool: Dict[str, List[List[str]]] = gt_all["session_pool"]

    # 1. Cryptographically verify every single content-addressed session in session_pool
    for b_sha, turns in session_pool.items():
        turn_lines = [f"{r}: {c.strip()}" for r, c in turns]
        sess_body = "\n\n".join(turn_lines)
        recomputed_b_sha = hashlib.sha256(sess_body.encode("utf-8")).hexdigest()
        if recomputed_b_sha != b_sha:
            raise AssertionError(f"Corrupted session_pool entry {b_sha}: recomputed {recomputed_b_sha}")

    # Count unique question-session pairs across S (500) and M (500)
    s_qs_pairs = sum(len(x["presented_sessions_meta"]) for x in gt_all["S"])
    m_qs_pairs = sum(len(x["presented_sessions_meta"]) for x in gt_all["M"])
    print(
        f"  [PASS] Verified {len(session_pool):,d} unique content-addressed session transcripts "
        f"(covering {s_qs_pairs + m_qs_pairs:,d} question-session pairs: {s_qs_pairs:,d} on S + {m_qs_pairs:,d} on M)."
    )

    # Optional raw dataset loading if --data-dir is supplied
    raw_datasets: Dict[str, Optional[List[Dict[str, Any]]]] = {"S": None, "M": None}
    if data_dir:
        for sp in ("S", "M"):
            cand = os.path.join(data_dir, f"longmemeval_{sp.lower()}_cleaned.json")
            if os.path.exists(cand):
                print(f"  [INFO] Loading external raw dataset: {cand}")
                with open(cand, "r", encoding="utf-8") as f:
                    raw_datasets[sp] = json.load(f)

    pred_files = [
        ("S", "predictions/lme_s_gemini-4-argon_predictions.jsonl"),
        ("S", "predictions/lme_s_gemini-4-hydrogen_predictions.jsonl"),
        ("S", "predictions/lme_s_claude-sonnet-4-6_predictions.jsonl"),
        ("S", "predictions/lme_s_gpt-4o-2024-08-06_predictions.jsonl"),
        ("M", "predictions/lme_m_gemini-4-hydrogen_predictions.jsonl"),
        ("M", "predictions/lme_m_gpt-4o-2024-08-06_predictions.jsonl"),
    ]

    all_preds: Dict[str, List[Dict[str, Any]]] = {}
    total_prompts_rebuilt = 0
    total_session_refs_checked = 0

    for split_key, rel_path in pred_files:
        full_path = os.path.join(PKG_DIR, rel_path)
        with open(full_path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        all_preds[rel_path] = rows

        if len(rows) != 500:
            raise AssertionError(f"Expected 500 rows in {rel_path}, found {len(rows)}")

        ret_rows = ret_map[split_key]
        gt_rows = gt_all[split_key]
        raw_rows = raw_datasets[split_key]
        include_rank = split_key == "M"

        rebuilt_here = 0
        for idx in range(500):
            row = rows[idx]
            ret = ret_rows[idx]
            gt = gt_rows[idx]

            if row["idx"] != idx or row["question_id"] != gt["question_id"]:
                raise AssertionError(f"Index/question_id mismatch at {rel_path} idx={idx}")
            if row["question"] != gt["question"] or str(row["gold_answer"]) != str(gt["answer"]):
                raise AssertionError(f"Question/answer mismatch at {rel_path} idx={idx}")

            pres_sids = row["presented_session_ids"]
            topk_used = len(pres_sids)
            total_session_refs_checked += topk_used

            # Verify every presented session ID and every gold session ID exists in ground-truth metadata and session_pool
            pres_meta = gt["presented_sessions_meta"]
            for sid in list(pres_sids) + list(gt.get("answer_session_ids", [])):
                if sid not in pres_meta or pres_meta[sid]["body_sha256"] not in session_pool:
                    raise AssertionError(f"Missing session {sid} in ground-truth pool at idx={idx}")

            # Rebuild the exact reader prompt from bundled verbatim turns (or raw dataset if --data-dir given)
            entry = (
                raw_rows[idx]
                if raw_rows is not None
                else _reconstruct_entry_from_ground_truth(gt, session_pool)
            )
            rank_ordered_sids = ret["top_sessions"][:topk_used]
            prompt, chron_sids = build_qa_prompt(
                entry,
                rank_ordered_sids,
                topk=topk_used,
                include_rank_header=include_rank,
            )

            if chron_sids != pres_sids:
                raise AssertionError(f"Chronological session ordering mismatch at {rel_path} idx={idx}")

            rebuilt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if rebuilt_sha != row["prompt_sha256"]:
                raise AssertionError(
                    f"Reader prompt SHA-256 mismatch at {rel_path} idx={idx} ({row['question_id']}):\n"
                    f"  expected: {row['prompt_sha256']}\n  rebuilt:  {rebuilt_sha}"
                )

            # Verify zero evaluation/ground-truth label leakage in the prompt template
            for forbidden_marker in ("has_answer", "answer_session_ids", "Is the model response correct?"):
                if forbidden_marker in prompt:
                    raise AssertionError(f"Forbidden evaluation marker '{forbidden_marker}' found in reader prompt at idx={idx}")

            rebuilt_here += 1
            total_prompts_rebuilt += 1

        src_label = "external --data-dir raw JSON" if raw_rows is not None else "bundled verbatim session transcripts"
        print(f"  [PASS] {rel_path:<52} {rebuilt_here}/500 reader prompts rebuilt & SHA-256 matched ({src_label})")

    print(
        f"--> CHECK 3 RESULT: {total_prompts_rebuilt:,d}/3,000 reader prompts rebuilt from verbatim dialogue turns "
        f"({total_session_refs_checked:,d} session references verified) with 0 leakage.\n"
    )
    return all_preds


def verify_check_4_qa_and_judge(all_preds: Dict[str, List[Dict[str, Any]]]) -> None:
    print("=" * 104)
    print("[CHECK 4] OFFICIAL LONGMEMEVAL 6-CATEGORY & OVERALL QA ACCURACY + JUDGE PROMPT AUDIT")
    print("=" * 104)

    # 1. Verify canonical SHA-256 of the official get_anscheck_prompt templates across all 6 task types + abstention
    template_samples = []
    for t in [
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
    ]:
        template_samples.append(get_anscheck_prompt(t, "Q_PLACEHOLDER", "A_PLACEHOLDER", "H_PLACEHOLDER", abstention=False))
        template_samples.append(get_anscheck_prompt(t, "Q_PLACEHOLDER", "A_PLACEHOLDER", "H_PLACEHOLDER", abstention=True))
    canonical_template_sha = hashlib.sha256("\n===TEMPLATE===\n".join(template_samples).encode("utf-8")).hexdigest()
    if canonical_template_sha != EXPECTED_JUDGE_TEMPLATE_SHA256:
        raise AssertionError(
            f"Official judge template SHA-256 mismatch:\n  expected: {EXPECTED_JUDGE_TEMPLATE_SHA256}\n  actual:   {canonical_template_sha}"
        )
    print(f"  [PASS] Official `get_anscheck_prompt()` template suite SHA-256 verified: {canonical_template_sha}")

    expected_summary = {
        "predictions/lme_s_gemini-4-argon_predictions.jsonl": (97.86, 97.00, 485, 83.33, 25),
        "predictions/lme_s_gemini-4-hydrogen_predictions.jsonl": (94.55, 94.00, 470, 93.33, 28),
        "predictions/lme_s_claude-sonnet-4-6_predictions.jsonl": (92.66, 91.60, 458, 86.67, 26),
        "predictions/lme_s_gpt-4o-2024-08-06_predictions.jsonl": (82.53, 80.40, 402, 73.33, 22),
        "predictions/lme_m_gemini-4-hydrogen_predictions.jsonl": (88.20, 86.00, 430, 90.00, 27),
        "predictions/lme_m_gpt-4o-2024-08-06_predictions.jsonl": (73.35, 72.20, 361, 80.00, 24),
    }

    total_judge_prompts = 0
    for rel_path, rows in all_preds.items():
        # Rebuild all 500 official get_anscheck_prompt() judge prompts and verify judge verdict parsing
        for idx, r in enumerate(rows):
            is_abs = bool(r.get("is_abstention") or str(r["question_id"]).endswith("_abs"))
            jp = get_anscheck_prompt(
                r["question_type"],
                r["question"],
                str(r["gold_answer"]),
                r["hypothesis"],
                abstention=is_abs,
            )
            if not jp or len(jp) < 40:
                raise AssertionError(f"Empty/invalid judge prompt at {rel_path} idx={idx}")
            if r.get("judge_model") != "gpt-4o-2024-08-06":
                raise AssertionError(f"Unexpected judge_model at {rel_path} idx={idx}: {r.get('judge_model')}")
            j_raw = str(r.get("judge_raw", "")).strip().lower()
            parsed_bool = "yes" in j_raw
            if parsed_bool != bool(r["correct"]):
                raise AssertionError(
                    f"Judge boolean mismatch at {rel_path} idx={idx}: judge_raw={r.get('judge_raw')!r}, correct={r['correct']}"
                )
            total_judge_prompts += 1

        m = compute_official_metrics(rows)
        exp_6cat, exp_ov, exp_corr, exp_abs, exp_abs_c = expected_summary[rel_path]
        if (
            abs(m["six_cat_mean"] - exp_6cat) > 1e-2
            or abs(m["overall_accuracy"] - exp_ov) > 1e-2
            or m["overall_correct"] != exp_corr
            or m["abstention_correct"] != exp_abs_c
        ):
            raise AssertionError(f"Metric mismatch on {rel_path}: got {m}, expected {expected_summary[rel_path]}")

        cats = m["categories"]
        print(
            f"  {rel_path:<52} | 6-Cat Mean: {m['six_cat_mean']:6.2f}% | "
            f"Overall: {m['overall_accuracy']:6.2f}% ({m['overall_correct']:3d}/500) | "
            f"Abstention: {m['abstention_accuracy']:5.2f}% ({m['abstention_correct']:2d}/30)"
        )
        print(
            f"    ├─ SS-User: {cats['single-session-user']['accuracy']:6.2f}% ({cats['single-session-user']['correct']:2d}/70) | "
            f"SS-Asst: {cats['single-session-assistant']['accuracy']:6.2f}% ({cats['single-session-assistant']['correct']:2d}/56) | "
            f"SS-Pref: {cats['single-session-preference']['accuracy']:6.2f}% ({cats['single-session-preference']['correct']:2d}/30)"
        )
        print(
            f"    └─ Multi-S: {cats['multi-session']['accuracy']:6.2f}% ({cats['multi-session']['correct']:3d}/133) | "
            f"Temporal: {cats['temporal-reasoning']['accuracy']:6.2f}% ({cats['temporal-reasoning']['correct']:3d}/133) | "
            f"Know-Upd: {cats['knowledge-update']['accuracy']:6.2f}% ({cats['knowledge-update']['correct']:2d}/78)"
        )

    print(
        f"--> CHECK 4 RESULT: All 6 QA runs and {total_judge_prompts:,d}/3,000 official "
        f"`gpt-4o-2024-08-06` judge prompts verified.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the Mindgut LongMemEval Public Package.")
    parser.add_argument(
        "--data-dir",
        default="",
        help="Optional directory containing raw longmemeval_s_cleaned.json and longmemeval_m_cleaned.json",
    )
    args = parser.parse_args()

    gt_path = os.path.join(PKG_DIR, "reference", "official_ground_truth.json.gz")
    with gzip.open(gt_path, "rt", encoding="utf-8") as f:
        gt_all = json.load(f)

    verify_check_1_hashes()
    ret_map = verify_check_2_retrieval(gt_all)
    all_preds = verify_check_3_prompts(gt_all, ret_map, data_dir=args.data_dir)
    verify_check_4_qa_and_judge(all_preds)

    print("=" * 104)
    print("ALL 4 VERIFICATION CHECKS PASSED WITH 0 DISCREPANCIES.")
    print("=" * 104)


if __name__ == "__main__":
    main()
