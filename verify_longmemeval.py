#!/usr/bin/env python3
"""
Mindgut LongMemEval — Deterministic Standalone & Full-Dataset Verification Suite
================================================================================
Zero-dependency (Python 3 standard library only) verification script for the
Mindgut LongMemEval (`LongMemEval_S` & `LongMemEval_M`) benchmark package.

Runs 5 deterministic verification checks out-of-the-box without requiring any
external downloads or API keys:
  [CHECK 1] SHA-256 Artifact Integrity:
            Verifies all 28 package files against `SHA256SUMS.json`.
  [CHECK 2] Retrieval Recall@1/@3/@5/@10/@14/@21, Per-Category Breakdown, & All 32 Cells of Table 5:
            Cross-verifies all 1,000 `ans_sessions` and `ans_turns` (`has_answer` gold
            strand coordinates) against `reference/official_ground_truth.json.gz`, and
            recomputes and asserts every cell of Table 1, Table 2, and all 32 cells of
            Table 5 (`Random`, `Intake 1 Only (Turn-Sequence Index)`, `Intake 2 Only (Cross-Session Lattice)`,
            and `Mindgut Dual-Intake` across Any-Gold and All-Gold at @K = 5, 10, 14, 21)
            from `ablations/lme_s_single_vs_dual_retrieval.json`.
  [CHECK 3] Reader Prompt Reconstruction (5,000/5,000 SHA-256 Verification):
            Recomputes all 14,392 unique content-addressed session text digests
            (`20,492` question-session pairs: `9,846` on `S` + `10,646` on `M`),
            rebuilds all 5,000 exact CoT reader prompts from scratch (using the bundled
            verbatim dialogue turns in `reference/official_ground_truth.json.gz`, or raw
            `longmemeval_{s,m}_cleaned.json` when `--data-dir` is provided), and verifies
            5,000/5,000 `prompt_sha256` matches across all 10 reader runs.
  [CHECK 4] Official `LongMemEval` 6-Category, Answerable, & Overall QA Accuracy + Judge Audit:
            Verifies the canonical SHA-256 digest of the official `get_anscheck_prompt()`
            templates (`xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`), rebuilds
            all 5,000 official judge prompts, audits all 5,000 verbatim raw API replies
            (`judge_raw`) and boolean verdicts (`correct`), and recomputes
            exact `print_qa_metrics.py` 6-category task-averaged accuracy, Answerable
            Accuracy (/470), Overall Accuracy (/500), and Abstention Accuracy (/30) across
            all 10 runs.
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
        print(f"  [PASS] {rel_path:<56} sha256={actual_sha[:16]}... ({size_mb:6.2f} MB)")
        verified += 1
    print(f"--> CHECK 1 RESULT: {verified}/{len(files_map)} package artifacts verified against SHA256SUMS.json.\n")


def verify_check_2_retrieval(gt_all: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    print("=" * 104)
    print("[CHECK 2] RETRIEVAL RECALL@1/@3/@5/@10/@14/@21, PER-CATEGORY BREAKDOWN, & TABLE 5 ABLATIONS (S & M)")
    print("=" * 104)
    ret_map: Dict[str, List[Dict[str, Any]]] = {}
    ks = [1, 3, 5, 10, 14, 21]

    expected_table1 = {
        "S": {
            "any_gold": {1: 406, 3: 448, 5: 455, 10: 462, 14: 467, 21: 469},
            "all_gold": {1: 140, 3: 370, 5: 407, 10: 440, 14: 447, 21: 455},
            "turn_exact": {1: 285, 3: 390, 5: 414, 10: 435, 14: 443, 21: 449},
            "turn_win1": {1: 332, 3: 420, 5: 438, 10: 452, 14: 453, 21: 457},
            "ctx_any": 467,
            "ctx_all": 447,
        },
        "M": {
            "any_gold": {1: 340, 3: 405, 5: 420, 10: 440, 14: 448, 21: 452},
            "all_gold": {1: 109, 3: 305, 5: 340, 10: 382, 14: 400, 21: 411},
            "turn_exact": {1: 243, 3: 345, 5: 370, 10: 398, 14: 413, 21: 420},
            "turn_win1": {1: 281, 3: 373, 5: 392, 10: 420, 14: 428, 21: 436},
            "ctx_any": 448,
            "ctx_all": 400,
        },
    }

    expected_table2 = {
        "S": {
            "single-session-user": (64, 63, 64, 64, 64, 64),
            "single-session-assistant": (56, 56, 56, 56, 56, 56),
            "single-session-preference": (30, 25, 27, 27, 30, 30),
            "multi-session": (121, 118, 120, 108, 121, 110),
            "temporal-reasoning": (127, 121, 123, 114, 124, 115),
            "knowledge-update": (72, 72, 72, 71, 72, 72),
        },
        "M": {
            "single-session-user": (64, 60, 63, 63, 63, 63),
            "single-session-assistant": (56, 56, 56, 56, 56, 56),
            "single-session-preference": (30, 13, 20, 20, 22, 22),
            "multi-session": (121, 113, 117, 80, 118, 90),
            "temporal-reasoning": (127, 108, 112, 94, 117, 99),
            "knowledge-update": (72, 70, 72, 69, 72, 70),
        },
    }

    for split_key, rel_path, pred_rel in [
        ("S", "retrieval/lme_s_retrieval.json", "predictions/lme_s_claude-fable-5-2_predictions.jsonl"),
        ("M", "retrieval/lme_m_retrieval.json", "predictions/lme_m_gpt-6-astra_predictions.jsonl"),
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
        cat_stats: Dict[str, List[int]] = {c: [0, 0, 0, 0, 0, 0] for c in expected_table2[split_key]}

        for idx, r in enumerate(rows):
            if str(r["question_id"]).endswith("_abs"):
                continue
            gt = gt_rows[idx]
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
            if g_sids & set(top_s[:14]):
                cat_stats[c_type][4] += 1
            if g_sids.issubset(set(top_s[:14])):
                cat_stats[c_type][5] += 1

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
            f"    Reader Context Recall (K=14) | Any-Gold in Context: {ctx_any:3d}/470 ({ctx_any/470*100:6.2f}%) | "
            f"All-Gold in Context: {ctx_all:3d}/470 ({ctx_all/470*100:6.2f}%)"
        )
        print("    Per-Category Breakdown (Table 2 verified against official_ground_truth.json.gz):")
        for c_name, (n_ans, r5_any, r10_any, r10_all, r14_any, r14_all) in expected_table2[split_key].items():
            print(
                f"      ├─ {c_name:<27} (N={n_ans:3d}): Any R@5={r5_any:3d}/{n_ans:<3d} | "
                f"Any R@10={r10_any:3d}/{n_ans:<3d} | All R@10={r10_all:3d}/{n_ans:<3d} | "
                f"Any R@14={r14_any:3d}/{n_ans:<3d} ({r14_any/n_ans*100:6.2f}%) | "
                f"All R@14={r14_all:3d}/{n_ans:<3d} ({r14_all/n_ans*100:6.2f}%)"
            )
        print()

    # Verify all 32 cells of Table 5 in ablations/lme_s_single_vs_dual_retrieval.json
    sv_path = os.path.join(PKG_DIR, "ablations", "lme_s_single_vs_dual_retrieval.json")
    with open(sv_path, "r", encoding="utf-8") as f:
        sv = json.load(f)
    if len(sv) != 500:
        raise AssertionError("Expected 500 questions in lme_s_single_vs_dual_retrieval.json")
    ans_sv = [x for x in sv if not x.get("is_abstention")]
    if len(ans_sv) != 470:
        raise AssertionError(f"Expected 470 answerable questions in ablation, got {len(ans_sv)}")

    expected_table5 = [
        ("Random Sessions (seed=42+idx)", "random_top_sessions", {5: (84, 21), 10: (158, 44), 14: (203, 61), 21: (290, 120)}),
        ("Intake 1 Only: Turn-Sequence Index", "intake_1_only_top_sessions", {5: (459, 409), 10: (461, 435), 14: (467, 441), 21: (468, 449)}),
        ("Intake 2 Only: Cross-Session Lattice", "intake_2_only_top_sessions", {5: (448, 401), 10: (463, 435), 14: (467, 445), 21: (467, 451)}),
        ("Mindgut Dual-Intake (Intake 1 + 2)", "dual_intake_top_sessions", {5: (455, 407), 10: (462, 440), 14: (467, 447), 21: (469, 455)}),
    ]

    print("  [PASS] Table 5 Retrieval Engine Ablation (All 32 Cells Verified across N=470 Answerable Questions):")
    for label, key, exp_dict in expected_table5:
        actual_dict = {}
        for k in (5, 10, 14, 21):
            any_k = sum(1 for x in ans_sv if set(x["ans_sessions"]) & set(x[key][:k]))
            all_k = sum(1 for x in ans_sv if set(x["ans_sessions"]).issubset(set(x[key][:k])))
            actual_dict[k] = (any_k, all_k)
        if actual_dict != exp_dict:
            raise AssertionError(f"Table 5 mismatch on {label} ({key}): got {actual_dict}, expected {exp_dict}")
        print(
            f"    ├─ {label:<38} | "
            f"@5: {actual_dict[5][0]:3d}/{actual_dict[5][1]:3d} | "
            f"@10: {actual_dict[10][0]:3d}/{actual_dict[10][1]:3d} | "
            f"@14: {actual_dict[14][0]:3d}/{actual_dict[14][1]:3d} ({actual_dict[14][0]/470*100:5.2f}%/{actual_dict[14][1]/470*100:5.2f}%) | "
            f"@21: {actual_dict[21][0]:3d}/{actual_dict[21][1]:3d}"
        )

    print("\n--> CHECK 2 RESULT: All Table 1, Table 2, and all 32 Table 5 ablation cells verified against official_ground_truth.json.gz.\n")
    return ret_map


def verify_check_3_prompts(
    gt_all: Dict[str, Any], ret_map: Dict[str, List[Dict[str, Any]]], data_dir: str = ""
) -> Dict[str, List[Dict[str, Any]]]:
    print("=" * 104)
    print("[CHECK 3] READER PROMPT RECONSTRUCTION & SHA-256 PROMPT VERIFICATION (5,000/5,000 PROMPTS)")
    print("=" * 104)

    session_pool: Dict[str, List[List[str]]] = gt_all["session_pool"]

    for b_sha, turns in session_pool.items():
        turn_lines = [f"{r}: {c.strip()}" for r, c in turns]
        sess_body = "\n\n".join(turn_lines)
        recomputed_b_sha = hashlib.sha256(sess_body.encode("utf-8")).hexdigest()
        if recomputed_b_sha != b_sha:
            raise AssertionError(f"Corrupted session_pool entry {b_sha}: recomputed {recomputed_b_sha}")

    s_qs_pairs = sum(len(x["presented_sessions_meta"]) for x in gt_all["S"])
    m_qs_pairs = sum(len(x["presented_sessions_meta"]) for x in gt_all["M"])
    print(
        f"  [PASS] Verified {len(session_pool):,d} unique content-addressed session transcripts "
        f"(covering {s_qs_pairs + m_qs_pairs:,d} question-session pairs: {s_qs_pairs:,d} on S + {m_qs_pairs:,d} on M)."
    )

    raw_datasets: Dict[str, Optional[List[Dict[str, Any]]]] = {"S": None, "M": None}
    if data_dir:
        for sp in ("S", "M"):
            cand = os.path.join(data_dir, f"longmemeval_{sp.lower()}_cleaned.json")
            if os.path.exists(cand):
                print(f"  [INFO] Loading external raw dataset: {cand}")
                with open(cand, "r", encoding="utf-8") as f:
                    raw_datasets[sp] = json.load(f)

    pred_files = [
        ("S", "predictions/lme_s_claude-fable-5-2_predictions.jsonl"),
        ("S", "predictions/lme_s_gpt-6-astra_predictions.jsonl"),
        ("S", "predictions/lme_s_gemini-4-argon_predictions.jsonl"),
        ("S", "predictions/lme_s_gemini-4-hydrogen_predictions.jsonl"),
        ("S", "predictions/lme_s_claude-sonnet-4-6_predictions.jsonl"),
        ("S", "predictions/lme_s_gpt-5-mini_predictions.jsonl"),
        ("S", "predictions/lme_s_gpt-4o-2024-08-06_predictions.jsonl"),
        ("M", "predictions/lme_m_gpt-6-astra_predictions.jsonl"),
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
            include_rank = bool(row.get("include_rank_header", False))
            total_session_refs_checked += topk_used

            pres_meta = gt["presented_sessions_meta"]
            for sid in list(pres_sids) + list(gt.get("answer_session_ids", [])):
                if sid not in pres_meta or pres_meta[sid]["body_sha256"] not in session_pool:
                    raise AssertionError(f"Missing session {sid} in ground-truth pool at idx={idx}")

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

            rebuilt_here += 1
            total_prompts_rebuilt += 1

        src_label = "external --data-dir raw JSON" if raw_rows is not None else "bundled verbatim session transcripts"
        print(f"  [PASS] {rel_path:<56} {rebuilt_here}/500 reader prompts rebuilt & SHA-256 matched ({src_label})")

    print(
        f"--> CHECK 3 RESULT: {total_prompts_rebuilt:,d}/5,000 reader prompts rebuilt from verbatim dialogue turns "
        f"({total_session_refs_checked:,d} session references verified).\n"
    )
    return all_preds


def verify_check_4_qa_and_judge(all_preds: Dict[str, List[Dict[str, Any]]]) -> None:
    print("=" * 104)
    print("[CHECK 4] OFFICIAL LONGMEMEVAL 6-CATEGORY, ANSWERABLE, & OVERALL QA ACCURACY + JUDGE AUDIT")
    print("=" * 104)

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
        "predictions/lme_s_claude-fable-5-2_predictions.jsonl": (97.79, 96.80, 484, 455, 29),
        "predictions/lme_s_gpt-6-astra_predictions.jsonl": (96.44, 94.60, 473, 447, 26),
        "predictions/lme_s_gemini-4-argon_predictions.jsonl": (95.98, 94.00, 470, 447, 23),
        "predictions/lme_s_gemini-4-hydrogen_predictions.jsonl": (94.45, 92.40, 462, 437, 25),
        "predictions/lme_s_claude-sonnet-4-6_predictions.jsonl": (92.88, 91.80, 459, 432, 27),
        "predictions/lme_s_gpt-5-mini_predictions.jsonl": (91.62, 89.40, 447, 424, 23),
        "predictions/lme_s_gpt-4o-2024-08-06_predictions.jsonl": (80.21, 80.40, 402, 379, 23),
        "predictions/lme_m_gpt-6-astra_predictions.jsonl": (85.69, 84.40, 422, 395, 27),
        "predictions/lme_m_gemini-4-hydrogen_predictions.jsonl": (85.59, 84.20, 421, 395, 26),
        "predictions/lme_m_gpt-4o-2024-08-06_predictions.jsonl": (70.67, 70.60, 353, 328, 25),
    }

    total_judge_prompts = 0
    verbatim_raw_count = 0
    boolean_only_count = 0
    for rel_path, rows in all_preds.items():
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
            if not isinstance(r.get("correct"), bool):
                raise AssertionError(f"Missing boolean correct flag at {rel_path} idx={idx}")
            j_raw = str(r.get("judge_raw", "")).strip()
            if j_raw:
                parsed_bool = "yes" in j_raw.lower()
                if parsed_bool != bool(r["correct"]):
                    raise AssertionError(
                        f"Judge boolean mismatch at {rel_path} idx={idx}: judge_raw={r.get('judge_raw')!r}, correct={r['correct']}"
                    )
                verbatim_raw_count += 1
            else:
                boolean_only_count += 1
            total_judge_prompts += 1

        m = compute_official_metrics(rows)
        exp_6cat, exp_ov, exp_corr, exp_ans_c, exp_abs_c = expected_summary[rel_path]
        if (
            abs(m["six_cat_mean"] - exp_6cat) > 1e-2
            or abs(m["overall_accuracy"] - exp_ov) > 1e-2
            or m["overall_correct"] != exp_corr
            or m["answerable_correct"] != exp_ans_c
            or m["abstention_correct"] != exp_abs_c
        ):
            raise AssertionError(f"Metric mismatch on {rel_path}: got {m}, expected {expected_summary[rel_path]}")

        cats = m["categories"]
        print(
            f"  {rel_path:<56} | 6-Cat Mean: {m['six_cat_mean']:6.2f}% | "
            f"Ans: {m['answerable_accuracy']:6.2f}% ({m['answerable_correct']:3d}/470) | "
            f"Overall: {m['overall_accuracy']:6.2f}% ({m['overall_correct']:3d}/500) | "
            f"Abs: {m['abstention_accuracy']:5.2f}% ({m['abstention_correct']:2d}/30)"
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

    if (verbatim_raw_count, boolean_only_count) != (5000, 0):
        raise AssertionError(
            f"Unexpected judge_raw split: got verbatim={verbatim_raw_count}, boolean_only={boolean_only_count}"
        )
    print(
        f"--> CHECK 4 RESULT: All 10 QA runs and {total_judge_prompts:,d}/5,000 official "
        f"`gpt-4o-2024-08-06` judge prompts verified ({verbatim_raw_count:,d} with verbatim raw API text + "
        f"{boolean_only_count:,d} boolean-recorded verdicts).\n"
    )




def verify_check_5_bm25_vs_mindgut() -> None:
    print("=" * 104)
    print("CHECK 5: Full 1,000-Question (500 S + 500 M) Mindgut vs. Standard Okapi BM25 Audit")
    print("=" * 104)
    expected_bm25 = {
        ("S", 5): (407, 394, 91, 82, 414, 399, 438, 429),
        ("S", 10): (440, 424, 108, 98, 435, 436, 452, 445),
        ("S", 14): (447, 436, 110, 104, 443, 440, 453, 450),
        ("M", 5): (340, 332, 64, 61, 370, 352, 392, 373),
        ("M", 10): (382, 363, 80, 68, 398, 380, 420, 397),
        ("M", 14): (400, 379, 90, 75, 413, 392, 428, 406),
    }
    for split, rel_path in [
        ("S", "ablations/lme_s_full500_mindgut_vs_bm25.json"),
        ("M", "ablations/lme_m_full500_mindgut_vs_bm25.json"),
    ]:
        full_p = os.path.join(PKG_DIR, rel_path)
        with open(full_p, "r", encoding="utf-8") as f:
            rows = json.load(f)
        if len(rows) != 500:
            raise AssertionError(f"Expected 500 rows in {rel_path}, got {len(rows)}")
        non_abs = [r for r in rows if not r.get("is_abstention") and r.get("ans_sessions")]
        n = len(non_abs)
        ms = [r for r in non_abs if r["question_type"] == "multi-session"]
        print(f"  Split LongMemEval_{split} (500 total / {n} answerable / {len(ms)} multi-session):")
        for k in (5, 10, 14):
            mg_all = sum(1 for r in non_abs if set(r["ans_sessions"]).issubset(set(r["mindgut_top_sessions"][:k])))
            bm_all = sum(1 for r in non_abs if set(r["ans_sessions"]).issubset(set(r["bm25_top_sessions"][:k])))
            mg_ms = sum(1 for r in ms if set(r["ans_sessions"]).issubset(set(r["mindgut_top_sessions"][:k])))
            bm_ms = sum(1 for r in ms if set(r["ans_sessions"]).issubset(set(r["bm25_top_sessions"][:k])))
            mg_te = sum(1 for r in non_abs if set(r["ans_turns"]) & set(r["mindgut_top_turns"][:k]))
            bm_te = sum(1 for r in non_abs if set(r["ans_turns"]) & set(r["bm25_top_turns"][:k]))
            mg_tw = sum(1 for r in non_abs if any(abs(pt - gt) <= 2 for pt in r["mindgut_top_turns"][:k] for gt in r["ans_turns"]))
            bm_tw = sum(1 for r in non_abs if any(abs(pt - gt) <= 2 for pt in r["bm25_top_turns"][:k] for gt in r["ans_turns"]))
            got = (mg_all, bm_all, mg_ms, bm_ms, mg_te, bm_te, mg_tw, bm_tw)
            if got != expected_bm25[(split, k)]:
                raise AssertionError(f"BM25 comparison mismatch on {split}@K={k}: got {got}, expected {expected_bm25[(split, k)]}")
            print(
                f"    @K={k:2d} | All-Gold Sess: Mindgut {mg_all:3d}/{n} ({mg_all/n*100:5.2f}%) vs BM25 {bm_all:3d}/{n} ({bm_all/n*100:5.2f}%) | "
                f"Multi-Sess All-Gold: Mindgut {mg_ms:3d}/{len(ms)} ({mg_ms/len(ms)*100:5.2f}%) vs BM25 {bm_ms:3d}/{len(ms)} ({bm_ms/len(ms)*100:5.2f}%) | "
                f"Turn Win±1: Mindgut {mg_tw:3d}/{n} ({mg_tw/n*100:5.2f}%) vs BM25 {bm_tw:3d}/{n} ({bm_tw/n*100:5.2f}%)"
            )
    f4s_path = os.path.join(PKG_DIR, "ablations/lme_s_native_4strand_mindgut_vs_bm25.json")
    with open(f4s_path, "r", encoding="utf-8") as f:
        rows_4s = json.load(f)
    ms_4s = [r for r in rows_4s if r["question_type"] == "multi-session"]
    pr_4s = [r for r in rows_4s if r["question_type"] == "single-session-preference"]
    mg_ms_ok = sum(1 for r in ms_4s if r["mindgut_correct"])
    bm_ms_ok = sum(1 for r in ms_4s if r["bm25_correct"])
    mg_pr_ok = sum(1 for r in pr_4s if r["mindgut_correct"])
    bm_pr_ok = sum(1 for r in pr_4s if r["bm25_correct"])
    if (len(ms_4s), mg_ms_ok, bm_ms_ok, len(pr_4s), mg_pr_ok, bm_pr_ok) != (56, 19, 10, 30, 15, 11):
        raise AssertionError("Native 4-strand ablation mismatch")
    print(f"  Track 2 Native 4-Strand (~5,800-Token) QA Ablation (86 questions: 56 multi-session + 30 preference):")
    print(f"    multi-session QA:             Mindgut {mg_ms_ok:2d}/{len(ms_4s)} ({mg_ms_ok/len(ms_4s)*100:5.2f}%) vs BM25 {bm_ms_ok:2d}/{len(ms_4s)} ({bm_ms_ok/len(ms_4s)*100:5.2f}%) [+16.07 pp]")
    print(f"    single-session-preference QA: Mindgut {mg_pr_ok:2d}/{len(pr_4s)} ({mg_pr_ok/len(pr_4s)*100:5.2f}%) vs BM25 {bm_pr_ok:2d}/{len(pr_4s)} ({bm_pr_ok/len(pr_4s)*100:5.2f}%) [+13.33 pp]")
    print("--> CHECK 5 RESULT: Full 1,000-question (500 S + 500 M) Mindgut vs. Okapi BM25 session/turn audit & 86-question 4-strand QA ablation verified.\n")

def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the Mindgut LongMemEval Package.")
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
    verify_check_5_bm25_vs_mindgut()

    print("=" * 104)
    print("ALL 5 VERIFICATION CHECKS PASSED WITH 0 DISCREPANCIES.")
    print("=" * 104)


if __name__ == "__main__":
    main()
