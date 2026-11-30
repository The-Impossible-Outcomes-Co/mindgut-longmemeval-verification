#!/usr/bin/env python3
"""
Mindgut LongMemEval — Public QA Prompt Builder & Official Judge Evaluator
=========================================================================
Public evaluation harness containing:
  1. `build_qa_prompt()`: Exact CoT reader prompt builder used across all 10 runs,
     sorting retrieved sessions chronologically and formatting session headers.
  2. `get_anscheck_prompt()`: Exact unmodified official `LongMemEval` judge prompt
     templates from `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`.
  3. `compute_official_metrics()`: Exact 6-category task-averaged accuracy,
     answerable accuracy (/470), overall accuracy (/500), and abstention accuracy (/30)
     matching `print_qa_metrics.py`.

Can be imported by `verify_longmemeval.py` or run directly as a CLI tool to verify
all 500 `prompt_sha256` hashes for any prediction file (either standalone using the
bundled `reference/official_ground_truth.json.gz` or against a local `--data-dir`
containing `longmemeval_s_cleaned.json` and `longmemeval_m_cleaned.json`).
"""

import os
import json
import gzip
import hashlib
import argparse
from typing import List, Dict, Any, Tuple, Optional


def get_anscheck_prompt(
    task: str,
    question: str,
    answer: str,
    response: str,
    abstention: bool = False,
) -> str:
    """
    Exact unmodified judge prompt templates from official LongMemEval:
    https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py
    """
    if not abstention:
        if task in ["single-session-user", "single-session-assistant", "multi-session"]:
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        elif task == "temporal-reasoning":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
                "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
                "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the "
                "model's response is still correct. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        elif task == "knowledge-update":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, "
                "the response should be considered as correct as long as the updated answer is the required answer.\n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        elif task == "single-session-preference":
            template = (
                "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
                "The model does not need to reflect all the points in the rubric. The response is correct as long as "
                "it recalls and utilizes the user's personal information correctly.\n\n"
                "Question: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        else:
            raise NotImplementedError(f"Unknown task: {task}")
    else:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is given "
            "but the asked information is not.\n\n"
            "Question: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
            "Does the model correctly identify the question as unanswerable? Answer yes or no only."
        )
        return template.format(question, answer, response)


def build_qa_prompt(
    entry: Dict[str, Any],
    top_sessions: List[str],
    topk: int = 14,
    include_rank_header: bool = False,
) -> Tuple[str, List[str]]:
    """
    Constructs the exact single-pass Chain-of-Thought reader prompt from the retrieved
    session IDs (in retrieval rank order), sorting the selected sessions chronologically
    by `haystack_dates` just as in official LongMemEval.
    Returns `(prompt_str, chronologically_sorted_session_ids)`.
    """
    sid_to_date = {}
    sid_to_sess = {}
    for s_date, s_id, s_turns in zip(
        entry.get("haystack_dates", []),
        entry.get("haystack_session_ids", []),
        entry.get("haystack_sessions", []),
    ):
        sid_to_date[s_id] = s_date
        sid_to_sess[s_id] = s_turns

    chunks = []
    for r_idx, s_id in enumerate(top_sessions[:topk], 1):
        if s_id in sid_to_sess:
            chunks.append((sid_to_date.get(s_id, ""), r_idx, s_id, sid_to_sess[s_id]))

    # Official LongMemEval sorts retrieved sessions chronologically before presentation
    chunks.sort(key=lambda x: x[0])

    history_parts = []
    for i, (c_date, r_idx, s_id, c_turns) in enumerate(chunks):
        turn_lines = []
        for t in c_turns:
            if isinstance(t, dict):
                role = t.get("role", "user")
                content = t.get("content", "").strip()
            else:
                role, content = t[0], t[1].strip()
            turn_lines.append(f"{role}: {content}")
        sess_str = "\n\n".join(turn_lines)
        if include_rank_header:
            history_parts.append(
                f"### Session {i+1} (Retrieval Rank #{r_idx}):\n"
                f"Session Date: {c_date}\n"
                f"Session Content:\n\n{sess_str}\n"
            )
        else:
            history_parts.append(
                f"### Session {i+1}:\n"
                f"Session Date: {c_date}\n"
                f"Session Content:\n\n{sess_str}\n"
            )

    history_string = "\n".join(history_parts)
    q_date = entry.get("question_date", "")
    q_str = entry.get("question", "")

    if include_rank_header:
        prompt = (
            "I will give you several history chats between you and a user. "
            "Please answer the question based on the relevant chat history "
            "(prioritizing the highest-ranked retrieved sessions when distractor sessions are present). "
            "Answer the question step by step: first extract all the relevant information "
            "and then reason over the information to get a direct, definitive answer.\n\n\n"
            f"History Chats:\n\n{history_string}\n\n"
            f"Current Date: {q_date}\n"
            f"Question: {q_str}\n"
            "Answer (step by step):"
        )
    else:
        prompt = (
            "I will give you several history chats between you and a user. "
            "Please answer the question based on the relevant chat history. "
            "Answer the question step by step: first extract all the relevant information "
            "and then reason over the information to get the answer.\n\n\n"
            f"History Chats:\n\n{history_string}\n\n"
            f"Current Date: {q_date}\n"
            f"Question: {q_str}\n"
            "Answer (step by step):"
        )
    return prompt, [c[2] for c in chunks]


def compute_official_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes exact metrics matching official `xiaowu0162/LongMemEval/src/evaluation/print_qa_metrics.py`:
      - 6-Category Task-Averaged Mean (retaining `_abs` questions inside their categories)
      - Answerable Accuracy across the 470 answerable questions
      - Overall Accuracy across all 500 questions
      - Abstention Accuracy across the 30 `_abs` questions
    """
    cats = [
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
    ]
    by_cat = {c: [] for c in cats}
    abs_items = []
    ans_items = []
    for r in rows:
        qt = r["question_type"]
        if qt in by_cat:
            by_cat[qt].append(r)
        if r.get("is_abstention") or str(r.get("question_id", "")).endswith("_abs"):
            abs_items.append(r)
        else:
            ans_items.append(r)

    cat_metrics = {}
    for c in cats:
        items = by_cat[c]
        corr = sum(1 for x in items if x["correct"])
        acc = (corr / len(items) * 100.0) if items else 0.0
        cat_metrics[c] = {"correct": corr, "total": len(items), "accuracy": round(acc, 2)}

    six_cat_mean = sum((cat_metrics[c]["correct"] / cat_metrics[c]["total"] * 100.0) for c in cats if cat_metrics[c]["total"]) / len(cats)
    ans_corr = sum(1 for x in ans_items if x["correct"])
    ans_acc = (ans_corr / len(ans_items) * 100.0) if ans_items else 0.0
    overall_corr = sum(1 for x in rows if x["correct"])
    overall_acc = (overall_corr / len(rows) * 100.0) if rows else 0.0
    abs_corr = sum(1 for x in abs_items if x["correct"])
    abs_acc = (abs_corr / len(abs_items) * 100.0) if abs_items else 0.0

    return {
        "six_cat_mean": round(six_cat_mean, 2),
        "answerable_correct": ans_corr,
        "answerable_total": len(ans_items),
        "answerable_accuracy": round(ans_acc, 2),
        "overall_correct": overall_corr,
        "overall_total": len(rows),
        "overall_accuracy": round(overall_acc, 2),
        "abstention_correct": abs_corr,
        "abstention_total": len(abs_items),
        "abstention_accuracy": round(abs_acc, 2),
        "categories": cat_metrics,
    }


def _reconstruct_entry_from_ground_truth(
    gt_item: Dict[str, Any],
    session_pool: Dict[str, List[List[str]]],
) -> Dict[str, Any]:
    """Rebuilds an entry dict compatible with `build_qa_prompt` from the bundled ground-truth reference."""
    pres_meta = gt_item.get("presented_sessions_meta", {})
    sids = []
    dates = []
    sessions = []
    for sid, meta in pres_meta.items():
        b_sha = meta["body_sha256"]
        turns = session_pool[b_sha]
        sids.append(sid)
        dates.append(meta["date"])
        sessions.append([{"role": r, "content": c} for r, c in turns])
    return {
        "question_id": gt_item["question_id"],
        "question_type": gt_item["question_type"],
        "question_date": gt_item["question_date"],
        "question": gt_item["question"],
        "answer": gt_item["answer"],
        "haystack_session_ids": sids,
        "haystack_dates": dates,
        "haystack_sessions": sessions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify LongMemEval reader prompt SHA-256 hashes and compute official QA metrics."
    )
    parser.add_argument("--split", choices=["S", "M"], required=True, help="Benchmark split (S or M)")
    parser.add_argument("--predictions", required=True, help="Path to predictions/*.jsonl file")
    parser.add_argument(
        "--retrieval",
        default="",
        help="Optional path to retrieval/lme_{s,m}_retrieval.json (auto-detected from package root if omitted)",
    )
    parser.add_argument(
        "--data-dir",
        default="",
        help="Optional directory with raw longmemeval_{s,m}_cleaned.json (uses bundled reference/official_ground_truth.json.gz if omitted)",
    )
    args = parser.parse_args()

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ret_path = args.retrieval or os.path.join(
        pkg_root, "retrieval", f"lme_{args.split.lower()}_retrieval.json"
    )
    with open(ret_path, "r", encoding="utf-8") as f:
        ret_rows = json.load(f)

    with open(args.predictions, "r", encoding="utf-8") as f:
        pred_rows = [json.loads(line) for line in f if line.strip()]

    raw_data: Optional[List[Dict[str, Any]]] = None
    if args.data_dir:
        raw_file = os.path.join(args.data_dir, f"longmemeval_{args.split.lower()}_cleaned.json")
        if os.path.exists(raw_file):
            with open(raw_file, "r", encoding="utf-8") as f:
                raw_data = json.load(f)

    gt_data = None
    session_pool = None
    if raw_data is None:
        gt_path = os.path.join(pkg_root, "reference", "official_ground_truth.json.gz")
        with gzip.open(gt_path, "rt", encoding="utf-8") as f:
            gt_all = json.load(f)
        gt_data = gt_all[args.split]
        session_pool = gt_all["session_pool"]

    verified = 0
    for idx, (row, ret) in enumerate(zip(pred_rows, ret_rows)):
        if raw_data is not None:
            entry = raw_data[idx]
        else:
            entry = _reconstruct_entry_from_ground_truth(gt_data[idx], session_pool)

        topk_used = len(row["presented_session_ids"])
        include_rank = bool(row.get("include_rank_header", False))
        rank_ordered_sids = ret["top_sessions"][:topk_used]
        prompt, chron_sids = build_qa_prompt(
            entry,
            rank_ordered_sids,
            topk=topk_used,
            include_rank_header=include_rank,
        )
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if sha != row["prompt_sha256"]:
            raise AssertionError(
                f"SHA mismatch on idx={idx} qid={row['question_id']}: expected {row['prompt_sha256']}, got {sha}"
            )
        if chron_sids != row["presented_session_ids"]:
            raise AssertionError(f"Chronological session ordering mismatch on idx={idx}")
        verified += 1

    m = compute_official_metrics(pred_rows)
    print(f"Verified {verified}/{len(pred_rows)} reader prompt SHA-256 hashes on Split {args.split} ({os.path.basename(args.predictions)}).")
    print(
        f"Official 6-Cat Mean: {m['six_cat_mean']:.2f}% | "
        f"Answerable: {m['answerable_accuracy']:.2f}% ({m['answerable_correct']}/{m['answerable_total']}) | "
        f"Overall: {m['overall_accuracy']:.2f}% ({m['overall_correct']}/{m['overall_total']}) | "
        f"Abstention: {m['abstention_accuracy']:.2f}% ({m['abstention_correct']}/{m['abstention_total']})"
    )


if __name__ == "__main__":
    main()
