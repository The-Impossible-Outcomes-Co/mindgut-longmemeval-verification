#!/usr/bin/env python3
"""
Standalone Zero-Dependency Local Web Server for the Mindgut LongMemEval Arena
=============================================================================
Run:
  python3 live_arena.py --port 8090
Then open http://localhost:8090 in your browser to browse all 1,000 questions
(500 LongMemEval_S + 500 LongMemEval_M), inspect all 14,392 verbatim dialogue
sessions (with gold evidence sessions and gold `has_answer` turns highlighted),
verify all 5,000 reader prompt SHA-256 hashes in real time, and compare all
10 reader model runs and official gpt-4o-2024-08-06 verdicts side by side.
"""
import os, sys, json, gzip, hashlib, time, argparse
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PKG_DIR, "harness"))
from evaluate_qa_and_judge import build_qa_prompt, _reconstruct_entry_from_ground_truth

print("Loading LongMemEval verification package into memory...", flush=True)
with gzip.open(os.path.join(PKG_DIR, "reference", "official_ground_truth.json.gz"), "rt", encoding="utf-8") as f:
    GT = json.load(f)

RET = {}
for sp in ("S", "M"):
    with open(os.path.join(PKG_DIR, "retrieval", f"lme_{sp.lower()}_retrieval.json"), "r", encoding="utf-8") as f:
        RET[sp] = json.load(f)

PREDS = {"S": {}, "M": {}}
for sp, mp in [
    (
        "S",
        {
            "claude-fable-5-2": "lme_s_claude-fable-5-2_predictions.jsonl",
            "gpt-6-astra": "lme_s_gpt-6-astra_predictions.jsonl",
            "gemini-4-argon": "lme_s_gemini-4-argon_predictions.jsonl",
            "gemini-4-hydrogen": "lme_s_gemini-4-hydrogen_predictions.jsonl",
            "claude-sonnet-4-6": "lme_s_claude-sonnet-4-6_predictions.jsonl",
            "gpt-5-mini": "lme_s_gpt-5-mini_predictions.jsonl",
            "gpt-4o-2024-08-06": "lme_s_gpt-4o-2024-08-06_predictions.jsonl",
        },
    ),
    (
        "M",
        {
            "gpt-6-astra": "lme_m_gpt-6-astra_predictions.jsonl",
            "gemini-4-hydrogen": "lme_m_gemini-4-hydrogen_predictions.jsonl",
            "gpt-4o-2024-08-06": "lme_m_gpt-4o-2024-08-06_predictions.jsonl",
        },
    ),
]:
    for m_name, fn in mp.items():
        with open(os.path.join(PKG_DIR, "predictions", fn), "r", encoding="utf-8") as f:
            PREDS[sp][m_name] = [json.loads(line) for line in f if line.strip()]


class ArenaHandler(BaseHTTPRequestHandler):
    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/longmemeval", "/longmemeval/"):
            html_path = os.path.join(PKG_DIR, "arena.html")
            with open(html_path, "rb") as fh:
                body = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path in ("/blind", "/blind/", "/blind_verifier_widget.html"):
            html_path = os.path.join(PKG_DIR, "blind_verifier_widget.html")
            with open(html_path, "rb") as fh:
                body = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/longmemeval/whitepaper.pdf":
            pdf_path = os.path.join(PKG_DIR, "MINDGUT_LONGMEMEVAL_WHITEPAPER.pdf")
            body = open(pdf_path, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/longmemeval/index":
            qs = parse_qs(parsed.query)
            sp = (qs.get("split", ["S"])[0] or "S").upper()
            items = []
            for idx, gt in enumerate(GT[sp]):
                ret = RET[sp][idx]
                verdicts = {
                    m: {"correct": bool(rows[idx]["correct"]), "judge_raw": rows[idx].get("judge_raw", "")}
                    for m, rows in PREDS[sp].items()
                }
                items.append({
                    "idx": idx,
                    "question_id": gt["question_id"],
                    "question_type": gt["question_type"],
                    "question_date": gt.get("question_date", ""),
                    "question": gt["question"],
                    "answer": gt["answer"],
                    "is_abstention": str(gt["question_id"]).endswith("_abs"),
                    "elapsed_sec": ret.get("elapsed_sec", 0.0),
                    "verdicts": verdicts,
                })
            self._send_json({"split": sp, "total": len(items), "models": list(PREDS[sp].keys()), "items": items})
            return
        if parsed.path.startswith("/api/longmemeval/question/"):
            parts = parsed.path.strip("/").split("/")
            sp, idx = parts[-2].upper(), int(parts[-1])
            gt = GT[sp][idx]
            ret = RET[sp][idx]
            primary = "claude-fable-5-2" if sp == "S" else "gpt-6-astra"
            pr = PREDS[sp][primary][idx]
            topk_used = len(pr["presented_session_ids"])
            entry = _reconstruct_entry_from_ground_truth(gt, GT["session_pool"])
            prompt, chron_sids = build_qa_prompt(
                entry, ret["top_sessions"][:topk_used], topk=topk_used, include_rank_header=False
            )
            rebuilt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            gold_set = set(gt.get("answer_session_ids", []))
            gold_turn_pairs = set(tuple(p) for p in gt.get("ans_session_turn_pairs", []))
            rank_map = {sid: r_i + 1 for r_i, sid in enumerate(ret["top_sessions"][:topk_used])}
            cards = []
            for c_i, sid in enumerate(chron_sids, 1):
                meta = gt["presented_sessions_meta"][sid]
                turns = GT["session_pool"][meta["body_sha256"]]
                cards.append({
                    "chron_index": c_i,
                    "retrieval_rank": rank_map.get(sid, c_i),
                    "session_id": sid,
                    "date": meta["date"],
                    "is_gold": sid in gold_set,
                    "num_turns": len(turns),
                    "turns": [
                        {"role": r, "content": c, "has_answer": (sid, t_idx) in gold_turn_pairs}
                        for t_idx, (r, c) in enumerate(turns)
                    ],
                })
            m_out = {}
            for m, rows in PREDS[sp].items():
                r_m = rows[idx]
                inc_rank = bool(r_m.get("include_rank_header", False))
                p_m, _ = build_qa_prompt(
                    entry, ret["top_sessions"][:len(r_m["presented_session_ids"])],
                    topk=len(r_m["presented_session_ids"]), include_rank_header=inc_rank
                )
                sha_m = hashlib.sha256(p_m.encode("utf-8")).hexdigest()
                m_out[m] = {
                    "reader_model": r_m.get("reader_model", m),
                    "hypothesis": r_m.get("hypothesis", ""),
                    "judge_raw": r_m.get("judge_raw", ""),
                    "correct": bool(r_m.get("correct")),
                    "prompt_sha256": r_m.get("prompt_sha256", ""),
                    "sha256_match": sha_m == r_m.get("prompt_sha256", ""),
                }
            all_models_match = all(v["sha256_match"] for v in m_out.values())
            self._send_json({
                "split": sp,
                "idx": idx,
                "question_id": gt["question_id"],
                "question_type": gt["question_type"],
                "question_date": gt.get("question_date", ""),
                "question": gt["question"],
                "gold_answer": gt["answer"],
                "retrieval": {
                    "elapsed_sec": ret.get("elapsed_sec", 0.0),
                    "any_gold_in_reader_context": bool(pr.get("any_gold_in_reader_context")),
                    "all_gold_in_reader_context": bool(pr.get("all_gold_in_reader_context")),
                },
                "rebuilt_prompt_sha256": rebuilt_sha,
                "sha256_match": all_models_match,
                "models_verified_count": len(m_out),
                "rebuilt_prompt_chars": len(prompt),
                "rebuilt_prompt": prompt,
                "presented_sessions": cards,
                "model_outputs": m_out,
            })
            return
        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/longmemeval/verify_all":
            t0 = time.time()
            verified_prompts = 0
            for sp in ("S", "M"):
                for idx in range(500):
                    gt = GT[sp][idx]
                    ret = RET[sp][idx]
                    entry = _reconstruct_entry_from_ground_truth(gt, GT["session_pool"])
                    for m_name, rows in PREDS[sp].items():
                        r_m = rows[idx]
                        topk_used = len(r_m["presented_session_ids"])
                        inc_rank = bool(r_m.get("include_rank_header", False))
                        prompt, _ = build_qa_prompt(
                            entry, ret["top_sessions"][:topk_used], topk=topk_used, include_rank_header=inc_rank
                        )
                        rebuilt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                        if rebuilt_sha != r_m["prompt_sha256"]:
                            self._send_json({"ok": False, "error": f"Mismatch at {sp} {idx} {m_name}"}, 500)
                            return
                        verified_prompts += 1
            elapsed_ms = round((time.time() - t0) * 1000, 1)
            self._send_json({
                "ok": True,
                "verified_prompts": verified_prompts,
                "unique_sessions": len(GT["session_pool"]),
                "elapsed_ms": elapsed_ms,
            })
            return
        self.send_error(404)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    srv = HTTPServer(("127.0.0.1", args.port), ArenaHandler)
    print(f"Mindgut LongMemEval Verification Arena running at http://localhost:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
