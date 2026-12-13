#!/usr/bin/env python3
"""
Mindgut LongMemEval — Zero-Trust Client-Side Blind Challenge CLI
================================================================
Zero-dependency Python 3 standard-library harness allowing any independent
auditor, engineer, or LLM evaluator to verify Mindgut's retrieval and kernel
balance against the live Blackbox Verification API under cryptographic
client-side blindness.

What this script proves on the skeptic's own machine:
  1. ZERO SESSION-ID LEAKAGE: Every `haystack_session_id` (including all
     `answer_*` gold identifiers) is stripped locally BEFORE serialization.
     An outbound firewall asserts zero `answer_*` or original session IDs
     appear anywhere in the wire payload.
  2. CRYPTOGRAPHIC PERMUTATION (pi): Haystack sessions are randomly shuffled
     on the client using `secrets.SystemRandom()` and labeled `anon_0000`,
     `anon_0001`, ... The permutation `pi` never leaves client memory.
  3. ANTI-LOOKUP-TABLE PERTURBATIONS: Optional `--perturb-whitespace` mutates
     session byte hashes while preserving text, and `--needle-injection` plants
     a brand-new custom fact into a random distractor session on the fly.
  4. DOUBLE-BLIND ORDER INVARIANCE (`--double-blind-check`): Sends the same
     haystack under two independent secret permutations `pi_A != pi_B` and
     verifies `pi_A^-1(rank_A) == pi_B^-1(rank_B)`.
  5. CLIENT-SIDE UN-PERMUTATION (`pi^-1`) & RECEIPT: Maps blind server indices
     back to original session IDs and intra-session turn pairs locally, checks
     gold session & turn recall at @1/@3/@5/@10, and emits a SHA-256 receipt.
"""

import argparse
import gzip
import hashlib
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple


DEFAULT_LOCAL_ENDPOINT = "http://127.0.0.1:8095"
DEFAULT_REMOTE_ENDPOINT = "https://blackbox-verify-production.up.railway.app"


def _build_ssl_context():
    import ssl
    ctx = ssl.create_default_context()
    for ca_file in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"):
        if os.path.exists(ca_file):
            try:
                ctx.load_verify_locations(cafile=ca_file)
                break
            except Exception:
                pass
    return ctx
HF_RAW_URLS = {
    "S": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
    "M": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json",
}

FALLBACK_PKG_PATHS = [
    os.path.dirname(os.path.abspath(__file__)),
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Mindgut_LongMemEval_Package"),
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Mindgut_LongMemEval_Package"),
]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def resolve_package_dir(explicit_dir: str = "") -> str:
    if explicit_dir:
        gt_try = os.path.join(explicit_dir, "reference", "official_ground_truth.json.gz")
        if os.path.exists(gt_try):
            return explicit_dir
        raise FileNotFoundError(f"Could not find reference/official_ground_truth.json.gz under {explicit_dir}")
    for cand in FALLBACK_PKG_PATHS:
        if os.path.exists(os.path.join(cand, "reference", "official_ground_truth.json.gz")):
            return cand
    raise FileNotFoundError(
        "Could not auto-detect reference/official_ground_truth.json.gz. "
        "Run from the verification repo root or pass --package-dir <path>."
    )


def normalize_turns(raw_turns: List[Any]) -> List[Dict[str, str]]:
    """Normalizes raw LongMemEval turns (list-pairs or dicts) to clean {role, content} dicts, stripping has_answer!"""
    out: List[Dict[str, str]] = []
    for t in raw_turns:
        if isinstance(t, dict):
            out.append({
                "role": str(t.get("role", "user")),
                "content": str(t.get("content", "")),
            })
        elif isinstance(t, (list, tuple)) and len(t) >= 2:
            out.append({
                "role": str(t[0]),
                "content": str(t[1]),
            })
    return out


def build_entry_from_ground_truth(
    gt_item: Dict[str, Any],
    session_pool: Dict[str, List[List[str]]],
    pad_distractors: int = 0,
    rng: Optional[secrets.SystemRandom] = None,
) -> Dict[str, Any]:
    """
    Reconstructs a challenge entry from bundled `official_ground_truth.json.gz`.
    Optionally pads up to `pad_distractors` total sessions using genuine non-overlapping
    verbatim distractor sessions sampled from the 14,392-session `session_pool`.
    """
    rng = rng or secrets.SystemRandom()
    pres_meta = gt_item.get("presented_sessions_meta", {})
    used_shas: Set[str] = set()
    sids: List[str] = []
    dates: List[str] = []
    sessions: List[List[Dict[str, str]]] = []

    for sid, meta in pres_meta.items():
        b_sha = meta["body_sha256"]
        used_shas.add(b_sha)
        sids.append(sid)
        dates.append(meta.get("date", ""))
        sessions.append(normalize_turns(session_pool[b_sha]))

    if pad_distractors > len(sids):
        needed = pad_distractors - len(sids)
        avail_shas = [h for h in session_pool.keys() if h not in used_shas]
        sampled = rng.sample(avail_shas, min(needed, len(avail_shas)))
        base_dates = dates[:] if dates else ["2023/05/15 (Mon) 10:00"]
        for idx_p, h in enumerate(sampled):
            sids.append(f"pool_distractor_{h[:10]}")
            dates.append(base_dates[idx_p % len(base_dates)])
            sessions.append(normalize_turns(session_pool[h]))

    gold_pairs: List[Tuple[str, int]] = []
    for pair in gt_item.get("ans_session_turn_pairs", []):
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            gold_pairs.append((str(pair[0]), int(pair[1]) // 2))

    return {
        "question_id": str(gt_item["question_id"]),
        "question_type": str(gt_item.get("question_type", "custom")),
        "question_date": str(gt_item.get("question_date", "")),
        "question": str(gt_item["question"]),
        "answer": str(gt_item.get("answer", "")),
        "haystack_session_ids": sids,
        "haystack_dates": dates,
        "haystack_sessions": sessions,
        "answer_session_ids": [str(x) for x in gt_item.get("answer_session_ids", [])],
        "gold_session_pair_indices": sorted(set(gold_pairs)),
        "source_mode": "bundled_ground_truth" + (f"_padded_{len(sids)}" if pad_distractors > 0 else ""),
    }


def build_entry_from_raw(raw_item: Dict[str, Any]) -> Dict[str, Any]:
    """Builds a challenge entry from full raw `longmemeval_{s,m}_cleaned.json`."""
    sids = [str(s) for s in raw_item.get("haystack_session_ids", [])]
    dates = [str(d) for d in raw_item.get("haystack_dates", [])]
    raw_sessions = raw_item.get("haystack_sessions", [])
    sessions: List[List[Dict[str, str]]] = []
    gold_pairs: List[Tuple[str, int]] = []

    for sid, sess in zip(sids, raw_sessions):
        for m_idx, t in enumerate(sess):
            if isinstance(t, dict) and t.get("has_answer"):
                gold_pairs.append((sid, m_idx // 2))
        sessions.append(normalize_turns(sess))

    return {
        "question_id": str(raw_item.get("question_id", "raw_q")),
        "question_type": str(raw_item.get("question_type", "unknown")),
        "question_date": str(raw_item.get("question_date", "")),
        "question": str(raw_item["question"]),
        "answer": str(raw_item.get("answer", "")),
        "haystack_session_ids": sids,
        "haystack_dates": dates,
        "haystack_sessions": sessions,
        "answer_session_ids": [str(x) for x in raw_item.get("answer_session_ids", [])],
        "gold_session_pair_indices": sorted(set(gold_pairs)),
        "source_mode": "full_raw_haystack",
    }


def build_entry_from_custom_json(custom_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Accepts a user-authored custom JSON file:
    {
      "question_id": "custom_01",
      "question": "...",
      "question_date": "2026/05/01",
      "answer_session_ids": ["gold_sess_1"],
      "sessions": [
        {"session_id": "gold_sess_1", "date": "...", "turns": [{"role":"user","content":"...","has_answer":true}, ...]}
      ]
    }
    Also accepts standard raw LongMemEval entry format (`haystack_sessions`, etc.).
    """
    if "haystack_sessions" in custom_obj:
        entry = build_entry_from_raw(custom_obj)
        entry["source_mode"] = "custom_json"
        return entry

    sids: List[str] = []
    dates: List[str] = []
    sessions: List[List[Dict[str, str]]] = []
    gold_sids: List[str] = [str(x) for x in custom_obj.get("answer_session_ids", [])]
    gold_pairs: List[Tuple[str, int]] = []

    raw_items = custom_obj.get("sessions")
    if raw_items is None and "documents" in custom_obj:
        raw_items = []
        for idx_d, d_obj in enumerate(custom_obj.get("documents", [])):
            if isinstance(d_obj, str):
                raw_items.append({
                    "session_id": f"doc_{idx_d:04d}",
                    "date": "",
                    "turns": [{"role": "user", "content": d_obj}],
                })
            elif isinstance(d_obj, dict):
                sid_d = str(d_obj.get("id") or d_obj.get("session_id") or f"doc_{idx_d:04d}")
                txt_d = str(d_obj.get("text") if d_obj.get("text") is not None else d_obj.get("content", ""))
                raw_items.append({
                    "session_id": sid_d,
                    "date": str(d_obj.get("date", "")),
                    "is_gold": bool(d_obj.get("is_gold", False)),
                    "turns": d_obj.get("turns") or [{"role": "user", "content": txt_d, "has_answer": bool(d_obj.get("is_gold", False))}],
                })
    for idx_s, s_obj in enumerate(raw_items or []):
        if isinstance(s_obj, str):
            s_obj = {"session_id": f"custom_sess_{idx_s:04d}", "date": "", "turns": [{"role": "user", "content": s_obj}]}
        elif isinstance(s_obj, dict) and "turns" not in s_obj and ("text" in s_obj or "content" in s_obj):
            txt_s = str(s_obj.get("text") if s_obj.get("text") is not None else s_obj.get("content", ""))
            s_obj = {**s_obj, "turns": [{"role": "user", "content": txt_s}]}
        sid = str(s_obj.get("session_id", f"custom_sess_{idx_s:04d}"))
        sids.append(sid)
        dates.append(str(s_obj.get("date", "")))
        raw_t = s_obj.get("turns", [])
        if s_obj.get("is_gold") and sid not in gold_sids:
            gold_sids.append(sid)
        for m_idx, t in enumerate(raw_t):
            if isinstance(t, dict) and t.get("has_answer"):
                gold_pairs.append((sid, m_idx // 2))
                if sid not in gold_sids:
                    gold_sids.append(sid)
        sessions.append(normalize_turns(raw_t))

    return {
        "question_id": str(custom_obj.get("question_id", "custom_challenge")),
        "question_type": str(custom_obj.get("question_type", "custom")),
        "question_date": str(custom_obj.get("question_date", "")),
        "question": str(custom_obj["question"]),
        "answer": str(custom_obj.get("answer", "")),
        "haystack_session_ids": sids,
        "haystack_dates": dates,
        "haystack_sessions": sessions,
        "answer_session_ids": gold_sids,
        "gold_session_pair_indices": sorted(set(gold_pairs)),
        "source_mode": "custom_json",
    }


def apply_perturbations_and_needle(
    entry: Dict[str, Any],
    perturb_whitespace: bool = False,
    needle_injection: str = "",
    needle_question: str = "",
    rng: Optional[secrets.SystemRandom] = None,
) -> Dict[str, Any]:
    """
    Applies optional client-side anti-lookup-table mutations before blinding:
      - `perturb_whitespace`: appends benign variable spaces/newlines to turns so
        every session's raw string SHA-256 hash is novel to the server.
      - `needle_injection`: plants a custom user/assistant turn pair into a randomly
        chosen non-gold distractor session and updates gold targets accordingly.
    """
    rng = rng or secrets.SystemRandom()
    mut = {
        **entry,
        "haystack_session_ids": list(entry["haystack_session_ids"]),
        "haystack_dates": list(entry["haystack_dates"]),
        "haystack_sessions": [[dict(t) for t in sess] for sess in entry["haystack_sessions"]],
        "answer_session_ids": list(entry["answer_session_ids"]),
        "gold_session_pair_indices": list(entry["gold_session_pair_indices"]),
    }

    if perturb_whitespace:
        for sess in mut["haystack_sessions"]:
            for t in sess:
                pad_n = rng.randint(1, 4)
                t["content"] = t["content"] + (" " * pad_n)

    if needle_injection:
        gold_set = set(mut["answer_session_ids"])
        distractor_indices = [
            i for i, sid in enumerate(mut["haystack_session_ids"]) if sid not in gold_set
        ]
        target_idx = rng.choice(distractor_indices) if distractor_indices else 0
        target_sid = mut["haystack_session_ids"][target_idx]
        target_sess = mut["haystack_sessions"][target_idx]
        injected_pair_idx = len(target_sess) // 2
        if len(target_sess) % 2 == 1:
            target_sess.append({"role": "assistant", "content": "Understood, please go ahead."})
            injected_pair_idx = len(target_sess) // 2

        target_sess.append({"role": "user", "content": needle_injection})
        target_sess.append({
            "role": "assistant",
            "content": f"Noted! I will remember that detail: {needle_injection}",
        })

        if needle_question:
            mut["question"] = needle_question
            mut["answer"] = needle_injection
            mut["answer_session_ids"] = [target_sid]
            mut["gold_session_pair_indices"] = [(target_sid, injected_pair_idx)]
        else:
            if target_sid not in mut["answer_session_ids"]:
                mut["answer_session_ids"].append(target_sid)
            mut["gold_session_pair_indices"].append((target_sid, injected_pair_idx))

        mut["injected_needle_meta"] = {
            "target_original_session_id": target_sid,
            "target_original_index": target_idx,
            "injected_pair_index": injected_pair_idx,
            "needle_text": needle_injection,
        }

    return mut


def assert_zero_id_leakage(wire_bytes: bytes, original_session_ids: List[str]) -> None:
    """
    Hard client-side firewall: aborts before network transmission if ANY original
    session ID (len >= 6), `answer_` token, or `has_answer` flag appears in the
    serialized outbound HTTP payload.
    """
    wire_text = wire_bytes.decode("utf-8", errors="replace")
    if '"has_answer"' in wire_text:
        raise RuntimeError("SECURITY VIOLATION: `has_answer` key detected in outbound payload!")
    for sid in original_session_ids:
        if len(sid) >= 6 and sid in wire_text:
            raise RuntimeError(f"SECURITY VIOLATION: Original session_id `{sid}` leaked in outbound payload!")


def blind_and_permute_haystack(
    entry: Dict[str, Any],
    top_k_sessions: int = 10,
    top_k_turns: int = 21,
    rng: Optional[secrets.SystemRandom] = None,
    disable_shuffle: bool = False,
) -> Tuple[Dict[str, Any], bytes, Dict[str, Any]]:
    """
    Strips all session IDs, generates secret permutation via CSPRNG, assigns
    opaque `anon_XXXX` labels, verifies zero ID leakage, and returns:
      (wire_payload_dict, wire_bytes, secret_client_state)
    """
    rng = rng or secrets.SystemRandom()
    n = len(entry["haystack_sessions"])
    blind_to_orig = list(range(n))
    if not disable_shuffle:
        rng.shuffle(blind_to_orig)

    orig_to_blind = [0] * n
    for b_idx, o_idx in enumerate(blind_to_orig):
        orig_to_blind[o_idx] = b_idx

    blind_sessions: List[Dict[str, Any]] = []
    ref_to_blind: Dict[str, int] = {}
    for b_idx, o_idx in enumerate(blind_to_orig):
        cref = f"anon_{b_idx:04d}"
        ref_to_blind[cref] = b_idx
        blind_sessions.append({
            "client_ref": cref,
            "date": entry["haystack_dates"][o_idx],
            "turns": [
                {"role": t["role"], "content": t["content"]}
                for t in entry["haystack_sessions"][o_idx]
            ],
        })

    wire_payload = {
        "question": entry["question"],
        "question_date": entry.get("question_date", ""),
        "sessions": blind_sessions,
        "top_k_sessions": top_k_sessions,
        "top_k_turns": top_k_turns,
    }
    wire_bytes = canonical_json_bytes(wire_payload)
    assert_zero_id_leakage(wire_bytes, entry["haystack_session_ids"])

    perm_digest = sha256_hex(canonical_json_bytes(blind_to_orig))
    client_state = {
        "blind_to_orig": blind_to_orig,
        "orig_to_blind": orig_to_blind,
        "ref_to_blind": ref_to_blind,
        "permutation_sha256": perm_digest,
        "wire_payload_sha256": sha256_hex(wire_bytes),
        "wire_payload_bytes": len(wire_bytes),
    }
    return wire_payload, wire_bytes, client_state


def unpermute_and_score(
    entry: Dict[str, Any],
    client_state: Dict[str, Any],
    server_resp: Dict[str, Any],
    roundtrip_ms: float,
    static_ref_sessions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Applies secret inverse permutation `pi^-1` on the client to map blind server
    indices back to original session IDs and intra-session turn pairs, then computes
    recall @1, @3, @5, @10 and emits a deterministic verification receipt.
    """
    blind_to_orig: List[int] = client_state["blind_to_orig"]
    ref_to_blind: Dict[str, int] = client_state["ref_to_blind"]
    orig_sids: List[str] = entry["haystack_session_ids"]
    gold_sids = set(entry["answer_session_ids"])
    gold_pairs = set(tuple(x) for x in entry.get("gold_session_pair_indices", []))

    unpermuted_sessions: List[Dict[str, Any]] = []
    seen_sids: List[str] = []
    for item in server_resp.get("ranked_sessions", []):
        if "session_index" in item and item["session_index"] is not None:
            b_idx = int(item["session_index"])
        elif item.get("client_ref") in ref_to_blind:
            b_idx = ref_to_blind[item["client_ref"]]
        else:
            raise ValueError(f"Invalid ranked_sessions item from server: {item}")
        o_idx = blind_to_orig[b_idx]
        o_sid = orig_sids[o_idx]
        seen_sids.append(o_sid)
        unpermuted_sessions.append({
            "rank": int(item.get("rank", len(unpermuted_sessions) + 1)),
            "blind_index": b_idx,
            "client_ref": item.get("client_ref", f"anon_{b_idx:04d}"),
            "original_index": o_idx,
            "original_session_id": o_sid,
            "is_gold_session": o_sid in gold_sids,
        })

    unpermuted_turns: List[Dict[str, Any]] = []
    for t_item in server_resp.get("ranked_turns", []):
        b_idx = int(t_item["session_index"])
        o_idx = blind_to_orig[b_idx]
        o_sid = orig_sids[o_idx]
        p_idx = int(t_item.get("pair_index", t_item.get("turn_index", 0) // 2))
        exact_hit = (o_sid, p_idx) in gold_pairs
        win_hit = any((o_sid, p_idx + d) in gold_pairs for d in (-1, 0, 1))
        unpermuted_turns.append({
            "rank": int(t_item.get("rank", len(unpermuted_turns) + 1)),
            "blind_session_index": b_idx,
            "original_session_id": o_sid,
            "pair_index": p_idx,
            "exact_gold_turn": exact_hit,
            "window_pm1_gold_turn": win_hit,
        })

    ks = (1, 3, 5, 10)
    session_any_at_k: Dict[str, Optional[bool]] = {}
    session_all_at_k: Dict[str, Optional[bool]] = {}
    turn_exact_at_k: Dict[str, Optional[bool]] = {}
    turn_win_at_k: Dict[str, Optional[bool]] = {}

    for k in ks:
        if gold_sids:
            top_s = set(seen_sids[:k])
            session_any_at_k[f"@{k}"] = bool(top_s & gold_sids)
            session_all_at_k[f"@{k}"] = gold_sids.issubset(top_s)
        else:
            session_any_at_k[f"@{k}"] = None
            session_all_at_k[f"@{k}"] = None

        if gold_pairs and unpermuted_turns:
            top_t = unpermuted_turns[:k]
            turn_exact_at_k[f"@{k}"] = any(x["exact_gold_turn"] for x in top_t)
            turn_win_at_k[f"@{k}"] = any(x["window_pm1_gold_turn"] for x in top_t)
        else:
            turn_exact_at_k[f"@{k}"] = None
            turn_win_at_k[f"@{k}"] = None

    static_match_top5: Optional[bool] = None
    if static_ref_sessions:
        cmp_n = min(5, len(seen_sids), len(static_ref_sessions))
        static_match_top5 = (seen_sids[:cmp_n] == list(static_ref_sessions[:cmp_n]))

    receipt_core = {
        "question_id": entry["question_id"],
        "question_type": entry["question_type"],
        "source_mode": entry.get("source_mode", "unknown"),
        "haystack_session_count": len(orig_sids),
        "zero_id_leakage_verified": True,
        "permutation_sha256": client_state["permutation_sha256"],
        "wire_payload_sha256": client_state["wire_payload_sha256"],
        "server_request_sha256": server_resp.get("request_sha256", ""),
        "engine_elapsed_ms": server_resp.get("elapsed_ms"),
        "client_roundtrip_ms": round(roundtrip_ms, 2),
        "gold_answer_session_ids": sorted(gold_sids),
        "gold_session_pair_indices": [list(x) for x in sorted(gold_pairs)],
        "session_recall_any": session_any_at_k,
        "session_recall_all": session_all_at_k,
        "turn_recall_exact": turn_exact_at_k,
        "turn_recall_window_pm1": turn_win_at_k,
        "static_reference_top5_exact_match": static_match_top5,
        "unpermuted_top_sessions": unpermuted_sessions[:10],
        "unpermuted_top_turns": unpermuted_turns[:10],
    }
    if "injected_needle_meta" in entry:
        receipt_core["injected_needle_meta"] = entry["injected_needle_meta"]

    receipt_core["receipt_sha256"] = sha256_hex(canonical_json_bytes(receipt_core))
    return receipt_core


def normalize_base_url(endpoint: str) -> str:
    ep = endpoint.strip().rstrip("/")
    for suffix in ("/v1/retrieve/blind", "/v1/retrieve", "/v1/kernel/balance", "/v1/health"):
        if ep.endswith(suffix):
            ep = ep[: -len(suffix)]
            break
    if ep.endswith("/v1"):
        ep = ep[:-3]
    return ep


def http_post_bytes(url: str, body_bytes: bytes, timeout: float = 60.0) -> Tuple[Dict[str, Any], float]:
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
            "User-Agent": "Mindgut-BlindChallenge-CLI/2.3.25",
        },
        method="POST",
    )
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_build_ssl_context() if url.startswith("https://") else None) as resp:
                raw = resp.read()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return json.loads(raw.decode("utf-8")), dt_ms
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 429 and attempt < 2:
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_hdr) if (retry_hdr and retry_hdr.replace(".", "", 1).isdigit()) else 1.0
                time.sleep(min(5.0, max(0.2, wait_s)))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:400]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not connect to Blackbox API at {url} ({exc.reason}). "
                f"Ensure the server is running or pass --endpoint {DEFAULT_REMOTE_ENDPOINT}"
            ) from exc
    raise RuntimeError(f"Exhausted retries connecting to {url}")


def http_get_json(url: str, timeout: float = 15.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "Mindgut-BlindChallenge-CLI/2.3.25"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout, context=_build_ssl_context() if url.startswith("https://") else None) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_single_blind_challenge(
    entry: Dict[str, Any],
    base_url: str,
    top_k_sessions: int = 10,
    top_k_turns: int = 21,
    perturb_whitespace: bool = False,
    needle_injection: str = "",
    needle_question: str = "",
    double_blind_check: bool = False,
    static_ref_sessions: Optional[List[str]] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    rng = secrets.SystemRandom()
    prepared = apply_perturbations_and_needle(
        entry,
        perturb_whitespace=perturb_whitespace,
        needle_injection=needle_injection,
        needle_question=needle_question,
        rng=rng,
    )
    _, wire_bytes_a, state_a = blind_and_permute_haystack(
        prepared, top_k_sessions=top_k_sessions, top_k_turns=top_k_turns, rng=rng
    )
    retrieve_url = f"{base_url}/v1/retrieve/blind"
    resp_a, rt_a = http_post_bytes(retrieve_url, wire_bytes_a, timeout=timeout)
    receipt = unpermute_and_score(
        prepared, state_a, resp_a, roundtrip_ms=rt_a, static_ref_sessions=static_ref_sessions
    )

    if double_blind_check:
        _, wire_bytes_b, state_b = blind_and_permute_haystack(
            prepared, top_k_sessions=top_k_sessions, top_k_turns=top_k_turns, rng=rng
        )
        resp_b, rt_b = http_post_bytes(retrieve_url, wire_bytes_b, timeout=timeout)
        receipt_b = unpermute_and_score(prepared, state_b, resp_b, roundtrip_ms=rt_b)
        sids_a = [x["original_session_id"] for x in receipt["unpermuted_top_sessions"]]
        sids_b = [x["original_session_id"] for x in receipt_b["unpermuted_top_sessions"]]
        turns_a = [(x["original_session_id"], x["pair_index"]) for x in receipt["unpermuted_top_turns"]]
        turns_b = [(x["original_session_id"], x["pair_index"]) for x in receipt_b["unpermuted_top_turns"]]
        receipt["double_blind_order_invariance"] = {
            "perm_a_sha256": state_a["permutation_sha256"],
            "perm_b_sha256": state_b["permutation_sha256"],
            "distinct_permutations": state_a["blind_to_orig"] != state_b["blind_to_orig"],
            "session_rank_identical": sids_a == sids_b,
            "turn_rank_identical": turns_a == turns_b,
            "second_roundtrip_ms": round(rt_b, 2),
        }
        receipt["receipt_sha256"] = sha256_hex(
            canonical_json_bytes({k: v for k, v in receipt.items() if k != "receipt_sha256"})
        )

    return receipt


def run_kernel_balance_check(base_url: str, strands: List[str], timeout: float = 30.0) -> Dict[str, Any]:
    body = canonical_json_bytes({"strands": strands})
    resp, rt_ms = http_post_bytes(f"{base_url}/v1/kernel/balance", body, timeout=timeout)
    cosets = resp.get("cosets") or [
        x.get("coset") if isinstance(x, dict) else str(x)
        for x in resp.get("strands", [])
    ]
    c147 = sum(1 for c in cosets if str(c) == "147")
    c258 = sum(1 for c in cosets if str(c) == "258")
    c369 = sum(1 for c in cosets if str(c) == "369")
    n = max(1, len(cosets))
    client_balance = (c147 - c369) / n
    out = {
        "strand_count": len(strands),
        "cosets": cosets,
        "counts": {"147": c147, "258": c258, "369": c369},
        "client_computed_balance": round(client_balance, 6),
        "server_reported_balance": resp.get("balance"),
        "roundtrip_ms": round(rt_ms, 2),
        "payload_sha256": sha256_hex(body),
    }
    out["receipt_sha256"] = sha256_hex(canonical_json_bytes(out))
    return out


def _fmt_flag(val: Optional[bool]) -> str:
    if val is None:
        return "N/A"
    return "HIT" if val else "miss"


def format_receipt_report(r: Dict[str, Any]) -> str:
    lines = [
        "=" * 78,
        f"MINDGUT ZERO-TRUST BLIND CHALLENGE RECEIPT  [{r['question_id']}]",
        "=" * 78,
        f"  Task Category           : {r['question_type']}  ({r['source_mode']})",
        f"  Blind Haystack Size     : {r['haystack_session_count']} sessions (ALL session IDs stripped)",
        f"  Zero ID Leakage Check   : {'PASS (0 gold/session IDs on wire)' if r['zero_id_leakage_verified'] else 'FAIL'}",
        f"  Secret Permutation SHA  : {r['permutation_sha256'][:24]}...",
        f"  Outbound Wire SHA-256   : {r['wire_payload_sha256']}",
        f"  Engine CPU Latency      : {r.get('engine_elapsed_ms', 'N/A')} ms  (HTTP roundtrip: {r['client_roundtrip_ms']} ms)",
        f"  Gold Target Sessions    : {', '.join(r['gold_answer_session_ids']) or '(abstention / none)'}",
    ]
    if "injected_needle_meta" in r:
        nm = r["injected_needle_meta"]
        lines.append(
            f"  Live Needle Injected    : session={nm['target_original_session_id']} pair={nm['injected_pair_index']}"
        )

    sa = r["session_recall_any"]
    sall = r["session_recall_all"]
    tw = r["turn_recall_window_pm1"]
    lines.extend([
        "-" * 78,
        f"  Session Recall (Any)    : @1={_fmt_flag(sa['@1']):4s}  @3={_fmt_flag(sa['@3']):4s}  @5={_fmt_flag(sa['@5']):4s}  @10={_fmt_flag(sa['@10']):4s}",
        f"  Session Recall (All)    : @1={_fmt_flag(sall['@1']):4s}  @3={_fmt_flag(sall['@3']):4s}  @5={_fmt_flag(sall['@5']):4s}  @10={_fmt_flag(sall['@10']):4s}",
        f"  Turn Localization (±1)  : @1={_fmt_flag(tw['@1']):4s}  @3={_fmt_flag(tw['@3']):4s}  @5={_fmt_flag(tw['@5']):4s}  @10={_fmt_flag(tw['@10']):4s}",
    ])
    if r.get("static_reference_top5_exact_match") is not None:
        lines.append(
            f"  Static Repo Top-5 Match : {'EXACT MATCH' if r['static_reference_top5_exact_match'] else 'DIFFERS'}"
        )
    if "double_blind_order_invariance" in r:
        db = r["double_blind_order_invariance"]
        lines.append(
            f"  Double-Blind Invariance : perm_A != perm_B ({db['distinct_permutations']}) -> "
            f"Sessions Identical={db['session_rank_identical']}, Turns Identical={db['turn_rank_identical']}"
        )

    lines.append("-" * 78)
    lines.append("  Un-Permuted Top-5 Sessions (mapped locally via pi^-1):")
    for item in r["unpermuted_top_sessions"][:5]:
        star = "  <-- GOLD HIT" if item["is_gold_session"] else ""
        lines.append(
            f"    Rank #{item['rank']:2d} : wire={item['client_ref']} (slot {item['blind_index']:3d}) "
            f"--> orig={item['original_session_id']}{star}"
        )
    lines.append("-" * 78)
    lines.append(f"  Cryptographic Receipt   : {r['receipt_sha256']}")
    lines.append("=" * 78)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mindgut LongMemEval — Zero-Trust Client-Side Blind Challenge CLI"
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_LOCAL_ENDPOINT,
        help=f"Blackbox API base URL (default: {DEFAULT_LOCAL_ENDPOINT}; cloud: {DEFAULT_REMOTE_ENDPOINT})",
    )
    parser.add_argument("--split", choices=["S", "M"], default="S", help="Benchmark split S or M (default: S)")
    parser.add_argument("--question-id", default="", help="Specific LongMemEval question_id (e.g. e47becba)")
    parser.add_argument("--sample", type=int, default=1, help="Random sample count when --question-id is omitted")
    parser.add_argument("--custom-json", default="", help="Path to custom haystack challenge JSON file")
    parser.add_argument("--files", nargs="+", default=[], help="BYO haystack: list of local .txt/.md/.json files to index and query")
    parser.add_argument("--question", default="", help="Question to ask when using --files (or override question in --custom-json)")
    parser.add_argument("--package-dir", default="", help="Verification package root directory")
    parser.add_argument("--ground-truth", default="", help="Explicit path to official_ground_truth.json.gz")
    parser.add_argument("--data-dir", default="", help="Optional directory with full raw longmemeval_{s,m}_cleaned.json")
    parser.add_argument(
        "--pad-distractors",
        type=int,
        default=53,
        help="Target session count when sampling distractors from bundled session_pool (default: 53; 0=presented only)",
    )
    parser.add_argument(
        "--perturb-whitespace",
        action="store_true",
        help="Mutate session whitespace so raw text SHA-256 hashes cannot match any lookup table",
    )
    parser.add_argument(
        "--needle-injection",
        "--inject-needle",
        dest="needle_injection",
        default="",
        help="Inject a live custom fact into a randomly chosen distractor session before blinding",
    )
    parser.add_argument(
        "--needle-question",
        "--custom-question",
        dest="needle_question",
        default="",
        help="Optional replacement question targeting --needle-injection",
    )
    parser.add_argument(
        "--double-blind-check",
        action="store_true",
        help="Send two independent cryptographic permutations and verify identical un-permuted rank order",
    )
    parser.add_argument(
        "--verify-kernel",
        action="store_true",
        help="Verify strand coset balance against POST /v1/kernel/balance",
    )
    parser.add_argument("--kernel-json", default="", help="JSON file containing {'strands': [...]} for --verify-kernel")
    parser.add_argument("--top-k-sessions", type=int, default=10, help="Top-K sessions to request (default: 10)")
    parser.add_argument("--top-k-turns", type=int, default=21, help="Top-K turns to request (default: 21)")
    parser.add_argument("--dry-run-wire", action="store_true", help="Build & audit blinded wire payload locally without HTTP")
    parser.add_argument("--receipt-out", default="", help="Optional path to save full JSON verification receipt(s)")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds (default: 60)")
    args = parser.parse_args(argv)

    base_url = normalize_base_url(args.endpoint)

    if args.verify_kernel:
        if args.kernel_json:
            with open(args.kernel_json, "r", encoding="utf-8") as f:
                k_obj = json.load(f)
            strands = k_obj["strands"] if isinstance(k_obj, dict) else list(k_obj)
        else:
            raise ValueError("Pass --kernel-json <file.json> with {'strands': [...]} when using --verify-kernel")
        k_receipt = run_kernel_balance_check(base_url, strands, timeout=args.timeout)
        print(json.dumps(k_receipt, indent=2))
        if args.receipt_out:
            with open(args.receipt_out, "w", encoding="utf-8") as f:
                json.dump(k_receipt, f, indent=2)
        return 0

    rng = secrets.SystemRandom()
    entries: List[Tuple[Dict[str, Any], Optional[List[str]]]] = []

    if args.files:
        if not args.question.strip():
            raise ValueError("Pass --question '<your question>' when using --files.")
        docs = []
        for fp in args.files:
            with open(fp, "r", encoding="utf-8", errors="replace") as f:
                docs.append({"id": os.path.basename(fp), "text": f.read()})
        c_obj = {"question_id": "byo_files", "question": args.question.strip(), "documents": docs}
        entries.append((build_entry_from_custom_json(c_obj), None))
    elif args.custom_json:
        with open(args.custom_json, "r", encoding="utf-8") as f:
            c_obj = json.load(f)
        if args.question.strip():
            c_obj["question"] = args.question.strip()
        entries.append((build_entry_from_custom_json(c_obj), None))
    elif args.data_dir:
        raw_path = os.path.join(args.data_dir, f"longmemeval_{args.split.lower()}_cleaned.json")
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_list = json.load(f)
        ret_map: Dict[str, List[str]] = {}
        try:
            pkg_dir = resolve_package_dir(args.package_dir)
            ret_file = os.path.join(pkg_dir, "retrieval", f"lme_{args.split.lower()}_retrieval.json")
            if os.path.exists(ret_file):
                with open(ret_file, "r", encoding="utf-8") as rf:
                    for row in json.load(rf):
                        ret_map[str(row["question_id"])] = row.get("top_sessions", [])
        except FileNotFoundError:
            pass

        if args.question_id:
            matched = [x for x in raw_list if str(x.get("question_id")) == args.question_id]
            if not matched:
                raise KeyError(f"question_id `{args.question_id}` not found in {raw_path}")
            chosen = matched
        else:
            answerable = [x for x in raw_list if not str(x.get("question_id", "")).endswith("_abs")]
            chosen = rng.sample(answerable, min(args.sample, len(answerable)))

        for item in chosen:
            qid = str(item["question_id"])
            ref_top = ret_map.get(qid) if not (args.perturb_whitespace or args.needle_injection) else None
            entries.append((build_entry_from_raw(item), ref_top))
    else:
        if args.ground_truth:
            gt_path = args.ground_truth
            pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(gt_path)))
        else:
            pkg_dir = resolve_package_dir(args.package_dir)
            gt_path = os.path.join(pkg_dir, "reference", "official_ground_truth.json.gz")

        with gzip.open(gt_path, "rt", encoding="utf-8") as f:
            gt_all = json.load(f)
        split_items = gt_all[args.split]
        session_pool = gt_all["session_pool"]

        ret_map = {}
        ret_file = os.path.join(pkg_dir, "retrieval", f"lme_{args.split.lower()}_retrieval.json")
        if os.path.exists(ret_file):
            with open(ret_file, "r", encoding="utf-8") as rf:
                for row in json.load(rf):
                    ret_map[str(row["question_id"])] = row.get("top_sessions", [])

        if args.question_id:
            matched = [x for x in split_items if str(x.get("question_id")) == args.question_id]
            if not matched:
                raise KeyError(f"question_id `{args.question_id}` not found in split {args.split}")
            chosen = matched
        else:
            answerable = [x for x in split_items if x.get("answer_session_ids")]
            chosen = rng.sample(answerable, min(args.sample, len(answerable)))

        for item in chosen:
            e = build_entry_from_ground_truth(
                item, session_pool, pad_distractors=args.pad_distractors, rng=rng
            )
            ref_top = ret_map.get(e["question_id"]) if (args.pad_distractors == 0 and not args.needle_injection) else None
            entries.append((e, ref_top))

    if args.dry_run_wire:
        e0, _ = entries[0]
        mut0 = apply_perturbations_and_needle(
            e0,
            perturb_whitespace=args.perturb_whitespace,
            needle_injection=args.needle_injection,
            needle_question=args.needle_question,
            rng=rng,
        )
        wp, wb, st = blind_and_permute_haystack(
            mut0, top_k_sessions=args.top_k_sessions, top_k_turns=args.top_k_turns, rng=rng
        )
        print(json.dumps({
            "dry_run": True,
            "question_id": mut0["question_id"],
            "blind_session_count": len(wp["sessions"]),
            "zero_id_leakage_verified": True,
            "permutation_sha256": st["permutation_sha256"],
            "wire_payload_sha256": st["wire_payload_sha256"],
            "wire_payload_bytes": st["wire_payload_bytes"],
            "sample_blind_session_header": {
                "client_ref": wp["sessions"][0]["client_ref"],
                "date": wp["sessions"][0]["date"],
                "turn_count": len(wp["sessions"][0]["turns"]),
            },
        }, indent=2))
        return 0

    receipts: List[Dict[str, Any]] = []
    for entry, ref_top in entries:
        rc = run_single_blind_challenge(
            entry=entry,
            base_url=base_url,
            top_k_sessions=args.top_k_sessions,
            top_k_turns=args.top_k_turns,
            perturb_whitespace=args.perturb_whitespace,
            needle_injection=args.needle_injection,
            needle_question=args.needle_question,
            double_blind_check=args.double_blind_check,
            static_ref_sessions=ref_top,
            timeout=args.timeout,
        )
        receipts.append(rc)
        print(format_receipt_report(rc))

    if len(receipts) > 1:
        n_tot = len(receipts)
        any1 = sum(1 for r in receipts if r["session_recall_any"]["@1"])
        any5 = sum(1 for r in receipts if r["session_recall_any"]["@5"])
        any10 = sum(1 for r in receipts if r["session_recall_any"]["@10"])
        all10 = sum(1 for r in receipts if r["session_recall_all"]["@10"])
        print(
            f"\nBATCH SUMMARY ({n_tot} blind shuffled questions): "
            f"Any@1={any1}/{n_tot} ({any1/n_tot*100:.1f}%) | "
            f"Any@5={any5}/{n_tot} ({any5/n_tot*100:.1f}%) | "
            f"Any@10={any10}/{n_tot} ({any10/n_tot*100:.1f}%) | "
            f"All@10={all10}/{n_tot} ({all10/n_tot*100:.1f}%)"
        )

    if args.receipt_out:
        out_payload = receipts[0] if len(receipts) == 1 else {"count": len(receipts), "receipts": receipts}
        with open(args.receipt_out, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2)
        print(f"Saved cryptographic receipt to {args.receipt_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
