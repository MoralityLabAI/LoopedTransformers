"""Live $0.00 native Inkling-2-Mini behavioral & depth-horizon evaluator via Tinker.

Evaluates the actual hosted `thinkingmachines/Inkling-2-Mini:peft:65536:free`
model on disjoint synthetic roots (no paid APIs, no NDIF dependency, no secrets
written to outputs). Measures exact single-pass next-token digit distributions
(`logprobs=20`), joint clean/donor eligibility, step-depth scaling (1..4 steps),
prompt-format sensitivity (`raw` vs `chat0`), and CoT upper bound.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from gym import ALPHABET, digest, evaluate_task, require, summarize, validate_oracle

FREE_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def load_key(key_file: Path | None) -> str:
    if key_file is not None:
        key = key_file.read_text(encoding="utf-8").strip()
    else:
        key = (os.environ.get("TINKER_API_KEY") or "").strip()
    require(bool(key), "TINKER_API_KEY or --key-file required")
    return key


def chat0_wrap(prompt: str) -> str:
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>" + prompt + "<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def prefix_prompt(family: str, structure: list, start: int, n_steps: int) -> tuple[str, str, str | None]:
    """Build exact n-step prefix prompt (1..4) from a canonical root without modifying 4-step roots."""
    require(1 <= n_steps <= 4, "n_steps must be 1..4")
    answers = evaluate_task(family, structure, start)
    trace = answers["trace"]
    final_digit = str(trace[n_steps - 1])
    inter_digit = str(trace[(n_steps // 2) - 1]) if n_steps >= 2 else None
    sub = structure[:n_steps]
    if family == "mod10":
        ops = "\n".join(f"Step {i+1}: add {k}, keeping only the units digit." for i, k in enumerate(sub))
    else:
        ops = "\n".join(
            f"Step {i+1}: replace the current digit using mapping "
            + ", ".join(f"{j}->{v}" for j, v in enumerate(m))
            + "."
            for i, m in enumerate(sub)
        )
    words = {1: "one step", 2: "two steps", 3: "three steps", 4: "four steps"}[n_steps]
    if n_steps == 4:
        prompt = (
            f"Start with digit {start}. Follow these {words} in order.\n{ops}\n"
            "Keep the intermediate result after step 2 in mind; do not write it. "
            "After step 4, give only the final digit.\nFinal digit:"
        )
    elif n_steps == 2:
        prompt = (
            f"Start with digit {start}. Follow these {words} in order.\n{ops}\n"
            "Keep the intermediate result after step 1 in mind; do not write it. "
            "After step 2, give only the final digit.\nFinal digit:"
        )
    else:
        prompt = (
            f"Start with digit {start}. Follow these {words} in order.\n{ops}\n"
            f"After step {n_steps}, give only the final digit.\nFinal digit:"
        )
    return prompt, final_digit, inter_digit


def post_json(url: str, key: str, payload: dict, timeout: int = 45, retries: int = 3) -> dict:
    try:
        import requests
    except ImportError:
        requests = None
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "LoopedTransformers-INK-CODA-01/1.0",
    }
    last_err = None
    for attempt in range(retries):
        try:
            if requests is not None:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                if resp.status_code in (401, 403):
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise RuntimeError(f"Transient HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.json()
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if "HTTP 401" in str(exc) or "HTTP 403" in str(exc) or getattr(exc, "code", None) in (401, 403):
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Request failed after {retries} attempts: {type(last_err).__name__}: {str(last_err)[:140]}")


def query_single_pass(key: str, prompt_text: str) -> dict:
    resp = post_json(
        FREE_BASE + "/completions",
        key,
        {
            "model": FREE_MODEL,
            "prompt": prompt_text,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 20,
        },
    )
    ch = resp["choices"][0]
    lp = ch["logprobs"]
    top_token = lp["tokens"][0]
    top_lp = float(lp["token_logprobs"][0])
    raw_tops = lp["top_logprobs"][0] or {}
    digit_logp = {}
    for d in ALPHABET:
        if d in raw_tops:
            digit_logp[d] = float(raw_tops[d])
    # Compute full-vocab greedy digit & tie check over returned top_logprobs
    sorted_tops = sorted(raw_tops.items(), key=lambda kv: -kv[1])
    tied = len(sorted_tops) >= 2 and abs(sorted_tops[0][1] - sorted_tops[1][1]) == 0.0
    greedy_digit = top_token if (not tied and top_token in ALPHABET) else None
    digit_mass = sum(math.exp(v) for v in digit_logp.values())
    forced_digit = max(digit_logp, key=digit_logp.get) if len(digit_logp) == 10 else None
    if forced_digit is not None:
        top_v = digit_logp[forced_digit]
        if sum(1 for v in digit_logp.values() if v == top_v) > 1:
            forced_digit = None
    # Normalized entropy over observed digits
    probs = [math.exp(v) / max(digit_mass, 1e-12) for v in digit_logp.values()]
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs) if probs else None
    return {
        "status": "ok",
        "top_token": top_token,
        "top_logp": top_lp,
        "greedy_digit": greedy_digit,
        "forced_digit": forced_digit,
        "tied": tied,
        "all_10_digits_in_top20": len(digit_logp) == 10,
        "digit_logp": digit_logp,
        "digit_mass": digit_mass,
        "digit_entropy_nats": entropy,
        "returned_model": resp.get("model"),
    }


def query_cot(key: str, prompt_text: str, max_tokens: int = 384) -> dict:
    resp = post_json(
        FREE_BASE + "/chat/completions",
        key,
        {
            "model": FREE_MODEL,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_completion_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        timeout=60,
    )
    ch = resp["choices"][0]
    msg = ch["message"]
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content") or ""
    # Extract single final digit strictly
    extracted = content if content in ALPHABET else (content[-1] if content and content[-1] in ALPHABET and len(content) <= 4 else None)
    return {
        "status": "ok",
        "content": content,
        "extracted_digit": extracted,
        "reasoning_chars": len(reasoning),
        "finish_reason": ch.get("finish_reason"),
        "usage": resp.get("usage"),
    }


def evaluate_condition(key: str, jobs: list[dict], workers: int, mode: str) -> list[dict]:
    out = [None] * len(jobs)

    def run_one(idx: int, job: dict):
        t0 = time.monotonic()
        try:
            res = query_cot(key, job["input_text"]) if mode == "cot" else query_single_pass(key, job["input_text"])
        except Exception as exc:
            res = {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
        res["elapsed_s"] = round(time.monotonic() - t0, 3)
        return idx, {**{k: v for k, v in job.items() if k != "input_text"}, **res}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, i, j) for i, j in enumerate(jobs)]
        done = 0
        for fut in as_completed(futs):
            idx, rec = fut.result()
            out[idx] = rec
            done += 1
            if done % 32 == 0 or done == len(jobs):
                print(f"  [{mode}] {done}/{len(jobs)}", flush=True)
    return out


def summarize_condition(records: list[dict], is_cot: bool = False) -> dict:
    by_root = {}
    by_family = {}
    ok_rows = [r for r in records if r["status"] == "ok"]
    for r in records:
        by_root.setdefault(r["root_id"], {})[r["role"]] = r
        by_family.setdefault(r["family"], []).append(r)

    def is_correct(r):
        if r["status"] != "ok":
            return False
        pred = r["extracted_digit"] if is_cot else r["greedy_digit"]
        return pred == r["target_final"]

    def is_forced_correct(r):
        if r["status"] != "ok" or is_cot:
            return False
        return r.get("forced_digit") == r["target_final"]

    root_clean = []
    root_both = []
    root_acc = []
    for rid, pair in sorted(by_root.items()):
        c_ok = int(is_correct(pair["recipient"]))
        d_ok = int(is_correct(pair["donor"]))
        root_clean.append(c_ok)
        root_both.append(int(c_ok and d_ok))
        root_acc.append(0.5 * (c_ok + d_ok))

    fam_summary = {}
    for fam, rows in sorted(by_family.items()):
        f_roots = {}
        for r in rows:
            f_roots.setdefault(r["root_id"], {})[r["role"]] = r
        both = sum(int(is_correct(p["recipient"]) and is_correct(p["donor"])) for p in f_roots.values())
        acc = sum(int(is_correct(r)) for r in rows)
        forced = sum(int(is_forced_correct(r)) for r in rows) if not is_cot else None
        t_lps = [r["digit_logp"][r["target_final"]] for r in rows if r["status"] == "ok" and not is_cot and r["target_final"] in r.get("digit_logp", {})]
        masses = [r["digit_mass"] for r in rows if r["status"] == "ok" and not is_cot]
        ent = [r["digit_entropy_nats"] for r in rows if r["status"] == "ok" and not is_cot and r.get("digit_entropy_nats") is not None]
        fam_summary[fam] = {
            "n_roots": len(f_roots),
            "n_cases": len(rows),
            "exact_greedy_cases": acc,
            "exact_greedy_rate": acc / len(rows),
            "forced_digit_cases": forced,
            "forced_digit_rate": (forced / len(rows)) if forced is not None else None,
            "both_clean_and_donor_roots": both,
            "both_clean_and_donor_rate": both / len(f_roots),
            "mean_target_logp": (sum(t_lps) / len(t_lps)) if t_lps else None,
            "mean_digit_mass": (sum(masses) / len(masses)) if masses else None,
            "mean_digit_entropy_nats": (sum(ent) / len(ent)) if ent else None,
        }

    return {
        "n_cases": len(records),
        "n_ok": len(ok_rows),
        "n_failed": len(records) - len(ok_rows),
        "n_roots": len(by_root),
        "exact_greedy_cases": sum(int(is_correct(r)) for r in records),
        "exact_greedy_rate": sum(int(is_correct(r)) for r in records) / len(records),
        "both_clean_and_donor_roots": sum(root_both),
        "both_clean_and_donor_rate": sum(root_both) / len(by_root),
        "root_mean_accuracy": summarize(root_acc),
        "root_both_eligible": summarize(root_both),
        "families": fam_summary,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--key-file", type=Path, default=None)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--depth-limit", type=int, default=32)
    p.add_argument("--cot-limit", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    pub = json.loads(args.public.read_text(encoding="utf-8"))
    orc = json.loads(args.oracle.read_text(encoding="utf-8"))
    validate_oracle(pub, orc)
    key = load_key(args.key_file)
    args.out.mkdir(parents=True, exist_ok=True)
    roots = orc["roots"][: args.limit]
    t_start = time.monotonic()

    conditions = {}

    def build_jobs(root_slice, n_steps: int, fmt: str):
        jobs = []
        for r in root_slice:
            for role in ("recipient", "donor"):
                c = r["cases"][role]
                if n_steps == 4:
                    prompt = c["prompt"]
                    fin = c["final"]
                    inter = c["intermediate"]
                else:
                    prompt, fin, inter = prefix_prompt(r["family"], r["structure"], c["start"], n_steps)
                if fmt == "raw":
                    text = prompt + " "
                elif fmt == "chat0":
                    text = chat0_wrap(prompt)
                else:
                    text = prompt
                jobs.append(
                    {
                        "root_id": r["root_id"],
                        "case_id": c["case_id"],
                        "role": role,
                        "family": r["family"],
                        "n_steps": n_steps,
                        "format": fmt,
                        "target_final": fin,
                        "target_intermediate": inter,
                        "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "input_text": text,
                    }
                )
        return jobs

    plan = [
        ("4step_raw", roots, 4, "raw", "single"),
        ("4step_chat0", roots, 4, "chat0", "single"),
        ("2step_chat0", roots, 2, "chat0", "single"),
        ("1step_chat0", roots[: args.depth_limit], 1, "chat0", "single"),
        ("3step_chat0", roots[: args.depth_limit], 3, "chat0", "single"),
        ("4step_cot_low", roots[: args.cot_limit], 4, "cot_low", "cot"),
    ]

    all_records = {}
    for name, rslice, n_steps, fmt, mode in plan:
        print(f"Running {name} ({len(rslice)} roots = {len(rslice)*2} cases)...", flush=True)
        jobs = build_jobs(rslice, n_steps, fmt)
        recs = evaluate_condition(key, jobs, args.workers, mode)
        jsonl_path = args.out / f"{name}.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in recs) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        all_records[name] = recs
        conditions[name] = {
            **summarize_condition(recs, is_cot=(mode == "cot")),
            "jsonl_file": jsonl_path.name,
            "jsonl_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        }

    # Paired root-level contrasts: 2step_chat0 vs 4step_chat0 (all 64 roots), chat0 vs raw (all 64 roots)
    def paired_contrast(name_a: str, name_b: str):
        ra = {}
        rb = {}
        for r in all_records[name_a]:
            ra.setdefault(r["root_id"], {})[r["role"]] = int(r["status"] == "ok" and r.get("greedy_digit") == r["target_final"])
        for r in all_records[name_b]:
            rb.setdefault(r["root_id"], {})[r["role"]] = int(r["status"] == "ok" and r.get("greedy_digit") == r["target_final"])
        shared = sorted(set(ra) & set(rb))
        acc_diff = [0.5 * (ra[k]["recipient"] + ra[k]["donor"]) - 0.5 * (rb[k]["recipient"] + rb[k]["donor"]) for k in shared]
        elig_diff = [int(ra[k]["recipient"] and ra[k]["donor"]) - int(rb[k]["recipient"] and rb[k]["donor"]) for k in shared]
        return {
            "n_roots": len(shared),
            "root_acc_diff": summarize(acc_diff),
            "root_eligibility_diff": summarize(elig_diff),
        }

    summary = {
        "schema_version": 1,
        "scope": "live $0.00 hosted thinkingmachines/Inkling-2-Mini behavioral & depth-horizon baseline on disjoint dev roots; no activation hooks or paid APIs",
        "evidence_class": "live_native_inkling_behavioral_tinker_free",
        "model": FREE_MODEL,
        "endpoint": FREE_BASE,
        "paid_spend_usd": 0.0,
        "public_sha256": digest(pub),
        "split": pub["split"],
        "seed": pub["seed"],
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "conditions": conditions,
        "paired_contrasts": {
            "2step_chat0_minus_4step_chat0": paired_contrast("2step_chat0", "4step_chat0"),
            "4step_chat0_minus_4step_raw": paired_contrast("4step_chat0", "4step_raw"),
            "1step_chat0_minus_2step_chat0": paired_contrast("1step_chat0", "2step_chat0"),
            "2step_chat0_minus_3step_chat0": paired_contrast("2step_chat0", "3step_chat0"),
        },
        "confirmation_authorized": False,
    }
    out_summary = args.out / "tinker_baseline_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_summary} in {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
