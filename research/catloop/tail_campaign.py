"""Capture paired Inkling-only TG-01 campaigns and freeze on development roots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import proposer
from . import tail_gym as gym

BATCH_SIZE = 20
MAX_TOKENS = 4096
TIMEOUT = 60
DEV_COUNT = 36
PANEL_SIZE = 384
MECHANISM_ARMS = ("mechanism", "mechanism_check")
CAPTURE_ARMS = ("direct", "repair", *MECHANISM_ARMS)
HOSTED_SETTINGS = {"max_completion_tokens": MAX_TOKENS, "temperature": 0.2, "reasoning_effort": "none"}
LOCAL_SETTINGS = {"max_tokens": MAX_TOKENS, "temperature": 0}
DIRECT = "Return one JSON action object only. Keep calculations concise."
SKILL_SOURCE = Path(__file__).with_name("tail_skills.json")
SKILLS = json.loads(SKILL_SOURCE.read_text(encoding="utf-8"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def source_pins():
    return {"verifier": gym.source_sha256(), "runner": sha256(Path(__file__).read_bytes()),
            "skills": sha256(SKILL_SOURCE.read_bytes())}


def task_set(tasks):
    return gym.digest(sorted((t["root_id"], t["task_sha256"]) for t in tasks))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def append_row(stream, record):
    stream.write(gym.canonical(record) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def body_for(route, task, arm, rejected=None):
    request = {"task": task, "request": DIRECT, "repair": None}
    if arm in MECHANISM_ARMS:
        request["method"] = SKILLS[task["family"]]["method"]
        if arm == "mechanism_check":
            request["check"] = SKILLS[task["family"]]["check"]
    if arm == "repair":
        capture = rejected["capture"]
        request["repair"] = {
            "submitted": rejected["proposal"],
            "feedback": capture.get("parse_error") or rejected["verification"]["reason"],
            "instruction": "Recalculate from the stated rules and return a corrected JSON action.",
        }
    settings = LOCAL_SETTINGS if route["local"] else HOSTED_SETTINGS
    return {"model": route["model"], "messages": [{"role": "user", "content": gym.canonical(request)}],
            **settings}


def record_attempt(task, arm, capture):
    proposal = {"kind": "capture_failed"}
    if capture["status"] == 200:
        try:
            result = json.loads(capture["response"], parse_constant=proposer._reject_nonfinite)
            served = result.get("model")
            capture["returned_model"] = served
            if served != capture["request"]["model"]:
                raise ValueError("provider model identity mismatch")
            choice = result["choices"][0]
            content = choice["message"]["content"]
            capture["usage"] = result.get("usage")
            capture["finish_reason"] = choice.get("finish_reason")
            if content is None:
                raise ValueError("no final content")
            proposal = proposer._decode(content)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            capture["parse_error"] = str(exc)[:160]
    record = gym.make_record(task, proposal, origin="inkling_model", attempt=int(arm == "repair"))
    record["episode_id"] = f'{task["root_id"]}:{arm}'
    record.update(arm=arm, capture=capture)
    record["record_sha256"] = gym.digest({k: v for k, v in record.items() if k != "record_sha256"})
    return record


def request_once(client, route, task, arm, rejected):
    body = body_for(route, task, arm, rejected)
    headers = {"Authorization": "Bearer " + route["key"]} if route["key"] else {}
    started = time.monotonic()
    capture = {"request": body, "request_sha256": gym.digest(body), "status": None,
               "endpoint_sha256": sha256(route["base"].encode()),
               "utc": datetime.now(timezone.utc).isoformat(), "published_model_usd": 0}
    try:
        with client.stream("POST", route["base"] + "/chat/completions", json=body, headers=headers) as response:
            raw = bytearray()
            for chunk in response.iter_bytes():
                raw.extend(chunk[:proposer.MAX_RESPONSE + 1 - len(raw)])
                if len(raw) > proposer.MAX_RESPONSE:
                    raise ValueError("response bound")
            payload = raw.decode(errors="replace")
            if route["key"]:
                payload = payload.replace(route["key"], "[redacted]")
            capture.update(status=response.status_code, response=payload, response_sha256=sha256(raw),
                           retry_after=response.headers.get("retry-after"),
                           request_id=response.headers.get("x-request-id"))
    except (httpx.HTTPError, ValueError) as exc:
        capture["transport_error"] = type(exc).__name__
    capture["elapsed_seconds"] = time.monotonic() - started
    return record_attempt(task, arm, capture)


def record_index(rows, tasks):
    expected = {t["root_id"]: t["task_sha256"] for t in tasks}
    records = {}
    for row in rows:
        key = row["root_id"], row["arm"]
        if expected.get(row["root_id"]) != row["task"]["task_sha256"]:
            raise ValueError("trajectory outside panel custody")
        if row["record_sha256"] != gym.digest({k: v for k, v in row.items() if k != "record_sha256"}):
            raise ValueError("trajectory SHA mismatch")
        if key in records:
            raise ValueError("duplicate model trajectory")
        records[key] = row
    return records


def run_capture(out, tasks, arms, workers, smoke=None):
    route = proposer.route_from_env()
    if route is None:
        raise ValueError("no authorized Inkling route")
    if route["local"] and route["model"].lower() not in {
        "inkling-2-mini", "thinkingmachines/inkling-2-mini", proposer.FREE_MODEL.lower(),
    }:
        raise ValueError("local endpoint must report an exact Inkling-2-Mini identity")
    out.mkdir(parents=True, exist_ok=True)
    output = out / "trajectories.jsonl"
    plan = {"root_manifest_sha256": task_set(tasks), "arms": list(arms),
            "settings": LOCAL_SETTINGS if route["local"] else HOSTED_SETTINGS,
            "model": route["model"], "source_sha256": source_pins(), "tasks": len(tasks),
            "max_tasks_per_batch": BATCH_SIZE, "max_repairs_per_root": 1}
    plan_file = out / "plan.json"
    if plan_file.exists():
        if json.loads(plan_file.read_text()) != plan:
            raise ValueError("resume plan changed")
    else:
        write_json(plan_file, plan)
    existing = read_rows(output)
    with output.open("a", encoding="utf-8") as stream:
        if not existing and smoke is not None:
            seed = read_rows(smoke)
            record_index(seed, tasks)
            for row in seed:
                append_row(stream, row)
            existing.extend(seed)
        records = record_index(existing, tasks)
        limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
        with httpx.Client(timeout=TIMEOUT, limits=limits, follow_redirects=False,
                          trust_env=not route["local"]) as client, ThreadPoolExecutor(max_workers=workers) as pool:
            run_batches(stream, records, tasks, arms, pool, client, route, out.name)
    return records


def run_batches(stream, records, tasks, arms, pool, client, route, stage):
    for start in range(0, len(tasks), BATCH_SIZE):
        batch = tasks[start:start + BATCH_SIZE]
        for arm in arms:
            futures = []
            for task in batch:
                root = task["root_id"]
                if (root, arm) in records:
                    continue
                prior = records.get((root, "direct"))
                if arm == "repair" and (
                    prior is None or prior["verification"]["passed"] or prior["capture"]["status"] != 200
                ):
                    continue
                futures.append(pool.submit(request_once, client, route, task, arm, prior))
            statuses = Counter()
            for future in as_completed(futures):
                row = future.result()
                append_row(stream, row)
                records[row["root_id"], arm] = row
                statuses[str(row["capture"]["status"])] += 1
            if futures:
                print(gym.canonical({"stage": stage, "start": start, "arm": arm,
                                     "new_records": len(futures), "http": dict(statuses)}), flush=True)
            if any(statuses[code] for code in ("401", "403", "402")):
                raise RuntimeError("capture stopped after the provider denied access")
            if len(futures) >= 6 and len(statuses) == 1 and "200" not in statuses:
                raise RuntimeError("capture stopped after a batch received no HTTP success")


def token_counts(rows):
    usage = []
    for row in rows:
        cap = row["capture"]
        data = cap.get("usage")
        if data is None and cap["status"] == 200:
            data = json.loads(cap["response"]).get("usage")
        if isinstance(data, dict) and all(type(data.get(k)) is int for k in ("prompt_tokens", "completion_tokens")):
            usage.append(data)
    prompt = sum(u["prompt_tokens"] for u in usage)
    completion = sum(u["completion_tokens"] for u in usage)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
            "calls_with_usage": len(usage)}


def score(tasks, records, arms, *, depth=False):
    groups = {"all": tasks, **{f: [t for t in tasks if t["family"] == f] for f in gym.FAMILIES}}
    if depth:
        for task in tasks:
            if task["family"] == "depth_boundary":
                answer = gym.oracle(task)
                word = answer["word"]
                bucket = f'first_failure_{len(word)}' if word is not None else f'censored_at_{answer["safe_through"]}'
            elif task["family"] == "alias_witness":
                word = gym.oracle(task)["word"]
                bucket = "equivalent" if word is None else f"shortest_word_{len(word)}"
            else:
                continue
            groups.setdefault(f'{task["family"]}/{bucket}', []).append(task)
    result = {}
    for group, subset in groups.items():
        columns = {}
        for arm in arms:
            calls, correct, observed, service_errors = [], 0, 0, 0
            for task in subset:
                root = task["root_id"]
                first = records.get((root, "direct" if arm == "repair" else arm))
                repair = records.get((root, "repair")) if arm == "repair" else None
                rows = [row for row in (first, repair) if row is not None]
                calls.extend(rows)
                observed += int(first is not None)
                service_errors += sum(row["capture"]["status"] != 200 for row in rows)
                correct += int(any(row["verification"]["passed"] for row in rows))
            tokens = token_counts(calls)
            columns[arm] = {
                "verified": correct, "roots": len(subset), "roots_attempted": observed,
                "accuracy": correct / len(subset) if subset else None,
                "api_calls": len(calls), "service_errors": service_errors, **tokens,
                "tokens_per_verified_solution": tokens["total_tokens"] / correct
                if correct and len(calls) == tokens["calls_with_usage"] else None,
                "reported_tokens_per_verified_solution": tokens["total_tokens"] / correct if correct else None,
                "total_request_seconds": sum(row["capture"]["elapsed_seconds"] for row in calls),
                "published_model_usd": 0,
            }
        if "repair" in columns:
            direct, repair = columns["direct"], columns["repair"]
            gained = repair["verified"] - direct["verified"]
            eligible = sum((t["root_id"], "repair") in records for t in subset)
            columns["repair_uplift"] = {"additional_verified": gained, "repair_attempts": eligible,
                                        "percentage_points": 100 * gained / len(subset) if subset else None}
        result[group] = columns
    return result


def freeze(out, tasks, arms, summary):
    metrics = summary["all"]
    ranking = sorted(arms, key=lambda arm: (-metrics[arm]["verified"], metrics[arm]["total_tokens"], arm))
    best_mechanism = next(arm for arm in ranking if arm in MECHANISM_ARMS)
    plan = json.loads((out / "dev/plan.json").read_text())
    frozen = {
        "winner": ranking[0], "ranking": ranking, "mechanism_arm": best_mechanism,
        "source_sha256": source_pins(), "settings": plan["settings"], "dev_tasks": task_set(tasks),
        "dev_trajectories_sha256": sha256((out / "dev/trajectories.jsonl").read_bytes()),
        "selection_rule": "verified roots descending, total reported tokens ascending, arm name ascending",
        "model": plan["model"],
    }
    path = out / "freeze.json"
    if path.exists():
        if json.loads(path.read_text()) != frozen:
            raise ValueError("development freeze changed")
    else:
        write_json(path, frozen)
    return frozen


def validate_custody(panels):
    used = set()
    for tasks in panels:
        roots = {t["root_id"] for t in tasks}
        if len(roots) != len(tasks) or roots & used:
            raise ValueError("root split collision")
        used.update(roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--phase", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--workers", type=int, choices=range(1, BATCH_SIZE + 1), default=BATCH_SIZE)
    args = parser.parse_args()
    train = gym.make_tasks("train", PANEL_SIZE)
    dev = gym.make_tasks("dev", DEV_COUNT)
    validate_custody((train, dev))
    args.out.mkdir(parents=True, exist_ok=True)

    if args.phase == "train":
        if args.smoke is None:
            parser.error("training capture requires the smoke trajectory file")
        smoke = read_rows(args.smoke)
        smoke_tasks = gym.make_tasks("train", 12)
        smoke_index = record_index(smoke, smoke_tasks)
        if sum(arm == "direct" for _, arm in smoke_index) != 12:
            raise ValueError("complete the 12-root smoke first")
        if not all(any(row["capture"]["status"] == 200 for row in smoke if row["family"] == family)
                   for family in gym.FAMILIES):
            raise ValueError("smoke needs a successful provider response in each family")
        tasks, arms = train, ("direct", "repair", "mechanism")
    elif args.phase == "dev":
        tasks, arms = dev, CAPTURE_ARMS
    else:
        if not (args.out / "freeze.json").exists():
            raise ValueError("test evaluation requires the development freeze")
        development = json.loads((args.out / "dev/summary.json").read_text())
        frozen = freeze(args.out, dev, CAPTURE_ARMS, development)
        route = proposer.route_from_env()
        if route is None or route["model"] != frozen["model"]:
            raise ValueError("test route differs from the frozen development model")
        settings = LOCAL_SETTINGS if route["local"] else HOSTED_SETTINGS
        if settings != frozen["settings"]:
            raise ValueError("test settings differ from the development freeze")
        tasks = gym.make_tasks("test", PANEL_SIZE)
        validate_custody((train, dev, tasks))
        arms = ("direct", "repair", frozen["mechanism_arm"])

    path = args.out / args.phase
    records = run_capture(path, tasks, arms, args.workers, args.smoke if args.phase == "train" else None)
    summary = score(tasks, records, arms, depth=True)
    write_json(path / "summary.json", summary)
    if args.phase == "dev":
        freeze(args.out, dev, arms, summary)
    print(gym.canonical({"stage": args.phase, "summary": summary["all"]}), flush=True)


if __name__ == "__main__":
    main()
