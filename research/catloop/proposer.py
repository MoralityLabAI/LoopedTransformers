"""Bounded Inkling-2-Mini proposals through an explicitly configured route."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .gym import FAMILIES, canonical, digest, make_record, make_tasks, write_run

FREE_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_RESPONSE = 262144


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


def route_from_env() -> dict | None:
    """Reuse the documented DataGoblin environment names; never choose another provider."""
    key = os.environ.get("TINKER_API_KEY")
    base = os.environ.get("INKY_BASE_URL") or (FREE_BASE if key else None)
    if base is None:
        return None
    base = base.rstrip("/")
    model = os.environ.get("INKY_MODEL") or (FREE_MODEL if base == FREE_BASE else None)
    api_key = os.environ.get("INKY_API_KEY") or (key if base == FREE_BASE else None)
    parts = urlsplit(base)
    local = parts.hostname in {"127.0.0.1", "localhost", "::1"}
    if parts.username or parts.password or parts.query or parts.fragment or not parts.path.endswith("/v1"):
        raise ValueError("invalid credential-free endpoint URL")
    if base == FREE_BASE:
        if model != FREE_MODEL or not api_key:
            raise ValueError("the documented hosted route requires its free model and credential")
    elif not (local and parts.scheme == "http" and model and "inkling" in model.lower()):
        raise ValueError("route must be the documented free Inkling model or explicitly configured local Inkling")
    return {"base": base, "model": model, "key": api_key, "local": local}


def _prompt(task: dict, previous: dict | None = None) -> str:
    request = {"task": task, "allowed_actions": {
        "rewrite": {"kind": "rewrite", "rule": list(FAMILIES[:3]), "path": "list of child indexes"},
        "accumulate": {"kind": "accumulate", "gradient": "list of exact integer sums"},
        "schedule": {"kind": "schedule", "interval": "integer"},
    }}
    if previous:
        request["repair"] = previous
    return "Return one JSON action object that satisfies the task. " + canonical(request)


def _reject_nonfinite(value: str):
    raise ValueError("non-finite JSON number")


def _decode(content: str) -> dict:
    if not isinstance(content, str):
        raise TypeError("proposal content must be text")
    if len(content.encode()) > 8192:
        raise ValueError("proposal text bound")
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    value = json.loads(content, parse_constant=_reject_nonfinite)
    if not isinstance(value, dict):
        raise TypeError("proposal must be one JSON object")
    return value


def capture(*, count: int = 5, split: str = "train", max_tokens: int = 1024,
            timeout_seconds: int = 30, repairs: int = 1, gym_version: str = "legacy") -> dict:
    if not (1 <= count <= 20 and 64 <= max_tokens <= 4096 and 1 <= timeout_seconds <= 60 and repairs in (0, 1)):
        raise ValueError("capture exceeds bounded pilot limits")
    if gym_version not in ("legacy", "tail"):
        raise ValueError("unknown gym version")
    if gym_version == "tail":
        from . import tail_gym

        task_factory, record_factory = tail_gym.make_tasks, tail_gym.make_record
    else:
        task_factory, record_factory = make_tasks, make_record
    route = route_from_env()
    summary = {"schema": "catloop.proposer.receipt.v1", "requested_tasks": count, "split": split,
               "gym_version": gym_version,
               "model_calls": 0, "accepted": 0, "status": "blocked_missing_inkling_route",
               "parsed_proposals": 0, "capture_errors": 0,
               "max_tokens_per_call": max_tokens, "max_calls": count * (1 + repairs),
               "training_ready": False}
    if route is None:
        return {"records": [], "summary": summary}
    summary.update(model=route["model"], status="completed",
                   endpoint_sha256=hashlib.sha256(route["base"].encode()).hexdigest())
    handlers = [_NoRedirect()]
    if route["local"]:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    records = []
    stop_capture = False
    for task in task_factory(split, count):
        prior = None
        for attempt in range(1 + repairs):
            prompt = _prompt(task, prior) if gym_version == "legacy" else canonical(
                {"task": task, "repair": prior, "request": "Return one JSON action object only."})
            body = {"model": route["model"], "messages": [{"role": "user", "content": prompt}]}
            if route["local"]:
                body.update(max_tokens=max_tokens, temperature=0)
            else:
                body.update(max_completion_tokens=max_tokens, temperature=0.2, reasoning_effort="none")
            headers = {"Content-Type": "application/json"}
            if route["key"]:
                headers["Authorization"] = "Bearer " + route["key"]
            req = urllib.request.Request(route["base"] + "/chat/completions", canonical(body).encode(), headers)
            summary["model_calls"] += 1
            try:
                with opener.open(req, timeout=timeout_seconds) as response:
                    raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    raise ValueError("response bound")
                result = json.loads(raw, parse_constant=_reject_nonfinite)
                content = result["choices"][0]["message"]["content"]
                proposal = _decode(content)
                summary["parsed_proposals"] += 1
                record = record_factory(task, proposal, origin="inkling_model", attempt=attempt)
                record["capture"] = {"response_sha256": hashlib.sha256(raw).hexdigest(),
                                     "returned_model": result.get("model"), "usage": result.get("usage"),
                                     "finish_reason": result["choices"][0].get("finish_reason")}
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                record = record_factory(task, {"kind": "capture_failed"}, origin="inkling_model", attempt=attempt)
                record["capture"] = {"status": type(exc).__name__, "http_status": getattr(exc, "code", None)}
                summary["capture_errors"] += 1
                if getattr(exc, "code", None) in (401, 403):
                    stop_capture = True
                    summary["stop_reason"] = "authentication_rejected"
            record["record_sha256"] = digest({k: v for k, v in record.items() if k != "record_sha256"})
            records.append(record)
            if stop_capture:
                break
            if record["verification"]["passed"]:
                summary["accepted"] += 1
                break
            prior = {"proposal": record["proposal"], "reason": record["verification"]["reason"]}
        if stop_capture:
            break
    summary["records"] = len(records)
    summary["rejected"] = sum(not r["verification"]["passed"] for r in records)
    if summary["parsed_proposals"] == 0:
        summary["status"] = "failed_capture"
    elif summary["capture_errors"]:
        summary["status"] = "partial_capture"
    return {"records": records, "summary": summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="train")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--gym", choices=("legacy", "tail"), default="legacy")
    args = parser.parse_args(argv)
    result = capture(count=args.count, split=args.split, max_tokens=args.max_tokens, gym_version=args.gym)
    print(json.dumps(write_run(args.out, result), sort_keys=True))
    return 0 if result["summary"]["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
