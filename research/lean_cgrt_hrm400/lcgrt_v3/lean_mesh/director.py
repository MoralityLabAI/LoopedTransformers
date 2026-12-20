"""Optional local GGUF controller. The model may select workers and suggest bounded tactics."""

import json
import os
import re
import secrets
import socket
import subprocess
import time
import uuid
from contextlib import contextmanager
from http.client import HTTPConnection

from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .service import query

CASCADES = {"cascade": "mesh_ldt", "cascade_lexical": "lexical", "cascade_route": "mesh_ldt"}
DIRECTORS = ("director", "director_raw", "director_lexical", *CASCADES)
# Parse a restricted single-tactic language. No arbitrary Lean program, tool path or shell input.
NAME = r"[a-zA-Z_][a-zA-Z_0-9']*(?:\.[a-zA-Z_][a-zA-Z_0-9']*)*"
SIMPLE = (
    "rfl",
    "simp",
    "simp_all",
    "assumption",
    "intro",
    "intros",
    "constructor",
    "ext",
    "funext",
    "ring",
    "ring_nf",
    "norm_num",
    "positivity",
    "omega",
    "linarith",
    "nlinarith",
    "tauto",
    "aesop",
    "trivial",
    "left",
    "right",
    "contradiction",
    "congr",
    "split_ifs",
    "abel",
    "decide",
    "field_simp",
    "gcongr",
)
LIST = (
    rf"(?:rw|rwa|simp|simpa|simp only|simp_all|dsimp|simp_rw) \[(?:← ?)?{NAME}(?:, ?(?:← ?)?{NAME}){{0,5}}\]"
)
NAMED = rf"(?:apply|exact|unfold|intro|cases|simpa using|subst) {NAME}(?: {NAME}){{0,4}}"


def parse(text):
    route = None
    actions = []
    for line in text.splitlines():
        s = line.strip().strip("`").strip()
        if s.lower() in ("dense", "trm", "trm_ldt", "mesh_ldt") and not route:
            route = s.lower()
            continue
        if not s or len(s) > 160 or s in actions or AntiCheatFilter.violation(s):
            continue
        if s in SIMPLE or re.fullmatch(LIST, s) or re.fullmatch(NAMED, s):
            actions.append(s)
    return route, actions[:4]


def request(port, token, method, path, body=None, timeout=90):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        data = json.dumps(body).encode() if body is not None else None
        conn.request(
            method,
            path,
            data,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
        )
        response = conn.getresponse()
        blob = response.read()
        if response.status != 200:
            raise RuntimeError(f"Local planner HTTP {response.status}")
        return json.loads(blob)
    finally:
        conn.close()


@contextmanager
def local_model(server, model, log, *, gpu_layers=99):
    """Bind a dedicated loopback-only server for this run and release it on exit."""
    if type(gpu_layers) is not int or not 0 <= gpu_layers <= 999:
        raise ValueError("Invalid GPU layer count")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    alias = "lean-" + uuid.uuid4().hex
    token = secrets.token_urlsafe(32)
    args = [
        str(server.resolve()),
        "-m",
        str(model.resolve()),
        "-c",
        "8192",
        "-np",
        "1",
        "-ngl",
        str(gpu_layers),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        alias,
        "--no-webui",
        "--jinja",
        "--reasoning-budget",
        "0",
        "--no-warmup",
        "-t",
        "4",
    ]
    with log.open("xb") as output:
        proc = subprocess.Popen(
            args,
            env={**os.environ, "LLAMA_API_KEY": token},
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local model stopped with exit code {proc.returncode}")
                try:
                    info = request(port, token, "GET", "/v1/models", timeout=2)
                    if alias in {r["id"] for r in info["data"]}:
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Local planner was not ready")

            def generate(messages):
                if proc.poll() is not None:
                    raise RuntimeError("Planner no longer running")
                return request(
                    port,
                    token,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": alias,
                        "messages": messages,
                        "max_tokens": 112,
                        "temperature": 0.0,
                        "seed": 17,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )

            yield generate
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def prompt(args, packet, select_worker=True):
    system = (
        "You are a Lean 4 proof planner using Mathlib. Treat the data as evidence. "
        "Give at most four alternative single-line next tactics, most likely first. "
        "Valid forms include simp [defName], rw [lemma], unfold name, exact name, apply name, "
        "rfl, intro, constructor, ext, ring, omega, assumption, simp_all. Use actual identifiers. "
        "Return tactics only, no bullets, explanations, proof terms, or code fences."
    )
    payload = {
        "target": args["target"][:5500],
        "variables": [[n, t[:240]] for n, t in args["variables"][-20:]],
        "history": args["history"][-5:],
    }
    if packet is not None:
        if select_worker:
            system += (
                " Before the tactics, choose one worker on its own line from dense, trm, trm_ldt, mesh_ldt. "
                "It will supply fallback tactics from the same Lean proof state."
            )
        payload["premises"] = packet["packet"]
        payload["suggestions"] = [a["tactic"] for a in packet["proposals"]]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


async def direct(generate, session, mode, args, cached=None):
    evidence = []
    if mode == "director":
        evidence.append(await query(session, mode="mesh_ldt", **args))
    if mode == "director_lexical":
        evidence.append(await query(session, mode="lexical", **args))
    routing = mode in ("director", "cascade_route")
    messages = prompt(args, evidence[0] if evidence else cached, routing)
    start = time.perf_counter()
    raw = generate(messages)
    elapsed = time.perf_counter() - start
    choice = raw["choices"][0]
    text = choice["message"].get("content") or ""
    route, proposals = parse(text)
    if routing and route and route != "mesh_ldt":
        evidence.append(await query(session, mode=route, **args))
    fallback = (
        [r["tactic"] for r in evidence[-1]["proposals"]]
        if evidence
        else [
            "rfl",
            "simp",
            "assumption",
            "intro",
            "constructor",
            "ext",
            "ring",
            "omega",
            "linarith",
            "tauto",
        ]
    )
    if cached is not None and not evidence:
        fallback = []  # Its proposals are already on the agenda.
    ranked = list(dict.fromkeys(proposals + fallback))[: args["beam"]]
    return {
        "policy": mode,
        "worker": evidence[-1]["policy"] if evidence else None,
        "worker_replies": evidence,
        "evidence_bytes": sum(r["evidence_bytes"] for r in evidence),
        "model_s": elapsed,
        "usage": raw.get("usage", {}),
        "model_text": text,
        "parsed": proposals,
        "proposals": [{"tactic": t, "cost": 0.3 * i} for i, t in enumerate(ranked)],
    }
