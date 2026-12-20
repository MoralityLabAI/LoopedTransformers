"""Trusted host for a persistent Lean process. MCP does not accept Lean source."""

import json
import os
import shlex
import subprocess
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def line(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def rows(p):
    with p.open(encoding="utf8") as f:
        for s in f:
            yield json.loads(s)


def save(p, data):
    b = data.encode()
    if p.exists():
        if p.read_bytes() != b:
            raise ValueError(f"Replay mismatch in {p.name}")
    else:
        with p.open("xb") as f:
            f.write(b)


def command(root):
    mods = root.resolve()
    if os.name == "nt":
        if mods.drive.lower() != "c:":
            raise ValueError("Use the C drive for WSL proofs or run natively")
        d = shlex.quote((Path("/mnt/c") / mods.relative_to(mods.anchor)).as_posix())
        cmd = (
            'cd "$HOME/lcgrt-leandojo-gym/Resolution" && export LEAN_PATH='
            + d
            + ' && exec "$HOME/.elan/bin/lake" env lean -s 65536 --run '
            + d
            + "/Server.lean"
        )
        return [
            "wsl.exe",
            "-d",
            os.environ.get("LCGRT_WSL_DISTRO", "Yukon-Ubuntu24"),
            "--exec",
            "bash",
            "-lc",
            cmd,
        ]
    return ["lake", "env", "lean", "-s", "65536", "--run", str(mods / "Server.lean")]


@contextmanager
def kernel(modules):
    env = dict(os.environ)
    if os.name != "nt":
        env["LEAN_PATH"] = str(modules.resolve())
    proc = subprocess.Popen(command(modules), stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    try:

        def receive():
            x = proc.stdout.readline()
            if not x:
                raise RuntimeError(f"Lean stopped, return code {proc.poll()}")
            return json.loads(x)

        hello = receive()
        if hello.get("lean") != "4.33.1":
            raise RuntimeError(f"Unexpected Lean version {hello}")

        def check(p, paths, verbose=False):
            ops = [[{"method": k, "lemmaName": n} for k, n in path] for path in paths]
            proc.stdin.write((line([p, [ops, verbose]]) + "\n").encode())
            proc.stdin.flush()
            out = receive()
            if len(out) != len(paths):
                raise RuntimeError("Unmatched Lean result")
            for r in out:
                if r["status"] == "solved" and not set(r["axioms"]) <= {
                    "propext",
                    "Classical.choice",
                    "Quot.sound",
                }:
                    raise ValueError("Unexpected axioms")
            return out

        yield check
    finally:
        proc.stdin.close()
        proc.wait(timeout=60)
        proc.stdout.close()
        if proc.returncode:
            raise RuntimeError(f"Lean exit {proc.returncode}")
