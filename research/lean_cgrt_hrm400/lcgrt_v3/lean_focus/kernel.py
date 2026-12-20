"""One local Lean process. Compile every independent attempt from the same environment."""

import json
import os
import re
import shlex
from hashlib import sha256
from pathlib import Path
from queue import Empty, Queue
from subprocess import PIPE, Popen
from threading import Thread
from time import perf_counter

from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_router.ledger import axiom_check
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

DIR = Path(__file__).resolve().parent


def digest(x):
    return sha256(
        x.encode() if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def write(path, x):
    with path.open("xb") as out:
        out.write((encode(x) + "\n").encode())


def source(task, path, probe=False):
    name = "focus_" + task["key"]
    if not re.fullmatch(r"focus_[0-9a-f]{12}", name) or digest(task["header"])[:12] != task["key"]:
        raise ValueError("Unbound target")
    for n in path:
        if not SAFE.fullmatch(n) or AntiCheatFilter.violation(n) or len(n) > 200:
            raise ValueError("Invalid declaration")
    body = ["apply _root_." + n + " <;> first | assumption | rfl | skip" for n in path]
    if not body:
        body.append("all_goals first | assumption | rfl | skip")
    if probe:
        body.append("recordTargets")
    return (
        "import Mathlib\n\ntheorem "
        + name
        + " "
        + task["header"]
        + " := by\n  "
        + "\n  ".join(body)
        + "\n\n#print axioms "
        + name
        + "\n"
    )


def outcome(task, rec):
    if type(rec["ns"]) != int or rec["ns"] < 0:
        raise ValueError("Invalid compiler time")
    if rec["errors"]:
        if rec["targets"] and all(e.startswith("unsolved goals") for e in rec["errors"]):
            return "open"
        return "failed"
    if (
        rec["targets"]
        or len(rec["reports"]) != 1
        or axiom_check("focus_" + task["key"], rec["reports"][0]) is None
    ):
        raise ValueError("Invalid proof receipt")
    return "solved"


def command(folder=DIR):
    if os.name != "nt":
        return ["lake", "env", "lean", "--run", str(folder / "Server.lean"), str(folder / "Shapes.lean")]
    if folder.drive.lower() != "c:":
        raise ValueError("Use a local C drive bundle or run natively from a trusted Lake project")
    base = Path("/mnt/c") / folder.relative_to(folder.anchor)
    args = " ".join(shlex.quote((base / f).as_posix()) for f in ("Server.lean", "Shapes.lean"))
    shell = 'cd "$HOME/lcgrt-leandojo-gym/Resolution" && exec "$HOME/.elan/bin/lake" env lean --run ' + args
    return ["wsl.exe", "-d", os.environ.get("LCGRT_WSL_DISTRO", "Yukon-Ubuntu24"), "--", "bash", "-lc", shell]


class Kernel:
    def __init__(self):
        self.q = Queue()

    def read(self):
        try:
            line = self.q.get(timeout=240)
        except Empty as exc:
            raise TimeoutError("Lean did not return a result") from exc
        if not line:
            raise RuntimeError("Lean exited without returning a result")
        return json.loads(line)

    def reader(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line)
        finally:
            self.q.put(None)

    def __enter__(self):
        t = perf_counter()
        self.proc = Popen(command(), stdin=PIPE, stdout=PIPE, encoding="utf8", bufsize=1)
        self.thread = Thread(target=self.reader, daemon=True)
        self.thread.start()
        try:
            self.ready = self.read()
            if self.ready != {"lean": "4.33.1"}:
                raise ValueError("Expected Lean 4.33.1")
            self.startup = perf_counter() - t
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        from subprocess import TimeoutExpired

        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=12)
        except TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.thread.join(timeout=5)
        self.proc.stdout.close()
        if self.proc.returncode and args[0] is None:
            raise RuntimeError("Lean worker failed")

    def attempt(self, task, path, probe=True):
        src = source(task, path, probe)
        start = perf_counter()
        self.proc.stdin.write(encode(src.removeprefix("import Mathlib\n")) + "\n")
        self.proc.stdin.flush()
        result = self.read()
        return {
            "path": list(path),
            "source": digest(src),
            "status": outcome(task, result),
            "result": result,
            "seconds": perf_counter() - start,
        }
