"""Unified LeanDojo-v2 + PyPantograph multi-step Lean 4 gym bridge.

Runs seamlessly from:
  - Windows host Python (spawning a persistent `wsl.exe -d <distro>` stdio worker
    calling `wsl_worker.py` in the configured WSL2 venv), OR
  - Native Linux / WSL2 Python (spawning `wsl_worker.py` directly as a local subprocess).

Implements `lcgrt_v3.gleaned_kit.KernelClient` (`apply_tactic -> KernelStepOutcome`) so
`SafeKernelNegativeMiner`, `SoftQuarantineFrontier`, and `PerNodeOrthogonalCarry` plug
directly into live multi-step Lean / Mathlib search with mandatory standalone `#print axioms`
certification and strict seal-guard enforcement.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence, Set, Tuple

from lcgrt_v3.gleaned_kit import (
    KernelStepOutcome,
    SafeKernelNegativeMiner,
    SoftQuarantineFrontier,
)


DEFAULT_ALLOWED_AXIOMS: Tuple[str, ...] = ("propext", "Classical.choice", "Quot.sound")

_FORBIDDEN_TOKEN_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])"
    r"(sorry|admit|axiom|native_decide|set_option|unsafe|implemented_by|extern|partial|macro|syntax|elab)"
    r"(?:$|[^A-Za-z0-9_])"
    r"|(?:#eval|#print|#check|#reduce)",
    re.MULTILINE,
)

# Sealed split tokens matching our campaign discipline (LSA-02K, lcgrt-v1/mirror, mathlib-c3)
_SEALED_PATH_TOKENS = (
    "test_file",
    "test_long",
    "test_family",
    "test_id",
    "test_depth",
    "test_dep",
    "test_mirror",
    "ordinary_test",
    "ood_family",
    "20261204",
)


class AntiCheatFilter:
    """Rejects proof shortcuts, axioms, meta escapes, and Lean tabs before kernel execution."""

    @staticmethod
    def violation(text: str) -> Optional[str]:
        if not text or not text.strip():
            return "empty tactic/statement"
        if "\t" in text:
            return "tab character rejected"
        m = _FORBIDDEN_TOKEN_RE.search(text)
        if m:
            tok = m.group(1) or m.group(0).strip()
            return f"forbidden token: {tok!r}"
        return None

    @classmethod
    def check(cls, text: str) -> None:
        v = cls.violation(text)
        if v is not None:
            raise ValueError(f"AntiCheatFilter rejected input: {v}")


class SealGuard:
    """Prevents sealed evaluation splits or sealed Mathlib declarations from entering gym datasets."""

    def __init__(
        self,
        sealed_decls: Optional[Iterable[str]] = None,
        sealed_files: Optional[Iterable[str]] = None,
    ) -> None:
        self.sealed_decls: Set[str] = {str(x).strip() for x in (sealed_decls or []) if str(x).strip()}
        self.sealed_files: Set[str] = {
            str(x).replace("\\", "/").strip().lower() for x in (sealed_files or []) if str(x).strip()
        }

    @classmethod
    def from_manifest(cls, path: Path) -> "SealGuard":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            sealed_decls=raw.get("sealed_decls") or raw.get("decls") or [],
            sealed_files=raw.get("sealed_files") or raw.get("files") or [],
        )

    def assert_allowed_path(self, path_like: str | Path) -> None:
        norm = str(path_like).replace("\\", "/").lower()
        for tok in _SEALED_PATH_TOKENS:
            if tok in norm:
                raise PermissionError(f"SealGuard blocked sealed split path token {tok!r}: {path_like}")
        for sf in self.sealed_files:
            if sf and (norm == sf or norm.endswith("/" + sf)):
                raise PermissionError(f"SealGuard blocked sealed file: {path_like}")

    def assert_allowed_task(self, full_name: str = "", file_path: str = "", split: str = "") -> None:
        if split:
            self.assert_allowed_path(split)
        if file_path:
            self.assert_allowed_path(file_path)
            # Mathlib/Algebra is held out as test_family in mathlib-c3
            norm_fp = file_path.replace("\\", "/")
            if "Mathlib/Algebra/" in norm_fp or norm_fp.startswith("Mathlib/Algebra"):
                raise PermissionError(f"SealGuard blocked Mathlib/Algebra (mathlib-c3 test_family): {file_path}")
        if full_name and full_name.strip() in self.sealed_decls:
            raise PermissionError(f"SealGuard blocked sealed declaration: {full_name}")


@dataclass(frozen=True)
class PantographConfig:
    """Configuration for launching the WSL2 or native Linux Pantograph + LeanDojo-v2 worker."""

    wsl_distro: str = field(default_factory=lambda: os.environ.get("LCGRT_WSL_DISTRO", "Yukon-Ubuntu24"))
    wsl_python: str = field(
        default_factory=lambda: os.environ.get(
            "LCGRT_LEANDOJO_PY", "$HOME/lcgrt-leandojo-gym/.venv/bin/python"
        )
    )
    imports: Tuple[str, ...] = ("Init",)
    project_path: Optional[str] = None
    core_options: Tuple[str, ...] = ()
    timeout_s: int = 60
    allowed_axioms: Tuple[str, ...] = DEFAULT_ALLOWED_AXIOMS
    force_native: bool = False


@dataclass(frozen=True)
class ProofGoal:
    index: int
    id: str
    target: str
    variables: Tuple[Tuple[str, str], ...]
    name: Optional[str] = None
    mode: str = "TACTIC"
    pretty: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProofGoal":
        vlist = tuple((str(v.get("name") or "_"), str(v.get("type", ""))) for v in d.get("variables", []))
        return cls(
            index=int(d.get("index", 0)),
            id=str(d.get("id", "")),
            target=str(d.get("target", "")),
            variables=vlist,
            name=d.get("name"),
            mode=str(d.get("mode", "TACTIC")),
            pretty=str(d.get("pretty", "")),
        )


@dataclass(frozen=True)
class ProofState:
    state_id: str
    state_hash: str
    goals: Tuple[ProofGoal, ...]
    is_solved: bool
    statement: str = ""
    parent_id: Optional[str] = None
    last_tactic: Optional[str] = None
    proof_trace: Tuple[str, ...] = ()

    @property
    def n_goals(self) -> int:
        return len(self.goals)

    @property
    def primary_target(self) -> str:
        return self.goals[0].target if self.goals else ""


@dataclass(frozen=True)
class CertResult:
    passed: bool
    reason: str
    axioms: Tuple[str, ...]
    source_sha256: str = ""
    lean_version: str = ""
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class GymTask:
    full_name: str
    statement: str
    file_path: str = ""
    imports: Tuple[str, ...] = ("Init",)
    source: str = "manual"
    url: str = ""
    commit: str = ""


@dataclass
class SearchOutcome:
    solved: bool
    certified: bool
    proof_tactics: List[str]
    cert: Optional[CertResult]
    expansions: int
    visited_states: int
    quarantined: int = 0
    rescued: int = 0
    error: Optional[str] = None


def _win_to_wsl_path(p: Path) -> str:
    resolved = str(p.resolve())
    if len(resolved) >= 2 and resolved[1] == ":":
        drive = resolved[0].lower()
        rest = resolved[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return resolved.replace("\\", "/")


def load_leandojo_v2_tasks(
    db_json_path: str | Path,
    *,
    seal_guard: Optional[SealGuard] = None,
    max_tasks: Optional[int] = None,
    include_sorry: bool = True,
) -> List[GymTask]:
    """Load LeanDojo-v2 `DynamicDatabase` JSON exports into seal-checked `GymTask` objects.

    Supports both LeanDojo-v2 `DynamicDatabase` JSON (`repositories -> proven_theorems /
    sorry_theorems`) and flat JSON/JSONL theorem lists (`[{full_name, statement, file_path}]`).
    Every entry is verified through `SealGuard` before inclusion.
    """
    path = Path(db_json_path)
    guard = seal_guard or SealGuard()
    guard.assert_allowed_path(path)

    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        obj = json.loads(raw_text)
        if isinstance(obj, dict) and "repositories" in obj:
            items = []
            for repo in obj["repositories"]:
                thms = list(repo.get("proven_theorems") or [])
                if include_sorry:
                    thms.extend(repo.get("sorry_theorems") or [])
                for t in thms:
                    rec = dict(t)
                    rec.setdefault("url", repo.get("url", ""))
                    rec.setdefault("commit", repo.get("commit", ""))
                    items.append(rec)
        elif isinstance(obj, list):
            items = obj
        elif isinstance(obj, dict) and "theorems" in obj:
            items = list(obj["theorems"])
        else:
            raise ValueError(f"Unrecognized LeanDojo-v2 dataset schema in {path}")

    tasks: List[GymTask] = []
    seen_hashes: Set[str] = set()
    for rec in items:
        full_name = str(rec.get("full_name") or rec.get("name") or "").strip()
        file_path = str(rec.get("file_path") or rec.get("file") or "").strip()
        stmt = str(rec.get("statement") or rec.get("expr") or "").strip()
        split = str(rec.get("split") or "")
        if not stmt:
            continue
        guard.assert_allowed_task(full_name=full_name, file_path=file_path, split=split)
        h = hashlib.sha256(f"{full_name}::{stmt}".encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        imps = tuple(rec.get("imports") or ("Init",))
        tasks.append(
            GymTask(
                full_name=full_name or f"thm_{len(tasks)}",
                statement=stmt,
                file_path=file_path,
                imports=imps,
                source="leandojo_v2",
                url=str(rec.get("url") or ""),
                commit=str(rec.get("commit") or ""),
            )
        )
        if max_tasks is not None and len(tasks) >= max_tasks:
            break
    return tasks


class LeanDojoPantographGym:
    """Stateful multi-step Lean 4 gym backed by PyPantograph + LeanDojo-v2 in WSL2/Linux.

    Implements `lcgrt_v3.gleaned_kit.KernelClient` (`apply_tactic -> KernelStepOutcome`).
    """

    def __init__(
        self,
        config: Optional[PantographConfig] = None,
        *,
        seal_guard: Optional[SealGuard] = None,
    ) -> None:
        self.config = config or PantographConfig()
        self.seal_guard = seal_guard or SealGuard()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._stdout_q: Optional[queue.Queue[Optional[str]]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._states: dict[str, ProofState] = {}
        self._active_statement: str = ""
        self._active_imports: Tuple[str, ...] = self.config.imports

    def __enter__(self) -> "LeanDojoPantographGym":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        worker_script = Path(__file__).resolve().parent / "wsl_worker.py"
        if not worker_script.exists():
            raise FileNotFoundError(f"Missing worker script: {worker_script}")

        use_wsl = (platform.system() == "Windows") and (not self.config.force_native)
        imports_args = list(self.config.imports) if self.config.imports else ["Init"]
        core_opt_args = list(self.config.core_options) if self.config.core_options else []

        if use_wsl:
            wsl_worker_path = _win_to_wsl_path(worker_script)
            imp_str = " ".join(imports_args)
            proj_part = f' --project-path "{self.config.project_path}"' if self.config.project_path else ""
            copt_part = (" --core-options " + " ".join(core_opt_args)) if core_opt_args else ""
            bash_cmd = (
                'export PATH="$HOME/.elan/bin:$HOME/.local/bin:/usr/local/bin:$PATH"; '
                f'exec {self.config.wsl_python} -u "{wsl_worker_path}" '
                f"--imports {imp_str} --timeout {int(self.config.timeout_s)}{proj_part}{copt_part}"
            )
            cmd = ["wsl.exe", "-d", self.config.wsl_distro, "--", "bash", "-c", bash_cmd]
        else:
            py_exe = os.path.expandvars(self.config.wsl_python) if self.config.wsl_python else sys.executable
            if not Path(py_exe).exists():
                py_exe = sys.executable
            cmd = [py_exe, "-u", str(worker_script), "--imports", *imports_args, "--timeout", str(int(self.config.timeout_s))]
            if self.config.project_path:
                cmd.extend(["--project-path", self.config.project_path])
            if core_opt_args:
                cmd.extend(["--core-options", *core_opt_args])

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        q: queue.Queue[Optional[str]] = queue.Queue()
        self._stdout_q = q
        stdout_pipe = self._proc.stdout

        def _reader() -> None:
            try:
                assert stdout_pipe is not None
                for ln in stdout_pipe:
                    q.put(ln)
            except Exception:
                pass
            finally:
                q.put(None)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        self._reader_thread = t

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        if proc.poll() is None:
            try:
                self._rpc({"op": "shutdown"}, rpc_timeout_s=3.0)
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        self._proc = None
        self._stdout_q = None
        self._reader_thread = None
        self._states.clear()

    def _rpc(self, payload: dict[str, Any], *, rpc_timeout_s: Optional[float] = None) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._stdout_q is not None
        if self._proc.poll() is not None:
            err_tail = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Pantograph WSL worker exited prematurely (rc={self._proc.returncode}): {err_tail[:500]}")
        op = str(payload.get("op", ""))
        if rpc_timeout_s is None:
            if op in ("step", "goal_root", "env_inspect"):
                rpc_timeout_s = min(30.0, float(self.config.timeout_s))
            elif op == "shutdown":
                rpc_timeout_s = 3.0
            else:
                rpc_timeout_s = max(180.0, float(self.config.timeout_s) + 30.0)
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        try:
            line = self._stdout_q.get(timeout=rpc_timeout_s)
        except queue.Empty:
            # Hard kill stalled worker so caller never deadlocks indefinitely
            proc = self._proc
            self._proc = None
            self._stdout_q = None
            self._reader_thread = None
            self._states.clear()
            try:
                proc.kill()
            except Exception:
                pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            raise TimeoutError(f"Pantograph WSL worker timed out after {rpc_timeout_s:.1f}s on op={op!r}")
        if not line:
            err_tail = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Pantograph WSL worker closed stdout unexpectedly: {err_tail[:500]}")
        return json.loads(line)

    def ping(self) -> dict[str, Any]:
        return self._rpc({"op": "ping"})

    def reset_server(
        self,
        *,
        imports: Optional[Sequence[str]] = None,
        project_path: Optional[str] = None,
        timeout_s: Optional[int] = None,
        core_options: Optional[Sequence[str]] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Restart the underlying Pantograph Lean Server with new causal imports/project."""
        req: dict[str, Any] = {"op": "reset_server"}
        if imports is not None:
            req["imports"] = list(imports)
            self._active_imports = tuple(imports)
        if project_path is not None:
            req["project_path"] = project_path
        if timeout_s is not None:
            req["timeout"] = int(timeout_s)
        if core_options is not None:
            req["core_options"] = list(core_options)
        if options is not None:
            req["options"] = dict(options)
        self._states.clear()
        resp = self._rpc(req)
        if not resp.get("ok"):
            raise RuntimeError(f"reset_server failed: {resp.get('error')}")
        return resp

    def drop_states(self, keep_ids: Optional[Sequence[str]] = None) -> dict[str, Any]:
        keep = set(keep_ids or ())
        self._states = {k: v for k, v in self._states.items() if k in keep}
        return self._rpc({"op": "drop_states", "keep_ids": list(keep)})

    def reset(
        self,
        statement: str,
        *,
        theorem_name: str = "",
        file_path: str = "",
        split: str = "",
        copy_from: Optional[str] = None,
    ) -> ProofState:
        """Start a fresh proof-state tree for `statement` (or existing declaration `copy_from`)."""
        self.seal_guard.assert_allowed_task(full_name=theorem_name, file_path=file_path, split=split)
        if statement:
            AntiCheatFilter.check(statement)
        self.drop_states()
        req: dict[str, Any] = {"op": "start_goal"}
        if copy_from:
            req["copy_from"] = copy_from
        else:
            req["expr"] = statement
        resp = self._rpc(req)
        if not resp.get("ok"):
            raise RuntimeError(f"start_goal failed: {resp.get('error')}")
        goals = tuple(ProofGoal.from_dict(g) for g in resp.get("goals", []))
        st = ProofState(
            state_id=resp["state_id"],
            state_hash=resp["state_hash"],
            goals=goals,
            is_solved=bool(resp.get("is_solved", False)),
            statement=statement,
            parent_id=None,
            last_tactic=None,
            proof_trace=(),
        )
        self._active_statement = statement
        self._states[st.state_id] = st
        return st

    def load_sorry(self, lean_code: str, *, file_path: str = "") -> List[ProofState]:
        """Extract live initial proof states from Lean code containing `sorry` placeholders."""
        if file_path:
            self.seal_guard.assert_allowed_path(file_path)
        resp = self._rpc({"op": "load_sorry", "code": lean_code})
        if not resp.get("ok"):
            raise RuntimeError(f"load_sorry failed: {resp.get('error')}")
        out: List[ProofState] = []
        for u in resp.get("units", []):
            if u.get("state_id"):
                goals = tuple(ProofGoal.from_dict(g) for g in u.get("goals", []))
                st = ProofState(
                    state_id=u["state_id"],
                    state_hash=u["state_hash"],
                    goals=goals,
                    is_solved=bool(u.get("is_solved", False)),
                    statement="",
                    parent_id=None,
                    last_tactic=None,
                    proof_trace=(),
                )
                self._states[st.state_id] = st
                out.append(st)
        return out

    def get_state(self, state_id: str) -> ProofState:
        return self._states[state_id]

    def apply_tactic(
        self,
        state_id: str,
        action: Any,
        *,
        goal_id: int = 0,
        kind: str = "str",
        binder_name: Optional[str] = None,
    ) -> KernelStepOutcome:
        """`gleaned_kit.KernelClient` compliant step execution with anti-cheat enforcement."""
        if isinstance(action, tuple) and len(action) == 2 and isinstance(action[0], int):
            goal_id, tactic_str = int(action[0]), str(action[1])
        else:
            tactic_str = str(action)

        if AntiCheatFilter.violation(tactic_str) is not None:
            return KernelStepOutcome(status="err")

        resp = self._rpc({
            "op": "step",
            "state_id": state_id,
            "tactic": tactic_str,
            "goal_id": int(goal_id),
            "kind": kind,
            "binder_name": binder_name,
        })
        status = resp.get("status", "err")
        if status not in ("ok", "solved"):
            return KernelStepOutcome(status="err")

        parent = self._states.get(state_id)
        trace = (parent.proof_trace if parent else ()) + (tactic_str,)
        goals = tuple(ProofGoal.from_dict(g) for g in resp.get("goals", []))
        nxt = ProofState(
            state_id=resp["next_state_id"],
            state_hash=resp["next_state_hash"],
            goals=goals,
            is_solved=bool(resp.get("is_solved", False)),
            statement=parent.statement if parent else self._active_statement,
            parent_id=state_id,
            last_tactic=tactic_str,
            proof_trace=trace,
        )
        self._states[nxt.state_id] = nxt
        return KernelStepOutcome(
            status="solved" if nxt.is_solved else "ok",
            next_state_id=nxt.state_id,
            next_state_hash=nxt.state_hash,
            next_raw_state=nxt,
        )

    def step(
        self,
        state_id: str,
        tactic: str,
        *,
        goal_id: int = 0,
        kind: str = "str",
        binder_name: Optional[str] = None,
    ) -> KernelStepOutcome:
        return self.apply_tactic(state_id, tactic, goal_id=goal_id, kind=kind, binder_name=binder_name)

    def expand(self, state_id: str, tactics: Sequence[str], *, goal_id: int = 0) -> List[KernelStepOutcome]:
        return [self.apply_tactic(state_id, t, goal_id=goal_id) for t in tactics]

    def goal_root(self, state_id: str) -> Optional[str]:
        resp = self._rpc({"op": "goal_root", "state_id": state_id})
        if not resp.get("ok"):
            raise RuntimeError(f"goal_root failed: {resp.get('error')}")
        return resp.get("proof_term")

    def env_inspect(self, name: str) -> dict[str, Any]:
        resp = self._rpc({"op": "env_inspect", "name": name})
        if not resp.get("ok"):
            raise RuntimeError(f"env_inspect failed: {resp.get('error')}")
        return dict(resp.get("info") or {})

    def certify_proof(
        self,
        statement: str,
        tactics: Sequence[str],
        *,
        prefix_code: str = "",
        imports: Optional[Sequence[str]] = None,
        theorem_name: str = "lcgrt_cert_thm",
        allowed_axioms: Optional[Sequence[str]] = None,
        timeout_s: float = 120.0,
    ) -> CertResult:
        """Standalone `lean` compilation + strict `#print axioms` verification."""
        if not prefix_code and AntiCheatFilter.violation(statement) is not None:
            return CertResult(passed=False, reason=f"statement {AntiCheatFilter.violation(statement)}", axioms=())
        for idx, t in enumerate(tactics):
            v = AntiCheatFilter.violation(t)
            if v is not None:
                return CertResult(passed=False, reason=f"tactic[{idx}] {v}", axioms=())

        resp = self._rpc({
            "op": "certify",
            "statement": statement,
            "prefix_code": prefix_code,
            "tactics": list(tactics),
            "imports": list(imports or self._active_imports),
            "theorem_name": theorem_name,
            "allowed_axioms": list(allowed_axioms or self.config.allowed_axioms),
            "timeout_s": float(timeout_s),
        })
        return CertResult(
            passed=bool(resp.get("passed", False)),
            reason=str(resp.get("reason", resp.get("error", "unknown"))),
            axioms=tuple(resp.get("axioms") or ()),
            source_sha256=str(resp.get("source_sha256", "")),
            lean_version=str(resp.get("lean_version", "")),
            elapsed_s=float(resp.get("elapsed_s", 0.0)),
        )

    def make_negative_miner(
        self,
        child_candidates_fn: Callable[[ProofState], List[str]],
        *,
        probe_top_m: int = 3,
        deadend_probe_k: int = 4,
    ) -> SafeKernelNegativeMiner:
        """Return a `gleaned_kit.SafeKernelNegativeMiner` directly bound to this live Pantograph kernel."""
        return SafeKernelNegativeMiner(
            kernel=self,
            child_candidates_fn=child_candidates_fn,
            probe_top_m=probe_top_m,
            deadend_probe_k=deadend_probe_k,
        )

    def best_first_search(
        self,
        statement: str,
        propose_fn: Callable[[ProofState], Sequence[Tuple[str, float, float]]],
        *,
        max_expansions: int = 64,
        bot_prune_thresh: float = 0.75,
        theorem_name: str = "lcgrt_bfs_thm",
        certify: bool = True,
    ) -> SearchOutcome:
        """Multi-step best-first search using `gleaned_kit.SoftQuarantineFrontier` + standalone certification.

        `propose_fn(state)` yields `(tactic, priority_cost, bot_prob)` tuples (lower `priority_cost` first).
        """
        root = self.reset(statement, theorem_name=theorem_name)
        if root.is_solved:
            return SearchOutcome(True, True, [], None, 0, 1)

        frontier = SoftQuarantineFrontier(bot_prune_thresh=bot_prune_thresh, allow_rescue=True)
        frontier.push(0.0, (root, 0), bot_prob=0.0, depth=0)
        visited: Set[str] = {root.state_hash}
        expansions = 0

        while len(frontier) > 0 and expansions < max_expansions:
            batch = frontier.pop_batch(1)
            if not batch:
                break
            st, depth = batch[0]
            expansions += 1
            for tactic, cost, bot_prob in propose_fn(st):
                out = self.step(st.state_id, tactic, goal_id=0)
                if out.status == "solved" and isinstance(out.next_raw_state, ProofState):
                    tactics = list(out.next_raw_state.proof_trace)
                    cert = self.certify_proof(statement, tactics, theorem_name=theorem_name) if certify else None
                    is_cert = bool(cert.passed) if cert is not None else True
                    if is_cert:
                        return SearchOutcome(
                            solved=True,
                            certified=True,
                            proof_tactics=tactics,
                            cert=cert,
                            expansions=expansions,
                            visited_states=len(visited),
                            quarantined=frontier.pruned_count,
                            rescued=frontier.rescued_count,
                        )
                elif out.status == "ok" and isinstance(out.next_raw_state, ProofState):
                    if out.next_raw_state.state_hash not in visited:
                        visited.add(out.next_raw_state.state_hash)
                        frontier.push(float(cost), (out.next_raw_state, depth + 1), bot_prob=float(bot_prob), depth=depth + 1)

        return SearchOutcome(
            solved=False,
            certified=False,
            proof_tactics=[],
            cert=None,
            expansions=expansions,
            visited_states=len(visited),
            quarantined=frontier.pruned_count,
            rescued=frontier.rescued_count,
        )
