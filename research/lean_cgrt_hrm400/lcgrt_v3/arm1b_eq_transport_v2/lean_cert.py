"""Native Lean 4.19.0 batch theorem certifier (single subprocess, axiom-free, portable receipts).

Certifies every unique candidate equality-transport proof script through:
  1. Standalone Lean 4.19.0 compilation (`lean.exe`) + `#print axioms` verification
     (asserting exit code 0 and `does not depend on any axioms` for every theorem).
  2. Live single-subprocess `lgym.exe` kernel spot-check (`axioms == []`).

Receipts store portable filenames and SHA-256 digests without leaking host user paths.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

from lcgrt import config
from lcgrt.lean_repl import LeanRepl
from ppt_gym.equality_search import path_moves
from ppt_gym.equality_suite import EqCase, at_arg, neighbors


def lean_runtime_env() -> dict:
    env = dict(os.environ)
    lean_home = Path(env.get("LCGRT_LEAN_HOME", r"D:\lean_cgrt\toolchains\lean-4.19.0-windows"))
    lean_bin = lean_home / "bin"
    env["LCGRT_LEAN_HOME"] = str(lean_home)
    env["PATH"] = str(lean_bin) + os.pathsep + env.get("PATH", "")
    return env


def words_to_script(case: EqCase, words: list[str]) -> list[str]:
    """Reconstruct whitelisted Lean tactic script from a proposed word path."""
    moves = path_moves(case, words)
    script = [m.tactic(w) for w, m in zip(words[:-1], moves)]
    script.append("exact w")
    return script


def validate_whitelisted_script(case: EqCase, script: list[str], max_len: int = 128) -> None:
    """Confirm script consists strictly of public pair-equation rewrites + exact w."""
    w = case.target
    if not script or script[-1] != "exact w" or len(script) > max_len:
        raise ValueError("Invalid equality proof script length or missing terminal `exact w`")
    for tac in script[:-1]:
        cands = [m for m in neighbors(w, case.equations) if m.tactic(w) == tac]
        if len(cands) != 1:
            raise ValueError(f"Non-whitelisted or ambiguous tactic {tac!r} at word {w!r}")
        w = cands[0].next_word
    if w != case.source:
        raise ValueError(f"Script ended at {w!r} != source {case.source!r}")


def script_key(case: EqCase, script: list[str]) -> str:
    h = hashlib.sha256((case.root + "\n" + "\n".join(script)).encode("utf-8")).hexdigest()
    return h[:20]


class LeanBatchCertifier:
    """Accumulates unique (EqCase, script) proofs and certifies ALL in one Lean 4.19.0 pass."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._registry: dict[str, tuple[EqCase, list[str]]] = {}
        self._verified: dict[str, bool] = {}

    def register(self, case: EqCase, words: list[str]) -> tuple[str, list[str]]:
        script = words_to_script(case, words)
        validate_whitelisted_script(case, script)
        key = script_key(case, script)
        if key not in self._registry:
            self._registry[key] = (case, script)
        return key, script

    def is_verified(self, key: str) -> bool:
        return bool(self._verified.get(key, False))

    def certify_all_standalone(self, filename: str = "arm1b_cert_all.lean", timeout: int = 240) -> dict:
        """Compile ALL registered proofs in a SINGLE `lean.exe` subprocess with `#print axioms`."""
        env = lean_runtime_env()
        lean_exe = Path(env["LCGRT_LEAN_HOME"]) / "bin" / ("lean.exe" if os.name == "nt" else "lean")
        if not lean_exe.exists():
            raise FileNotFoundError(f"Pinned Lean 4.19.0 binary not found: {lean_exe}")

        if not self._registry:
            return {
                "lean_exe": lean_exe.name,
                "total_unique_proofs": 0,
                "certified_axiom_free": 0,
                "failed": 0,
                "all_axiom_free": True,
                "returncode": 0,
                "wall_seconds": 0.0,
            }

        lines = ["namespace Arm1BEqCert", ""]
        decl_to_key: dict[str, str] = {}
        for idx, (key, (case, script)) in enumerate(sorted(self._registry.items())):
            decl = f"p_{idx:05d}_{key[:10]}"
            decl_to_key[decl] = key
            lines.append(f"theorem {decl} {case.binders()} : P {at_arg(case.target)} := by")
            lines.extend("  " + t for t in script)
            lines.append("")
        lines.append("end Arm1BEqCert")
        lines.extend(f"#print axioms Arm1BEqCert.{decl}" for decl in decl_to_key)

        lean_source = "\n".join(lines) + "\n"
        lean_path = self.work_dir / filename
        lean_path.write_text(lean_source, encoding="utf-8")
        source_sha256 = hashlib.sha256(lean_source.encode("utf-8")).hexdigest()

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(lean_exe), str(lean_path.resolve())],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            env=env,
        )
        dt = time.perf_counter() - t0
        output = (proc.stdout or "") + (proc.stderr or "")
        log_path = self.work_dir / (Path(filename).stem + ".log")
        log_path.write_text(output, encoding="utf-8")

        passed_decls = set(
            re.findall(r"'Arm1BEqCert\.([a-zA-Z0-9_]+)' does not depend on any axioms", output)
        )
        for decl, key in decl_to_key.items():
            self._verified[key] = (proc.returncode == 0) and (decl in passed_decls)

        n_total = len(decl_to_key)
        n_ok = sum(1 for k in decl_to_key.values() if self._verified.get(k, False))
        if proc.returncode != 0 or n_ok != n_total:
            raise RuntimeError(
                f"Lean 4.19.0 standalone certification failed: rc={proc.returncode}, "
                f"passed={n_ok}/{n_total}. Tail:\n{output[-2000:]}"
            )

        ver_proc = subprocess.run(
            [str(lean_exe), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            env=env,
        )
        return {
            "lean_exe": f"$LCGRT_LEAN_HOME/bin/{lean_exe.name}",
            "lean_version": (ver_proc.stdout or "").strip(),
            "lean_file": f"$LCGRT_V3_RUN_ROOT/arm1b/lean_cert/{filename}",
            "log_file": f"$LCGRT_V3_RUN_ROOT/arm1b/lean_cert/{Path(filename).stem}.log",
            "source_sha256": source_sha256,
            "total_unique_proofs": n_total,
            "certified_axiom_free": n_ok,
            "failed": n_total - n_ok,
            "all_axiom_free": n_ok == n_total,
            "returncode": proc.returncode,
            "wall_seconds": round(dt, 3),
        }

    def spot_check_lgym(self, max_checks: int = 24) -> dict:
        """Secondary single-subprocess `lgym.exe` live kernel check on up to `max_checks` proofs."""
        if not self._registry or not config.REPL_EXE.exists():
            return {"checked": 0, "passed": 0, "all_axiom_free": True, "skipped": True}
        env = lean_runtime_env()
        keys = sorted(self._registry.keys())[:max_checks]
        t0 = time.perf_counter()
        passed = 0
        version = None
        with LeanRepl(imports=(), timeout=30.0, exe=config.REPL_EXE, cwd=config.LEAN_DIR, env=env) as repl:
            version = str(repl.version)
            for key in keys:
                case, script = self._registry[key]
                repl.reset()
                st = repl.init(case.statement, pp=False)
                sid = st["sid"]
                ok = True
                for tac in script:
                    res = repl.run(sid, tac)
                    if not res.get("ok"):
                        ok = False
                        break
                    sid = res["state"]["sid"]
                if ok:
                    cert = repl.kernel(sid)
                    if cert.get("ok") is True and cert.get("axioms") == []:
                        passed += 1
        return {
            "lgym_exe": config.REPL_EXE.name,
            "lgym_version": version,
            "checked": len(keys),
            "passed": passed,
            "all_axiom_free": passed == len(keys),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
