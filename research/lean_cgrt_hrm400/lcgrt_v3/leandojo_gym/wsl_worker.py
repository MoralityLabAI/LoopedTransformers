"""Persistent JSON-lines stdio worker wrapping PyPantograph + LeanDojo-v2 inside WSL2/Linux.

Protocol: reads one UTF-8 JSON object per line from stdin, writes one JSON object
per line to stdout (all logging redirected to stderr so stdout stays strictly JSON).

Supported operations:
  - ping
  - start_goal      {expr, copy_from?, automatic_mode?}
  - load_sorry      {code}
  - step            {state_id, tactic, goal_id=0, auto_resume=None, kind='str'|'have'|'let'|'expr', binder_name=None}
  - goal_root       {state_id}
  - env_inspect     {name}
  - drop_states     {keep_ids?: list[str]}
  - certify         {statement, tactics, imports?: list[str], theorem_name?: str, allowed_axioms?: list[str], timeout_s?: float}
  - export_leandojo_db {db_path, max_theorems?: int}
  - reset_server    {imports?, project_path?, timeout?, options?}
  - shutdown
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any


# Token-level anti-cheat filter (closes LOCAL_GYM_AUDIT.md Finding #9)
FORBIDDEN_TOKEN_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])"
    r"(sorry|admit|axiom|native_decide|set_option|unsafe|implemented_by|extern|partial|macro|syntax|elab)"
    r"(?:$|[^A-Za-z0-9_])"
    r"|(?:#eval|#print|#check|#reduce)",
    re.MULTILINE,
)

DEFAULT_ALLOWED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")


def check_forbidden_tactic(tactic: str) -> str | None:
    if not tactic or not tactic.strip():
        return "empty tactic"
    if "\t" in tactic:
        return "tab character rejected by strict tactic filter"
    m = FORBIDDEN_TOKEN_RE.search(tactic)
    if m:
        tok = m.group(1) or m.group(0).strip()
        return f"forbidden token in tactic: {tok!r}"
    return None


def _canonical_goals_hash(goals_json: list[dict[str, Any]]) -> str:
    # Normalize goals by (target, sorted(var_name: var_type)) so alpha-stable state hashes work in cycle checks
    norm = []
    for g in goals_json:
        vars_norm = [f"{v.get('name') or '_'}:{v.get('type', '')}" for v in g.get("variables", [])]
        norm.append({"target": g.get("target", ""), "vars": vars_norm, "mode": g.get("mode", "TACTIC")})
    raw = json.dumps(norm, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _serialize_goals(state: Any) -> list[dict[str, Any]]:
    out = []
    for idx, g in enumerate(state.goals):
        vars_list = []
        for v in g.variables:
            vars_list.append({
                "name": v.name,
                "type": str(v.t),
                "value": str(v.v) if v.v is not None else None,
            })
        out.append({
            "index": idx,
            "id": str(g.id),
            "name": g.name,
            "target": str(g.target),
            "variables": vars_list,
            "mode": getattr(g.mode, "name", "TACTIC"),
            "pretty": str(g),
        })
    return out


def _parse_print_axioms(stdout: str, theorem_name: str) -> tuple[bool, list[str]]:
    """Parse Lean `#print axioms <theorem_name>` output strictly (handles open namespaces)."""
    clean_name = theorem_name.removeprefix("_root_.")
    short_name = clean_name.split(".")[-1]
    name_pat = rf"'(?:{re.escape(clean_name)}|(?:[^'\s]+\.)?{re.escape(short_name)})'"
    no_ax_pat = re.compile(rf"{name_pat}\s+does not depend on any axioms")
    if no_ax_pat.search(stdout):
        return True, []
    dep_pat = re.compile(rf"{name_pat}\s+depends on axioms:\s*\[([^\]]*)\]")
    m = dep_pat.search(stdout)
    if not m:
        return False, []
    raw_items = [x.strip() for x in m.group(1).split(",") if x.strip()]
    return True, raw_items


class PantographWorker:
    def __init__(
        self,
        imports: list[str] | None = None,
        project_path: str | None = None,
        timeout: int = 60,
        options: dict[str, Any] | None = None,
        core_options: list[str] | None = None,
    ) -> None:
        from pantograph import Server
        from pantograph.expr import Site, TacticExpr, TacticHave, TacticLet
        from pantograph.server import ServerError, TacticFailure, get_version

        self._Server = Server
        self._Site = Site
        self._TacticHave = TacticHave
        self._TacticLet = TacticLet
        self._TacticExpr = TacticExpr
        self._ServerError = ServerError
        self._TacticFailure = TacticFailure
        self._get_version = get_version

        self.imports = imports or ["Init"]
        self.project_path = (
            os.path.expandvars(os.path.expanduser(project_path)) if project_path else None
        )
        self.timeout = int(timeout)
        self.options = dict(options or {})
        self.core_options = list(core_options or [])
        self.server: Any = None
        self.states: dict[str, Any] = {}
        self._counter = 0
        self._start_server()

    def _start_server(self) -> None:
        if self.server is not None:
            try:
                self.server._close()
            except Exception:
                pass
        kwargs: dict[str, Any] = {
            "imports": self.imports,
            "timeout": self.timeout,
        }
        if self.project_path:
            kwargs["project_path"] = self.project_path
        if self.options:
            kwargs["options"] = self.options
        if self.core_options:
            kwargs["core_options"] = self.core_options
        self.server = self._Server(**kwargs)
        self.states.clear()

    def _register_state(self, goal_state: Any) -> tuple[str, list[dict[str, Any]], str]:
        self._counter += 1
        sid = f"s{self._counter}_{goal_state.state_id}"
        self.states[sid] = goal_state
        goals_json = _serialize_goals(goal_state)
        shash = _canonical_goals_hash(goals_json)
        return sid, goals_json, shash

    def _get_lean_version(self) -> str:
        try:
            proc = subprocess.run(
                ["lean", "--version"],
                capture_output=True, text=True, timeout=10,
                cwd=self.project_path or None,
            )
            return proc.stdout.strip() or proc.stderr.strip()
        except Exception as e:
            return f"unknown ({e})"

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op", "")

        if op == "ping":
            ld2_ver = None
            try:
                import importlib.metadata as im
                ld2_ver = im.version("lean-dojo-v2")
            except Exception:
                try:
                    import lean_dojo_v2  # noqa: F401
                    ld2_ver = "installed"
                except Exception:
                    ld2_ver = None
            return {
                "ok": True,
                "pantograph_version": str(self._get_version()),
                "lean_dojo_v2_version": ld2_ver,
                "lean_version": self._get_lean_version(),
                "imports": self.imports,
                "project_path": self.project_path,
                "active_states": len(self.states),
            }

        if op == "reset_server":
            if "imports" in req and req["imports"]:
                self.imports = list(req["imports"])
            if "project_path" in req:
                pp = req["project_path"]
                self.project_path = os.path.expandvars(os.path.expanduser(pp)) if pp else None
            if "timeout" in req and req["timeout"]:
                self.timeout = int(req["timeout"])
            if "options" in req and req["options"] is not None:
                self.options = dict(req["options"])
            if "core_options" in req and req["core_options"] is not None:
                self.core_options = list(req["core_options"])
            self._start_server()
            return {"ok": True, "imports": self.imports, "project_path": self.project_path}

        if op == "drop_states":
            keep = set(req.get("keep_ids") or [])
            before = len(self.states)
            self.states = {k: v for k, v in self.states.items() if k in keep}
            try:
                self.server.gc()
            except Exception:
                pass
            return {"ok": True, "dropped": before - len(self.states), "remaining": len(self.states)}

        if op == "start_goal":
            expr = req.get("expr")
            copy_from = req.get("copy_from")
            try:
                if copy_from:
                    st = self.server.goal_start_copy_from(copy_from)
                elif expr:
                    st = self.server.goal_start(expr)
                else:
                    return {"ok": False, "error": "start_goal requires 'expr' or 'copy_from'"}
                sid, goals_json, shash = self._register_state(st)
                return {
                    "ok": True,
                    "state_id": sid,
                    "state_hash": shash,
                    "is_solved": bool(st.is_solved),
                    "goals": goals_json,
                }
            except (self._ServerError, self._TacticFailure, Exception) as e:
                return {"ok": False, "error": str(e)}

        if op == "load_sorry":
            code = str(req.get("code", ""))
            # Pantograph Server already loads header imports; strip leading `import ...` and `#print axioms ...` lines
            body_lines = [
                ln for ln in code.splitlines()
                if not re.match(r"^\s*import\s+", ln) and not re.match(r"^\s*#print\s+axioms\b", ln)
            ]
            code_body = "\n".join(body_lines)
            try:
                units = self.server.load_sorry(code_body)
                out_units = []
                for u in units:
                    gs = getattr(u, "goal_state", None)
                    if gs is not None:
                        sid, goals_json, shash = self._register_state(gs)
                        out_units.append({
                            "state_id": sid,
                            "state_hash": shash,
                            "is_solved": bool(gs.is_solved),
                            "goals": goals_json,
                            "messages": [str(m) for m in getattr(u, "messages", [])],
                        })
                    else:
                        out_units.append({
                            "state_id": None,
                            "messages": [str(m) for m in getattr(u, "messages", [])],
                        })
                return {"ok": True, "units": out_units}
            except Exception as e:
                return {"ok": False, "error": str(e)}

        if op == "step":
            sid = req.get("state_id", "")
            if sid not in self.states:
                return {"ok": True, "status": "err", "error": f"unknown state_id: {sid!r}"}
            st = self.states[sid]
            kind = req.get("kind", "str")
            raw_tac = str(req.get("tactic", ""))
            reason = check_forbidden_tactic(raw_tac)
            if reason is not None:
                return {"ok": True, "status": "err", "error": f"anti_cheat_rejected: {reason}"}

            goal_id = int(req.get("goal_id", 0))
            auto_resume = req.get("auto_resume", None)
            site = self._Site(goal_id=goal_id, auto_resume=auto_resume)

            if kind == "have":
                tac_obj: Any = self._TacticHave(branch=raw_tac, binder_name=req.get("binder_name"))
            elif kind == "let":
                tac_obj = self._TacticLet(branch=raw_tac, binder_name=req.get("binder_name"))
            elif kind == "expr":
                tac_obj = self._TacticExpr(expr=raw_tac)
            else:
                tac_obj = raw_tac

            try:
                nxt = self.server.goal_tactic(st, tactic=tac_obj, site=site)
                # Reject any error message logged by Lean inside nxt.messages
                err_msgs = [
                    str(m) for m in getattr(nxt, "messages", [])
                    if getattr(getattr(m, "severity", None), "name", "").upper() == "ERROR"
                ]
                if err_msgs:
                    return {"ok": True, "status": "err", "error": "; ".join(err_msgs)}
                nxt_sid, goals_json, shash = self._register_state(nxt)
                solved = bool(nxt.is_solved)
                return {
                    "ok": True,
                    "status": "solved" if solved else "ok",
                    "next_state_id": nxt_sid,
                    "next_state_hash": shash,
                    "is_solved": solved,
                    "goals": goals_json,
                }
            except (self._TacticFailure, self._ServerError) as e:
                return {"ok": True, "status": "err", "error": str(e)}
            except (TimeoutError, BrokenPipeError, EOFError) as e:
                try:
                    self._start_server()
                except Exception:
                    pass
                return {"ok": True, "status": "err", "error": f"worker_recovered_{type(e).__name__}: {e}"}
            except Exception as e:
                if "timeout" in str(e).lower() or "closed" in str(e).lower():
                    try:
                        self._start_server()
                    except Exception:
                        pass
                return {"ok": True, "status": "err", "error": f"{type(e).__name__}: {e}"}

        if op == "goal_root":
            sid = req.get("state_id", "")
            if sid not in self.states:
                return {"ok": False, "error": f"unknown state_id: {sid!r}"}
            try:
                root = self.server.goal_root(self.states[sid])
                return {"ok": True, "proof_term": str(root) if root is not None else None}
            except Exception as e:
                return {"ok": False, "error": str(e)}

        if op == "env_inspect":
            name = str(req.get("name", ""))
            try:
                info = self.server.env_inspect(name)
                return {"ok": True, "info": info}
            except Exception as e:
                return {"ok": False, "error": str(e)}

        if op == "certify":
            return self._certify_standalone(req)

        if op == "export_leandojo_db":
            return self._export_leandojo_db(req)

        if op == "shutdown":
            try:
                self.server._close()
            except Exception:
                pass
            return {"ok": True, "shutdown": True}

        return {"ok": False, "error": f"unknown op: {op!r}"}

    def _certify_standalone(self, req: dict[str, Any]) -> dict[str, Any]:
        """Standalone `lean` kernel check + `#print axioms` verification.

        Supports two modes:
          1. Standalone theorem (`statement` + `tactics` + `imports`), OR
          2. File-context theorem (`prefix_code` ending right at `:= by`, plus `tactics`
             and `theorem_name` matching the declared theorem in `prefix_code`).
        """
        prefix_code = str(req.get("prefix_code") or "")
        statement = str(req.get("statement", "")).strip()
        tactics = [str(t) for t in (req.get("tactics") or [])]
        imports = [str(x) for x in (req.get("imports") or self.imports)]
        thm_name = str(req.get("theorem_name") or "lcgrt_cert_thm").strip()
        if not prefix_code:
            thm_name = re.sub(r"[^A-Za-z0-9_]", "_", thm_name)
        allowed = set(req.get("allowed_axioms") or DEFAULT_ALLOWED_AXIOMS)
        timeout_s = float(req.get("timeout_s", 120.0))

        if not prefix_code and not statement:
            return {"ok": True, "passed": False, "reason": "empty statement", "axioms": []}
        if not tactics:
            return {"ok": True, "passed": False, "reason": "empty tactics", "axioms": []}
        # Anti-cheat check on every tactic line (and statement in standalone mode)
        if not prefix_code:
            bad_stmt = check_forbidden_tactic(statement)
            if bad_stmt is not None:
                return {"ok": True, "passed": False, "reason": f"statement {bad_stmt}", "axioms": []}
        for idx, t in enumerate(tactics):
            bad = check_forbidden_tactic(t)
            if bad is not None:
                return {"ok": True, "passed": False, "reason": f"tactic[{idx}] {bad}", "axioms": []}

        if prefix_code:
            # Verify prefix itself contains no sorry/admit/axiom shortcuts
            if re.search(r"(?:^|[^A-Za-z0-9_])(sorry|admit|axiom)(?:$|[^A-Za-z0-9_])", prefix_code):
                return {"ok": True, "passed": False, "reason": "forbidden shortcut in prefix_code", "axioms": []}
            tactic_block = "\n".join(f"  {subline}" for t in tactics for subline in t.splitlines())
            source = prefix_code.rstrip() + "\n" + tactic_block + f"\n\n#print axioms {thm_name}\n"
        else:
            lines = []
            for imp in imports:
                if imp and imp != "Init":
                    lines.append(f"import {imp}")
            lines.append(f"theorem {thm_name} : {statement} := by")
            for t in tactics:
                for subline in t.splitlines():
                    lines.append(f"  {subline}")
            lines.append(f"#print axioms {thm_name}")
            source = "\n".join(lines) + "\n"
        src_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="lcgrt_cert_") as tmpdir:
            lean_file = Path(tmpdir) / f"{thm_name}.lean"
            lean_file.write_text(source, encoding="utf-8")
            cmd = ["lake", "env", "lean", str(lean_file)] if self.project_path else ["lean", str(lean_file)]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=self.project_path or None,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return {
                    "ok": True,
                    "passed": False,
                    "reason": f"timeout after {timeout_s}s",
                    "axioms": [],
                    "source_sha256": src_sha,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }

        elapsed = round(time.perf_counter() - t0, 3)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if proc.returncode != 0:
            return {
                "ok": True,
                "passed": False,
                "reason": f"lean exited {proc.returncode}: {(stderr or stdout).strip()[:400]}",
                "axioms": [],
                "source_sha256": src_sha,
                "elapsed_s": elapsed,
            }

        found, axioms = _parse_print_axioms(stdout, thm_name)
        if not found:
            return {
                "ok": True,
                "passed": False,
                "reason": "missing #print axioms output",
                "axioms": [],
                "source_sha256": src_sha,
                "elapsed_s": elapsed,
            }
        disallowed = [a for a in axioms if a not in allowed]
        if disallowed:
            return {
                "ok": True,
                "passed": False,
                "reason": f"disallowed axioms: {disallowed}",
                "axioms": axioms,
                "source_sha256": src_sha,
                "elapsed_s": elapsed,
            }
        return {
            "ok": True,
            "passed": True,
            "reason": "ok",
            "axioms": axioms,
            "source_sha256": src_sha,
            "lean_version": self._get_lean_version(),
            "elapsed_s": elapsed,
        }

    def _export_leandojo_db(self, req: dict[str, Any]) -> dict[str, Any]:
        """Load theorems from a LeanDojo-v2 DynamicDatabase JSON file."""
        db_path = req.get("db_path", "")
        max_n = int(req.get("max_theorems", 500))
        try:
            from lean_dojo_v2.database.dynamic_database import DynamicDatabase
            db = DynamicDatabase.from_json(db_path)
            tasks = []
            for repo in db.repositories:
                for thm in getattr(repo, "proven_theorems", []) + getattr(repo, "sorry_theorems", []):
                    tasks.append({
                        "full_name": getattr(thm, "full_name", ""),
                        "file_path": str(getattr(thm, "file_path", "")),
                        "statement": str(getattr(thm, "statement", "")),
                        "url": str(getattr(repo, "url", "")),
                        "commit": str(getattr(repo, "commit", "")),
                    })
                    if len(tasks) >= max_n:
                        break
                if len(tasks) >= max_n:
                    break
            return {"ok": True, "tasks": tasks}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imports", nargs="*", default=["Init"])
    ap.add_argument("--project-path", default=None)
    ap.add_argument("--core-options", nargs="*", default=[])
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args()

    # Keep stdout purely for JSON-lines protocol
    worker = PantographWorker(
        imports=args.imports,
        project_path=args.project_path,
        timeout=args.timeout,
        core_options=args.core_options,
    )
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = worker.handle(req)
        except Exception as e:
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=4)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        if resp.get("shutdown"):
            break


if __name__ == "__main__":
    main()
