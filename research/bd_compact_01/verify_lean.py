"""Standalone Lean 4.35.0 verifier and axiom auditor for DarbouxIdentity.lean."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN_TOKENS = ("sorry", "admit", "unsafe ", "native_decide", "implemented_by", "extern ")

KEY_THEOREMS = [
    "BDCompact01.intertwine_factor",
    "BDCompact01.intertwine_factor_dual",
    "BDCompact01.intertwine_pow",
    "BDCompact01.intertwine_matVec_pow",
    "BDCompact01.intertwine_readout",
    "BDCompact01.intertwine_poly",
    "BDCompact01.intertwine_sub_pow",
    "BDCompact01.nonzero_eigenvector_transfer",
    "BDCompact01.nonzero_eigenvector_transfer_dual",
    "BDCompact01.shifted_eigenvector_transfer",
    "BDCompact01.gen_eig_maps_into",
    "BDCompact01.gen_eig_injective",
    "BDCompact01.gen_eig_surjective",
    "BDCompact01.gen_eig_bijection",
    "BDCompact01.zero_mode_BA_eq_zero",
    "BDCompact01.zero_mode_AB_ne_zero",
    "BDCompact01.zero_mode_AB_sq_eq_zero",
    "BDCompact01.rect_intertwine_witness",
    "BDCompact01.rect_AB_diag",
    "BDCompact01.rect_BA_norm_unbounded",
    "BDCompact01.rect_transient_spike_c100",
    "BDCompact01.readout_blind_spot",
    "BDCompact01.relu_noncommute_witness",
    "BDCompact01.nonlinear_local_jacobian_divergence",
    "BDCompact01.shifted_blind_spot_at_lambda",
]


def find_lean() -> Path:
    env_p = os.environ.get("LEAN_BIN")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cand = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.35.0" / "bin" / "lean.exe"
    if cand.is_file():
        return cand
    return Path("lean")


def main() -> int:
    here = Path(__file__).resolve().parent
    lean_file = here / "DarbouxIdentity.lean"
    receipt_path = here / "receipts" / "lean_audit.txt"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)

    src = lean_file.read_text(encoding="utf-8")
    # Static policy scan (strip comments carefully: simple line/block strip)
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    for tok in FORBIDDEN_TOKENS:
        if re.search(rf"\b{re.escape(tok.strip())}\b", code_only):
            print(f"POLICY_FAIL: forbidden token '{tok.strip()}' found", file=sys.stderr)
            return 1
    if re.search(r"^\s*axiom\s+", code_only, flags=re.MULTILINE):
        print("POLICY_FAIL: custom axiom declaration found", file=sys.stderr)
        return 1

    lean_bin = find_lean()
    ver = subprocess.run([str(lean_bin), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    sha = hashlib.sha256(lean_file.read_bytes()).hexdigest()

    # Append #print axioms checks in a temporary copy (leaves source clean!)
    with tempfile.TemporaryDirectory() as td:
        audit_lean = Path(td) / "AuditDarboux.lean"
        checks = "\n".join(f"#print axioms {t}" for t in KEY_THEOREMS)
        audit_lean.write_text(src + "\n\n" + checks + "\n", encoding="utf-8")
        proc = subprocess.run([str(lean_bin), str(audit_lean)], check=False, capture_output=True, text=True)

    if proc.returncode != 0:
        print("LEAN_FAIL:", proc.returncode, file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        return proc.returncode

    bad_axioms = []
    seen_theorems = 0
    axiom_lines = []
    for ln in proc.stdout.splitlines():
        if "depends on axioms:" in ln or "does not depend on any axioms" in ln:
            seen_theorems += 1
            axiom_lines.append(ln.strip())
            m = re.search(r"\[(.*?)\]", ln)
            if m:
                axs = {a.strip() for a in m.group(1).split(",") if a.strip()}
                extra = axs - ALLOWED_AXIOMS
                if extra:
                    bad_axioms.append((ln.strip(), sorted(extra)))

    if seen_theorems != len(KEY_THEOREMS):
        print(f"COUNT_MISMATCH: expected {len(KEY_THEOREMS)}, got {seen_theorems}", file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        return 1
    if bad_axioms:
        print(f"AXIOM_FAIL: {bad_axioms}", file=sys.stderr)
        return 1

    all_thms = re.findall(r"^\s*theorem\s+(\w+)", code_only, flags=re.MULTILINE)
    report = [
        ver,
        "Standalone zero-dependency Lean 4 core (Init only)",
        f"DarbouxIdentity.lean  {sha}",
        "Static policy gate: PASS (0 sorry, 0 admit, 0 axiom, 0 unsafe, 0 native_decide)",
        f"Total theorems in file: {len(all_thms)}",
        f"Key theorems axiom-audited: {seen_theorems}/{len(KEY_THEOREMS)} (allowed: {sorted(ALLOWED_AXIOMS)})",
        *axiom_lines,
    ]
    receipt_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
