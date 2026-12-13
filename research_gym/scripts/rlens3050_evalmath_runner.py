"""Batch EvalMath strict preflight & FSI-01 runner and aggregator for LT-RLENS-01."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

EVALMATH_ROOT = Path("tmp/evalmath")
PREFLIGHT_SCRIPT = EVALMATH_ROOT / "skills/evalmath-mechinterp-power/scripts/preflight.py"


def run_evalmath_on_dir(exp_dir: Path) -> dict:
    env = dict(os.environ)
    pp = [str(Path.cwd()), str((Path.cwd() / EVALMATH_ROOT / "src").resolve())]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)

    out = {"dir": str(exp_dir)}
    pilot_p = exp_dir / "pilot.json"
    if pilot_p.exists():
        pref_out = exp_dir / "preflight.json"
        cp = subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), "--pilot", str(pilot_p), "--out", str(pref_out), "--report", "--strict"],
            capture_output=True, text=True, env=env,
        )
        if not pref_out.exists():
            out["preflight"] = {
                "strict_exit_code": cp.returncode,
                "verdict": "VALIDATION_ERROR",
                "confirmation_authorized": False,
                "error": (cp.stderr or cp.stdout).strip(),
            }
        else:
            pref = json.loads(pref_out.read_text(encoding="utf-8"))
            out["preflight"] = {
                "strict_exit_code": cp.returncode,
                "experiment_id": pref.get("experiment_id"),
                "verdict": pref.get("verdict"),
                "pilot_observation": pref.get("pilot_observation"),
                "statistical_gate": pref.get("statistical_gate"),
                "confirmation_authorized": pref.get("confirmation_authorized"),
                "mean_pilot_effect": pref.get("mean_pilot_effect"),
                "pilot_world_sigma": pref.get("pilot_world_sigma"),
                "observed_worst_sham": pref.get("observed_worst_sham"),
                "upper_sham_quantile": pref.get("upper_sham_quantile"),
                "mechanistic_variation_floor": pref.get("mechanistic_variation_floor"),
                "pilot_worlds": pref.get("pilot_worlds"),
                "approx_worlds_for_80pct_power": pref.get("approx_worlds_for_80pct_power"),
                "approx_resolvable_effect": pref.get("approx_resolvable_effect"),
                "reasons": pref.get("reasons"),
                "next_action": pref.get("next_action"),
            }

    fsi_cases = exp_dir / "fsi_cases.jsonl"
    fsi_reg = exp_dir / "fsi_registration.json"
    if fsi_cases.exists() and fsi_reg.exists():
        fsi_out = exp_dir / "fsi.json"
        cp2 = subprocess.run(
            [sys.executable, "-m", "research_gym.scripts.evalmath_fsi_gate",
             "--cases", str(fsi_cases), "--registration", str(fsi_reg), "--report", str(fsi_out)],
            capture_output=True, text=True, env=env,
        )
        if cp2.returncode != 0:
            out["fsi_error"] = cp2.stderr.strip()
        else:
            fsi = json.loads(fsi_out.read_text(encoding="utf-8"))
            out["fsi"] = {
                "exit_code": cp2.returncode,
                "experiment_id": fsi.get("experiment_id"),
                "verdict": fsi.get("verdict"),
                "n_cases": fsi.get("n_cases"),
                "n_clusters": fsi.get("n_clusters"),
                "paired_counts": fsi.get("paired_counts"),
                "group_macro_effect": fsi.get("group_macro_effect"),
                "p_value": fsi.get("p_value"),
                "adjusted_p_value": fsi.get("adjusted_p_value"),
                "registration_sha256": fsi.get("registration_sha256"),
                "outcomes_sha256": fsi.get("outcomes_sha256"),
            }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("experiments/lt_rlens_01"))
    p.add_argument("--out", type=Path, default=Path("experiments/lt_rlens_01/evalmath_master_summary.json"))
    a = p.parse_args()
    dirs = sorted({fp.parent for fp in a.root.rglob("pilot.json")})
    results = [run_evalmath_on_dir(d) for d in dirs]
    a.out.write_text(json.dumps({"n_scored": len(results), "entries": results}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for r in results:
        pf = r.get("preflight", {})
        fsi = r.get("fsi", {})
        print(
            f"{r['dir']}: preflight={pf.get('verdict')} (exit={pf.get('strict_exit_code')}, "
            f"mean={pf.get('mean_pilot_effect')}, floor={pf.get('mechanistic_variation_floor')}, "
            f"sham95={pf.get('upper_sham_quantile')}) | fsi={fsi.get('verdict')} (n={fsi.get('n_clusters')})"
        )


if __name__ == "__main__":
    main()
