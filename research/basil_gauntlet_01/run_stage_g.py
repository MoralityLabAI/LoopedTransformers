"""Stage G: Compactification analysis, checkpoint manifest, and SHA-256 bundle manifest."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
LT_ROOT = SCRATCH / "LoopedTransformers"
DG_SRC = SCRATCH / "DataGoblin" / "src"
OUT_ROOT = SCRATCH / "BASIL-GAUNTLET-01"

for p in (str(LT_ROOT), str(DG_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datagoblin.research.basil_gauntlet import architecture_comparison_catalog
from lsa.instances import (
    aleph_architecture_instance,
    basil_architecture_instance,
    inkling_architecture_instance,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_checkpoint_manifest() -> dict[str, Any]:
    basil_dir = Path(
        r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
    )
    tsd_dir = Path(
        r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b-tsd\snapshots\d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
    )
    q08_dir = Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct")
    q17_dir = Path(r"D:\Research_Engine\models\Qwen3-1.7B-70d244c")

    entries: list[dict[str, Any]] = [
        {
            "checkpoint_id": "Rhine-AI/basil-1b",
            "role": "primary_target",
            "revision": "4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
            "upstream_code_commit": "e3a743a21e294576e3daacb8799cbf51a4f2185c",
            "stored_parameters": 1_000_251_648,
            "precision_evaluated": "bf16 (plus separate experimental weight-only int8)",
            "training_exposure": "89B tokens from scratch (~1.9e21 FLOPs) + TSVM Clipped-GDSD RL",
            "license_status": "undeclared_upstream_all_rights_reserved_until_clarified",
            "safetensors_bytes": (basil_dir / "model.safetensors").stat().st_size if (basil_dir / "model.safetensors").exists() else None,
            "safetensors_sha256": "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92",
            "config_sha256": sha256_file(basil_dir / "config.json") if (basil_dir / "config.json").exists() else None,
            "tokenizer_sha256": sha256_file(basil_dir / "tokenizer" / "tokenizer.json")
            if (basil_dir / "tokenizer" / "tokenizer.json").exists()
            else None,
        },
        {
            "checkpoint_id": "Rhine-AI/basil-1b-tsd",
            "role": "tsd_target",
            "revision": "d7b35d413d3fcb9c174b7e52e7dcd61f161af283",
            "upstream_code_commit": "e3a743a21e294576e3daacb8799cbf51a4f2185c",
            "stored_parameters": 1_000_251_648,
            "precision_evaluated": "bf16",
            "training_exposure": "Basil-1B + Block-Wise Temporal Self-Distillation (TSD)",
            "license_status": "undeclared_upstream_all_rights_reserved_until_clarified",
            "safetensors_bytes": (tsd_dir / "model.safetensors").stat().st_size if (tsd_dir / "model.safetensors").exists() else None,
            "safetensors_sha256": "5a071aa91ecde4206d4ec063795932f99d16d3f2a825cee5ca0c3bd5efaf1078",
            "config_sha256": sha256_file(tsd_dir / "config.json") if (tsd_dir / "config.json").exists() else None,
            "tokenizer_sha256": sha256_file(tsd_dir / "tokenizer" / "tokenizer.json")
            if (tsd_dir / "tokenizer" / "tokenizer.json").exists()
            else None,
        },
        {
            "checkpoint_id": "Qwen/Qwen3.5-0.8B-Instruct",
            "role": "local_comparison_arm",
            "revision": "local:Qwen3.5-0.8B-Instruct",
            "local_dir": str(q08_dir),
            "stored_parameters": 752_393_024,
            "precision_evaluated": "bf16 (CUDA)",
            "config_sha256": sha256_file(q08_dir / "config.json") if (q08_dir / "config.json").exists() else None,
            "training_exposure": "Alibaba Qwen3.5 pretraining + instruction post-training (trillions of tokens)",
        },
        {
            "checkpoint_id": "Qwen/Qwen3-1.7B",
            "role": "local_comparison_arm",
            "revision": "local:Qwen3-1.7B-70d244c",
            "local_dir": str(q17_dir),
            "stored_parameters": 2_031_739_904,
            "precision_evaluated": "bf16 (CUDA, peak 3,963.5 MiB / 4,095.5 MiB)",
            "config_sha256": sha256_file(q17_dir / "config.json") if (q17_dir / "config.json").exists() else None,
            "training_exposure": "Alibaba Qwen3 pretraining (~36T tokens) + post-training",
        },
        {
            "checkpoint_id": "DataGoblin/Aleph-1B",
            "role": "blocked_comparison_arm",
            "revision": "aleph-direct-a-10m-v2 (not locally resident)",
            "stored_parameters": 999_352_320,
            "status": "blocked_untrained_pilot_not_local",
            "note": "Only a 10M-position Colab engineering pilot exists (loss 7.035 nats/tok); architecture registered in LSA catalog.",
        },
        {
            "checkpoint_id": "DataGoblin/Baby-Goblin",
            "role": "blocked_comparison_arm",
            "revision": "none_on_disk",
            "status": "blocked_no_local_checkpoint",
        },
        {
            "checkpoint_id": "ThinkingMachines/Inkling-2-Mini",
            "role": "historical_architecture_comparator",
            "revision": "ggml-org/TML-d24-varloop-research-GGUF@618c48f1e3c54094333e3e652a92b1d99c52e34d",
            "status": "historical_only_exceeds_4gib_vram",
            "note": "~20 GB deployed weight footprint exceeds RTX 3050 4 GiB; never mixed with live verified task accuracy.",
        },
    ]
    return {"schema": "basil_gauntlet_01.checkpoint_manifest.v1", "checkpoints": entries}


def compute_compactification_metrics() -> dict[str, Any]:
    raw_path = OUT_ROOT / "raw_results.jsonl"
    raw_rows = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if raw_path.exists() else []
    c_rows = [r for r in raw_rows if r.get("stage") == "C"]
    d_rows = [r for r in raw_rows if r.get("stage") == "D"]

    # Group Stage C by arm
    c_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in c_rows:
        c_by_arm[r["arm_id"]].append(r)

    empirical_efficiency: dict[str, Any] = {}
    for arm_id, rows in sorted(c_by_arm.items()):
        solves = sum(1 for r in rows if r["verified_pass"])
        total_s = sum(float(r["elapsed_s"]) for r in rows)
        total_tflops = sum(float(r["estimated_flops"]) for r in rows) / 1e12
        params_m = float(rows[0].get("stored_parameters") or 1_000_251_648) / 1e6
        empirical_efficiency[arm_id] = {
            "n_tasks": len(rows),
            "verified_solves": solves,
            "accuracy": round(solves / max(len(rows), 1), 4),
            "stored_params_millions": round(params_m, 3),
            "total_gpu_seconds": round(total_s, 2),
            "total_estimated_tflops": round(total_tflops, 4),
            "verified_solves_per_million_stored_params": round(solves / max(params_m, 1e-6), 6),
            "verified_solves_per_gpu_second": round(solves / max(total_s, 1e-6), 6),
            "verified_solves_per_estimated_tflop": round(solves / max(total_tflops, 1e-6), 6),
            "device": rows[0].get("device"),
            "precision": rows[0].get("precision"),
        }

    # Marginal improvement per additional core visit (from Stage D R=1,2,3,4)
    d_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in d_rows:
        d_by_arm[r["arm_id"]].append(r)

    def _acc(arm: str) -> float | None:
        items = d_by_arm.get(arm, [])
        return (sum(1 for x in items if x["verified_pass"]) / len(items)) if items else None

    marginal_core: dict[str, Any] = {}
    for family, prefix in [
        ("gated_of_think", "D_R{r}_gated_think"),
        ("prefix_eb_think", "D_R{r}_prefixeb_think"),
        ("stepwise_T32_lh1", "D_R{r}_T32_lh1"),
        ("stepwise_T32_lh0", "D_R{r}_T32_lh0"),
    ]:
        accs = {r: _acc(prefix.format(r=r)) for r in (1, 2, 3, 4)}
        deltas = {}
        for r in (2, 3, 4):
            if accs[r] is not None and accs[r - 1] is not None:
                deltas[f"R{r-1}_to_R{r}"] = round(accs[r] - accs[r - 1], 4)
        mean_marginal = (
            round((accs[4] - accs[1]) / 3.0, 4)
            if (accs[4] is not None and accs[1] is not None)
            else None
        )
        marginal_core[family] = {
            "accuracy_by_R": {f"R{r}": (round(v, 4) if v is not None else None) for r, v in accs.items()},
            "step_deltas": deltas,
            "mean_marginal_acc_per_core_visit": mean_marginal,
        }

    # Marginal improvement per additional denoising pass (comparing T=8,10,12,16,32)
    marginal_denoise: dict[str, Any] = {}
    a_r4_t8 = _acc("D_CM_R4_T8_k4")
    a_r4_t32 = _acc("D_R4_T32_lh1")
    a_r1_t16 = _acc("D_CM_R1_T16_k2")
    a_r1_t32 = _acc("D_R1_T32_lh1")
    if a_r4_t8 is not None and a_r4_t32 is not None:
        marginal_denoise["R4_T8k4_to_T32k1"] = {
            "acc_T8": round(a_r4_t8, 4),
            "acc_T32": round(a_r4_t32, 4),
            "delta_T": 24,
            "marginal_acc_per_denoising_pass": round((a_r4_t32 - a_r4_t8) / 24.0, 6),
        }
    if a_r1_t16 is not None and a_r1_t32 is not None:
        marginal_denoise["R1_T16k2_to_T32k1"] = {
            "acc_T16": round(a_r1_t16, 4),
            "acc_T32": round(a_r1_t32, 4),
            "delta_T": 16,
            "marginal_acc_per_denoising_pass": round((a_r1_t32 - a_r1_t16) / 16.0, 6),
        }

    # State-transplant success per intervention dimension (from Stage E1 ITT & Stage E2 Qualified)
    stage_e_path = OUT_ROOT / "stage_e_summary.json"
    stage_e2_path = OUT_ROOT / "stage_e2_summary.json"
    transplant_per_dim: dict[str, Any] = {}
    if stage_e_path.exists():
        e_sum = json.loads(stage_e_path.read_text(encoding="utf-8"))
        arms = e_sum.get("arms", {})
        dim_map_e1 = [
            ("core_only_fdn06", 2048),
            ("svd_core_k32", 32),
            ("randsub_core_k32", 32),
            ("svd_core_k8", 8),
            ("randsub_core_k8", 8),
            ("loophole_only_fdn06", 2048),
            ("svd_loophole_k32", 32),
            ("randsub_loophole_k32", 32),
            ("svd_loophole_k8", 8),
            ("randsub_loophole_k8", 8),
            ("token_only_transplant", 32),
            ("full_block_state_rec_cache", 2048 * 2 + 32),
            ("full_state_donor_cache", 2048 * 2 + 32),
        ]
        for arm_name, eff_dim in dim_map_e1:
            if arm_name in arms:
                rec_rate = float(arms[arm_name]["donor_recovery_rate"])
                transplant_per_dim[f"E1_{arm_name}"] = {
                    "cohort": "E1_ITT",
                    "intervention_dimension": eff_dim,
                    "donor_recovery_rate": rec_rate,
                    "donor_recovery_per_dimension": round(rec_rate / max(eff_dim, 1), 6),
                }

    if stage_e2_path.exists():
        e2_sum = json.loads(stage_e2_path.read_text(encoding="utf-8"))
        arms2 = e2_sum.get("arms", {})
        # Prefix KV cache has 29 slots * 2 (K,V) * 2048 = 118,784 dims per prefix token;
        # we report per-token state dimensionality for each register clearly!
        dim_map_e2 = [
            ("E2_core_r1_fdn06_t1", 2048),
            ("E2_core_r3_fdn06_t1", 2048),
            ("E2_core_r3_sustained_t1_4", 2048),
            ("E2_svd_core_r3_k8", 8),
            ("E2_randsub_core_r3_k8", 8),
            ("E2_svd_core_r3_k32", 32),
            ("E2_randsub_core_r3_k32", 32),
            ("E2_svd_core_r3_k128", 128),
            ("E2_randsub_core_r3_k128", 128),
            ("E2_loophole_fdn06_t1", 2048),
            ("E2_loophole_sustained_t1_4", 2048),
            ("E2_token_only_t1", 32),
            ("E2_token_only_t4", 32),
            ("E2_full_block_rec_cache_t1", 2048 * 2 + 32),
            ("E2_full_block_rec_cache_t4", 2048 * 2 + 32),
            ("E2_prefix_kv_only_t1", 29 * 2 * 2048),
            ("E2_full_state_donor_cache_t1", 29 * 2 * 2048 + 2048 * 2 + 32),
        ]
        for arm_name, eff_dim in dim_map_e2:
            if arm_name in arms2:
                rec_itt = float(arms2[arm_name]["donor_recovery_itt"])
                rec_clean = arms2[arm_name].get("donor_recovery_clean_subset")
                transplant_per_dim[arm_name] = {
                    "cohort": "E2_qualified",
                    "intervention_dimension": eff_dim,
                    "donor_recovery_itt": rec_itt,
                    "donor_recovery_clean_subset": rec_clean,
                    "donor_recovery_itt_per_dimension": round(rec_itt / max(eff_dim, 1), 6),
                    "donor_recovery_clean_per_dimension": round(float(rec_clean) / max(eff_dim, 1), 6)
                    if rec_clean is not None
                    else None,
                }

    # LSA architecture catalog summary
    lsa_instances = {
        "basil_1b_R4": basil_architecture_instance(4).metadata,
        "basil_1b_R1": basil_architecture_instance(1).metadata,
        "inkling_2_mini_R3": inkling_architecture_instance(3).metadata,
        "aleph_1b_R2_S1": aleph_architecture_instance(2, 1).metadata,
    }

    return {
        "evidence_class_disclaimer": (
            "All efficiency ratios below are strictly empirical finite-sample measurements on the RTX 3050 4 GiB "
            "gauntlet and are NOT mathematical lower bounds or asymptotic scaling laws."
        ),
        "architecture_catalog": architecture_comparison_catalog(),
        "lsa_registered_instances": lsa_instances,
        "empirical_efficiency": empirical_efficiency,
        "marginal_improvement_per_core_visit": marginal_core,
        "marginal_improvement_per_denoising_pass": marginal_denoise,
        "state_transplant_success_per_dimension": transplant_per_dim,
    }


def write_sha256_manifest() -> dict[str, Any]:
    files = sorted(
        p for p in OUT_ROOT.rglob("*")
        if p.is_file()
        and p.name != "SHA256_MANIFEST.json"
        and p.name != "local_only_teacher_traces.jsonl"
        and p.suffix != ".pyc"
        and "__pycache__" not in p.parts
        and ".git" not in p.parts
    )
    entries = []
    for p in files:
        rel = p.relative_to(OUT_ROOT).as_posix()
        entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    manifest = {
        "schema": "basil_gauntlet_01.sha256_bundle_manifest.v1",
        "file_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "excluded_local_only": ["local_only_teacher_traces.jsonl (undeclared upstream license)"],
        "files": entries,
    }
    (OUT_ROOT / "SHA256_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ckpt_manifest = build_checkpoint_manifest()
    (OUT_ROOT / "checkpoint_manifest.json").write_text(json.dumps(ckpt_manifest, indent=2) + "\n", encoding="utf-8")

    comp = compute_compactification_metrics()
    (OUT_ROOT / "stage_g_compactification.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")

    sha_manifest = write_sha256_manifest()
    print(f"=== Stage G complete! Compactification metrics + SHA-256 manifest ({sha_manifest['file_count']} files) written ===", flush=True)


if __name__ == "__main__":
    main()
