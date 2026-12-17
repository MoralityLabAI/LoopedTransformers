"""CPU adapters for the repository's six symbolic LOOP-T task families.

Every family fits the pinned native BPD implementation on a frozen teacher.
These development diagnostics emit terminal task classes.  Official NoCoT-Bench
language-model indices are inapplicable to these task-specific vocabularies.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import math
import os
from pathlib import Path
import random
import time
from typing import Any

try:
    from .native_contract import object_hash, tensor_state_hash
except ImportError:
    from native_contract import object_hash, tensor_state_hash


GYMS = {
    "lt_rmp_pointer_chase": "pointer_chase",
    "lt_rmp_gated_pointer_chase": "gated_pointer_chase",
    "lt_rmp_reachability": "reachability",
    "lt_rmp_sudoku4": "sudoku4",
    "lt_aux_masked_pointer_chase": "masked_pointer_chase",
    "lt_aux_modular_recurrence": "modular_recurrence",
}
BPD_GYMS = set(GYMS)


def _integer(config: dict, key: str, default: int, *, minimum: int = 1,
             maximum: int = 4096, aliases: tuple[str, ...] = ()) -> int:
    value = next((config[k] for k in (key, *aliases) if k in config), default)
    value = int(value)
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} must be in [{minimum}, {maximum}]")
    return value


def _examples(family: Any, n: int, split: str, seed: int, task_depths: list[int]) -> list[dict]:
    """Partition by source structure, so related variants cannot cross splits."""
    from research_gym.interp.tasks import pack, structure_hash

    rng = random.Random(f"nocot-native-lt-v1:{seed}:{family.name}:{split}")
    rows, seen = [], set()
    for attempt in range(max(10000, n * 1000)):
        depth = task_depths[len(rows) % len(task_depths)]
        semantic = family.sample(rng, depth)
        root = structure_hash(family, semantic)
        is_dev = int(root[:12], 16) % 5 == 0
        if is_dev != (split == "development") or root in seen:
            continue
        solution = family.solve(semantic)
        tokens = list(pack(family.name, family.encode(semantic)))
        rows.append({"root_id": root, "tokens": tokens,
                     "target": int(solution.target_token),
                     "task_depth": int(solution.depth), "semantic": semantic})
        seen.add(root)
        if len(rows) == n:
            return rows
    raise RuntimeError(f"could not sample {n} unique {split} roots for {family.name}")


def _evaluate(model: Any, examples: list[dict], depths: list[int], *, family: str,
              arm: str, seed: int, context_factory: Any = None) -> tuple[list[dict], dict]:
    """Count physical executions through a hook and verify state immutability."""
    import torch

    model.eval()
    before = tensor_state_hash(model)
    counter = [0]

    def visit_hook(_module: Any, _inputs: Any, _output: Any) -> None:
        counter[0] += 1

    handle = model.get_submodule("blocks.0").register_forward_hook(visit_hook)
    rows = []
    try:
        with torch.no_grad():
            for depth in depths:
                for example in examples:
                    tokens = torch.tensor([example["tokens"]], dtype=torch.long)
                    context = context_factory(depth, tokens) if context_factory else nullcontext()
                    counter[0] = 0
                    start = time.perf_counter()
                    with context:
                        output = model(tokens, depth_visits=depth)
                    elapsed = (time.perf_counter() - start) * 1000.0
                    logits = output.logits[0, -1]
                    if not torch.isfinite(logits).all():
                        raise RuntimeError(f"nonfinite terminal logits for {arm}")
                    if counter[0] != depth or len(output.visit_outputs) != depth:
                        raise RuntimeError(f"{arm} executed {counter[0]} blocks for requested {depth}")
                    prediction = int(logits.argmax().item())
                    rows.append({
                        "root_id": example["root_id"], "domain": family,
                        "arm": arm, "depth": depth, "outer_depth": depth, "seed": seed,
                        "checkpoint_sha256": before,
                        "prompt_sha256": object_hash(example["tokens"]),
                        "prediction": prediction, "target": example["target"],
                        "correct": prediction == example["target"],
                        "observed_visits": counter[0], "expected_visits": depth,
                        "visit_unit": "physical_shared_transformer_block",
                        "latency_ms": elapsed, "answer_kind": "terminal_class",
                        "text_cot_tokens": 0, "task_depth": example["task_depth"],
                    })
    finally:
        handle.remove()
    after = tensor_state_hash(model)
    if after != before:
        raise RuntimeError(f"{arm} modified its frozen checkpoint during depth evaluation")
    for row in rows:
        row["parameter_hash_after"] = after
    return rows, {"checkpoint_sha256": before, "parameter_hash_after": after,
                  "frozen_across_depths": True, "rows": len(rows)}


def _summary(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["arm"], row["depth"]), []).append(row)
    return [{"arm": arm, "depth": depth, "n_roots": len(group),
             "correct": sum(int(row["correct"]) for row in group),
             "accuracy": sum(int(row["correct"]) for row in group) / len(group),
             "mean_latency_ms": sum(row["latency_ms"] for row in group) / len(group)}
            for (arm, depth), group in sorted(groups.items())]


def _fit_native_bpd(model: Any, train_tokens: Any, config: dict, *, max_depth: int,
                    seed: int) -> tuple[Any, Any, dict]:
    import torch
    from research_gym.interp.aux_gym_v2_native_bpd import (
        AuxRolloutAdapter, BPD_REVISION, SITE, import_bpd,
    )

    checkout_value = (config.get("bpd_native_root") or os.environ.get("BPD_NATIVE_ROOT")
                      or config.get("bpd_checkout") or config.get("bpd_root"))
    if not checkout_value:
        raise ValueError("native BPD arms require bpd_native_root or BPD_NATIVE_ROOT")
    bpd = import_bpd(Path(checkout_value))
    torch.manual_seed(seed + 1907)
    generator = torch.Generator().manual_seed(seed + 1907)
    components = _integer(config, "bpd_components", 8, maximum=128)
    steps = _integer(config, "bpd_steps", 4, maximum=128)
    warmup = _integer(config, "bpd_warmup_steps", 2, minimum=0, maximum=128)
    batch = min(_integer(config, "bpd_batch_size", 2, maximum=32), len(train_tokens))
    original = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    calibration = train_tokens[:batch]
    model.eval()
    with torch.no_grad():
        clean_before = model(calibration, depth_visits=max_depth).logits[:, -1].clone()
    # This explicit zero baseline makes delta_mask=0 the literal VU reconstruction.
    ablation = bpd.AblationConfig(mode="zero", sphere_rescale=False)
    bmodel = bpd.BPDModel(model, {SITE: components}, max_passes=max_depth,
                          ablation=ablation, init_svd=True)
    cfg = bpd.BPDConfig(
        c_per_module={SITE: components}, n_passes=max_depth, n_steps=steps,
        batch_size=batch, seq_len=int(train_tokens.shape[1]), seed=seed + 1907,
        rollout_mode="closed_loop", faithfulness_warmup_steps=warmup,
        ablation=ablation,
        ci=bpd.CIConfig(d_model=32, n_blocks=1, n_heads=4, mlp_hidden=64,
                        max_passes=max_depth, max_seq_len=int(train_tokens.shape[1])),
        adversary=bpd.AdversaryConfig(inner_steps=2, eval_steps_grid=(0, 2)),
        null_calibration=bpd.NullCalibrationConfig(use_tolerance_weights=False),
    )
    trainer = bpd.BPDTrainer(bmodel, cfg, AuxRolloutAdapter(model), device=torch.device("cpu"))
    clean = trainer.run_clean_rollout(calibration)
    parity = float((clean.readouts[max_depth - 1][:, -1] - clean_before).abs().max())
    if parity > 1e-5:
        raise RuntimeError(f"native BPD wrapping changed clean teacher: max error {parity}")
    start = time.perf_counter()
    factor_before = {"V": bmodel.wrappers[SITE].V.detach().clone(),
                     "U": bmodel.wrappers[SITE].U.detach().clone()}
    warm_loss = trainer.run_faithfulness_warmup()
    tolerances = trainer.calibrate_baselines(calibration)
    history = []
    for step in range(steps):
        indices = torch.randint(len(train_tokens), (batch,), generator=generator)
        record = asdict(trainer.train_step(train_tokens[indices], step))
        for key, value in record.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise RuntimeError(f"nonfinite native BPD training metric: {key}")
        history.append(record)
    elapsed = time.perf_counter() - start
    after_state = model.state_dict()
    for name, tensor in original.items():
        wrapped_name = SITE + ".W_target" if name == SITE + ".weight" else name
        if not torch.equal(tensor, after_state[wrapped_name]):
            raise RuntimeError(f"native BPD changed frozen teacher state {name}")
    wrapper = bmodel.wrappers[SITE]
    delta = sum(float((getattr(wrapper, key).detach() - value).norm())
                for key, value in factor_before.items())
    if not delta > 0:
        raise RuntimeError("native BPD factors did not change during fitting")
    relative_residual = float((wrapper.W_target - wrapper.reconstructed_weight()).norm().detach()
                              / wrapper.W_target.norm().clamp_min(1e-12))
    strength = wrapper.V.detach().norm(dim=0) * wrapper.U.detach().norm(dim=1)
    selected = int(strength.argmax().item())
    factors = torch.nn.Module()
    factors.register_buffer("V", wrapper.V.detach())
    factors.register_buffer("U", wrapper.U.detach())
    # Selection uses only learned weights, before development evaluation.
    bmodel.clear_schedules()
    bmodel.reset_wrappers()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    diagnostics = {
        "bpd_revision": BPD_REVISION, "site": SITE, "components": components,
        "steps": steps, "warmup_steps": warmup, "fit_seconds": elapsed,
        "native_trainer": "mechinterp.bpd.BPDTrainer",
        "fit_uses": "training tokens and frozen teacher behaviors",
        "training_config": asdict(cfg), "history": history,
        "warmup_faithfulness_loss": float(warm_loss),
        "pass_tolerances": tolerances, "clean_logit_parity_max_abs": parity,
        "factor_parameter_change_l2_sum": delta,
        "factor_state_sha256": tensor_state_hash(factors),
        "relative_weight_residual": relative_residual,
        "selected_component": selected,
        "selection_rule": "largest norm(V[:,c]) * norm(U[c,:]); frozen before development",
        "teacher_weights_unchanged": True,
        "ablation_baseline": "zero; sphere rescaling disabled",
        "null_calibration": "uniform pass weights for bounded engineering run",
    }
    return bpd, bmodel, diagnostics


def run(config: dict) -> dict:
    """Train a tiny native task teacher and evaluate one frozen recurrence grid."""
    import torch
    import torch.nn.functional as F
    from research_gym.interp.models import build_model
    from research_gym.interp.tasks import FAMILIES

    gym = str(config.get("gym", ""))
    if gym not in GYMS:
        raise ValueError(f"unknown LT gym {gym!r}; expected one of {sorted(GYMS)}")
    family_name = GYMS[gym]
    family = FAMILIES[family_name]
    seed = _integer(config, "seed", 1, minimum=0, maximum=2**31 - 1)
    depths = [int(value) for value in config.get("depths", [1, 2, 3, 4])]
    if not depths or sorted(set(depths)) != depths or min(depths) < 1 or max(depths) > 16:
        raise ValueError("depths must be increasing unique integers in 1..16")
    task_depths = [int(value) for value in config.get("task_depths", list(family.id_depths[:3]))]
    if not task_depths or any(value not in family.id_depths for value in task_depths):
        raise ValueError(f"task_depths must come from {family.id_depths}")
    steps = _integer(config, "train_steps", 64, maximum=512, aliases=("steps",))
    n_train = _integer(config, "train_roots", 128, maximum=4096, aliases=("train_items",))
    n_dev = _integer(config, "dev_roots", 32, maximum=512, aliases=("eval_roots", "roots", "n_roots"))
    batch = min(_integer(config, "batch_size", 8, maximum=64), n_train)
    width = _integer(config, "hidden_size", 32, minimum=8, maximum=128)
    if width % 4:
        raise ValueError("hidden_size must be divisible by four attention heads")
    threads = _integer(config, "threads", 2, maximum=8)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    train = _examples(family, n_train, "train", seed, task_depths)
    dev = _examples(family, n_dev, "development", seed, task_depths)
    train_roots = {example["root_id"] for example in train}
    dev_roots = {example["root_id"] for example in dev}
    if train_roots & dev_roots:
        raise RuntimeError("source-root leakage across train/development")
    train_tokens = torch.tensor([example["tokens"] for example in train], dtype=torch.long)
    train_targets = torch.tensor([example["target"] for example in train], dtype=torch.long)
    model = build_model("LOOP-T", hidden_size=width, num_heads=4, visits=max(depths))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    initial_hash = tensor_state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 0.003)),
                                  weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed + 101)
    losses = []
    start = time.perf_counter()
    model.train()
    for step in range(steps):
        indices = torch.randint(n_train, (batch,), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        output = model(train_tokens[indices], depth_visits=max(depths))
        loss = F.cross_entropy(output.logits[:, -1], train_targets[indices])
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite teacher training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    train_seconds = time.perf_counter() - start
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    teacher_hash = tensor_state_hash(model)
    if teacher_hash == initial_hash:
        raise RuntimeError("teacher checkpoint did not change during actual fitting")
    rows, dense_receipt = _evaluate(model, dev, depths, family=family_name,
                                     arm="lt_loop_t_trained", seed=seed)
    arm_receipts = {"lt_loop_t_trained": dense_receipt}
    diagnostics: dict[str, Any] = {
        "teacher": {"updates": steps, "train_seconds": train_seconds,
                    "loss_first": losses[0], "loss_last": losses[-1],
                    "loss_first_8_mean": sum(losses[:8]) / len(losses[:8]),
                    "loss_last_8_mean": sum(losses[-8:]) / len(losses[-8:]),
                    "initial_checkpoint_sha256": initial_hash,
                    "trained_checkpoint_sha256": teacher_hash,
                    "training_depth": max(depths), "objective": "terminal-token cross entropy"},
        "source_root_overlap": 0,
        "development_target_counts": {str(target): sum(x["target"] == target for x in dev)
                                      for target in sorted({x["target"] for x in dev})},
    }
    if gym in BPD_GYMS:
        from research_gym.interp.aux_gym_v2_native_bpd import SITE
        bpd, bmodel, native = _fit_native_bpd(model, train_tokens, config,
                                             max_depth=max(depths), seed=seed)
        selected = native["selected_component"]
        wrapper = bmodel.wrappers[SITE]

        def reconstructed(depth: int, tokens: Any) -> Any:
            schedule = bpd.PassMaskSchedule(
                comp_mask=torch.ones(tokens.shape[0], depth, tokens.shape[1], wrapper.C),
                delta_mask=torch.zeros(tokens.shape[0], depth, tokens.shape[1]))
            return bmodel.masked_components({SITE: schedule})

        contexts = {
            "lt_native_bpd_clean": lambda _r, _x: bmodel.target_capture(update_means=False),
            "lt_native_bpd_reconstructed": reconstructed,
            "lt_native_bpd_component_ablation": lambda _r, _x: bmodel.intervene(
                SITE, selected, mode="ablate"),
            "lt_native_bpd_sham": lambda _r, _x: bmodel.intervene(
                SITE, selected, mode="scale", scale=1.0),
        }
        for arm, context in contexts.items():
            new_rows, receipt = _evaluate(model, dev, depths, family=family_name,
                                           arm=arm, seed=seed, context_factory=context)
            rows.extend(new_rows)
            arm_receipts[arm] = receipt
        dense_predictions = {(row["root_id"], row["depth"]): row["prediction"]
                             for row in rows if row["arm"] == "lt_loop_t_trained"}
        for row in rows:
            if row["arm"] in {"lt_native_bpd_clean", "lt_native_bpd_sham"}:
                if row["prediction"] != dense_predictions[(row["root_id"], row["depth"])]:
                    raise RuntimeError("clean/sham native BPD arm changed the teacher prediction")
        diagnostics["native_bpd"] = native
        diagnostics["native_bpd"]["clean_and_sham_prediction_parity"] = True
    diagnostics["arms"] = arm_receipts
    diagnostics["development_accuracy_by_depth"] = _summary(rows)
    diagnostics["competence_claim"] = "bounded development run; accuracy reported without a pass threshold"
    checkpoint_dir = config.get("checkpoint_dir")
    if checkpoint_dir:
        directory = Path(checkpoint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / f"{gym}-seed{seed}.pt"
        torch.save({"model_state": model.state_dict(), "config": config,
                    "family": family_name, "teacher_sha256": teacher_hash}, checkpoint)
        diagnostics["checkpoint_path"] = str(checkpoint)
        diagnostics["checkpoint_file_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if gym in BPD_GYMS:
            factor_path = directory / f"{gym}-seed{seed}-bpd-factors.pt"
            torch.save({"V": wrapper.V.detach().cpu(), "U": wrapper.U.detach().cpu()}, factor_path)
            diagnostics["native_bpd"].update(
                factor_path=str(factor_path),
                factor_sha256=hashlib.sha256(factor_path.read_bytes()).hexdigest())
    metadata = {
        "gym": gym, "family": family_name,
        "arms": list(arm_receipts),
        "native_bpd_applied": True,
        "native_bpd_site": "blocks.0.mlp.2",
        "native_bpd_interface": "research_gym.interp.aux_gym_v2_native_bpd.AuxRolloutAdapter",
        "native_bpd_extended_to_rmp_family": gym.startswith("lt_rmp_"),
        "scope": "native symbolic development NoCoT diagnostics",
        "model": "research_gym.interp.models.build_model(LOOP-T)",
        "task_generator": "research_gym.interp.tasks.FAMILIES",
        "hidden_size": width, "parameter_count": parameter_count,
        "seed": seed, "depths": depths, "task_depths": task_depths,
        "train_roots": n_train, "development_roots": n_dev,
        "train_roots_sha256": object_hash(sorted(train_roots)),
        "development_roots_sha256": object_hash(sorted(dev_roots)),
        "split_rule": "source structure SHA256 modulo 5: development=0, training=1..4",
        "answer_kind": "terminal_class", "vocabulary_size": 2048,
        "vocabulary": "fixed symbolic task tokens", "text_cot_tokens": 0,
        "latent_recurrence": True, "train_steps": steps,
        "recurrence_hook": "blocks.0 forward hook; one shared physical block per depth",
        "latency_scope": "single-example CPU forward plus arm context, milliseconds",
        "official_nocot_eligible": False,
        "official_nocot_ineligibility_reason": "task-specific symbolic tokenizer and terminal class head",
        "official_ncri": None, "official_ncki": None,
        "official_bank_used": False, "independence_unit": "source structure root",
        "inference_scope": "descriptive engineering diagnostics; no confirmed mechanistic claim",
    }
    return {"metadata": metadata, "rows": rows, "diagnostics": diagnostics}
