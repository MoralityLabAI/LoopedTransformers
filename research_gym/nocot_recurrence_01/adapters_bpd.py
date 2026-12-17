"""Native BPD task adapters for bounded, direct-answer recurrence diagnostics.

The task decoders return terminal classes.  Official text NoCoT scoring requires
a separate tokenizer/text-LM adapter.  Every scored recurrence count is checked
with a hook on the physical module that executes the recurrent computation.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import time
from typing import Any

from .native_contract import object_hash, tensor_state_hash


BPD_PIN = "25c31aa0dfc2f1a6525de11fea47d299bc221ecc"
SLM_BPD_PIN = "42ecc8e8dc3675a839167a588767f53fba1224ff"
SLM_LOOPED_PIN = "68eb6f1c2cca99809e83142f6802c429decb6d3a"
DEFAULT_GYMS = (
    "bpd_trm_sudoku4", "bpd_trm_arc_style", "bpd_trm_storyworld",
    "bpd_inkling_router", "bpd_loop_slm",
)
GYMS = DEFAULT_GYMS + ("bpd_ncg02",)


@contextmanager
def _source_tree(root: Path, *, vendor: Path | None = None,
                 extra: Path | None = None):
    """Keep pinned BPD imports apart from a caller's other BPD revision."""
    saved_path = sys.path[:]
    names = [name for name in sys.modules
             if name == "mechinterp" or name.startswith("mechinterp.")
             or name in {"evalmath_preflight", "_nocot_ncg02_pilot"}]
    saved_modules = {name: sys.modules.pop(name) for name in names}
    prefix = [str(path) for path in (vendor, extra, root) if path is not None]
    sys.path[:0] = prefix
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for name in list(sys.modules):
            if (name == "mechinterp" or name.startswith("mechinterp.")
                    or name in {"evalmath_preflight", "_nocot_ncg02_pilot"}):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        importlib.invalidate_caches()


def _bounds(config: dict[str, Any]) -> tuple[list[int], int, int, int]:
    depths = list(config.get("depths", [1, 2, 3, 4]))
    if (not depths or any(type(d) is not int or d < 1 or d > 12 for d in depths)
            or len(set(depths)) != len(depths)):
        raise ValueError("depths must be distinct positive integers at most 12")
    samples = int(config.get("eval_cases", config.get("samples", 32)))
    updates = int(config.get("train_steps", config.get("updates", 64)))
    seed = int(config.get("seed", 901))
    if not 1 <= samples <= 128 or not 1 <= updates <= 128 or seed < 0:
        raise ValueError("samples and train_steps must be 1..128; seed must be nonnegative")
    return sorted(depths), samples, updates, seed


def _file_receipt(path: Path, root: Path | None = None) -> dict[str, str]:
    return {"path": str(path.relative_to(root)) if root else str(path),
            "file_sha256": sha256(path.read_bytes()).hexdigest()}


def _assert_revision(root: Path, revision: str):
    actual = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError(f"source revision mismatch: {root}: {actual} != {revision}")


@contextmanager
def _decoder_tree(root: Path):
    """Select historical decoder modules while retaining this runner package."""
    _assert_revision(root, SLM_LOOPED_PIN)
    import research_gym
    package_path = research_gym.__path__
    missing = object()
    previous_neural = getattr(research_gym, "neural", missing)
    names = [name for name in sys.modules
             if name == "research_gym.neural" or name.startswith("research_gym.neural.")
             or name == "lsa" or name.startswith("lsa.")]
    saved = {name: sys.modules.pop(name) for name in names}
    saved_path = sys.path[:]
    research_gym.__path__ = [str(root / "research_gym")]
    # Keep the active BPD source first; this checkout has its own mechinterp package.
    sys.path.insert(1, str(root))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for name in list(sys.modules):
            if (name == "research_gym.neural" or name.startswith("research_gym.neural.")
                    or name == "lsa" or name.startswith("lsa.")):
                sys.modules.pop(name, None)
        sys.modules.update(saved)
        research_gym.__path__ = package_path
        if previous_neural is missing:
            if hasattr(research_gym, "neural"):
                delattr(research_gym, "neural")
        else:
            research_gym.neural = previous_neural
        sys.path[:] = saved_path
        importlib.invalidate_caches()


def _save_checkpoint(model, config, gym, seed, recipe):
    """Record both canonical tensor identity and optional serialized custody."""
    import torch
    state_hash = tensor_state_hash(model)
    receipt = {"tensor_state_sha256": state_hash, "recipe": recipe}
    destination = config.get("checkpoint_dir")
    if destination is None and config.get("artifact_dir"):
        destination = Path(config["artifact_dir"]) / "checkpoints"
    if destination is not None:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"{gym}_seed{seed}.pt"
        torch.save({"state_dict": model.state_dict(), "recipe": recipe,
                    "tensor_state_sha256": state_hash}, path)
        receipt.update(_file_receipt(path))
    return receipt


def _metadata(config, model, seed, recipe, sources):
    root = Path(config["bpd_root"]).resolve()
    gym = config["gym"]
    return {
        "gym": gym, "source_repository": "MoralityLabAI/BPD",
        "source_commit": BPD_PIN,
        "evidence_class": "engineering_only_native_direct_answer",
        "official_nocot_eligible": False,
        "official_nocot_exclusion": "terminal task-class head; text tokenizer and general-language generation absent",
        "checkpoint_hash_kind": "canonical_tensor_state_sha256",
        "checkpoint": _save_checkpoint(model, config, gym, seed, recipe),
        "train_steps": recipe.get("updates", recipe.get("steps")),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "source_files": [_file_receipt(root / p, root) for p in sources],
        "confirmation_cohorts_opened": False,
        "inference_policy": "terminal answer at requested recurrence; emitted reasoning tokens = 0",
        "statistical_unit": "paired generated task root conditional on one trained checkpoint",
    }


def _row(*, gym, domain, arm, depth, seed, root_id, prompt_hash,
         prediction, target, before, after, visits, expected, latency, **extra):
    if visits != expected:
        raise AssertionError(f"{gym} executed {visits} physical visits; expected {expected}")
    if before != after:
        raise AssertionError("model tensor state changed during scored inference")
    return {
        "root_id": root_id, "domain": domain, "arm": arm,
        "depth": depth, "seed": seed,
        "checkpoint_sha256": before, "prompt_sha256": prompt_hash,
        "prediction": prediction, "target": target,
        "correct": prediction == target,
        "observed_visits": visits, "expected_visits": expected,
        "latency_ms": latency, "answer_kind": "terminal_class",
        "text_cot_tokens": 0, "parameter_hash_after": after,
        **extra,
    }


def _trm(config):
    import torch
    from mechinterp.bpd.experiments.depth_steering_gym import ci_pilot as native
    gym = config["gym"]
    family = gym.removeprefix("bpd_trm_")
    depths, n, updates, seed = _bounds(config)
    torch.set_num_threads(int(config.get("threads", 2)))
    model, loss = native.train(seed, family, updates=updates,
                               batch=int(config.get("batch_size", 16)))
    model.eval()
    recipe = {"training_entrypoint": "depth_steering_gym.ci_pilot.train",
              "seed": seed, "updates": updates,
              "batch_size": int(config.get("batch_size", 16)),
              "supervised_outer_depths": list(native.FIT), "final_loss": loss}
    metadata = _metadata(config, model, seed, recipe, [
        "mechinterp/bpd/experiments/depth_steering_gym/ci_pilot.py",
        "mechinterp/bpd/experiments/depth_steering_gym/worlds.py",
        "mechinterp/loopscope02/scripts/trm_sudoku.py"])
    metadata.update({"architecture": "PureSudokuTRM shared attention transformer",
        "arms": ["native", "state_reset"],
        "bpd_fit_status": "BPD repository native task gym; sparse factor decomposition unfitted",
        "depth_unit": "outer_ACT_step", "h_cycles": model.h_cycles,
        "l_cycles": model.l_cycles, "physical_layers": len(model.layers),
        "task_decoder": "digit_logits restricted to task classes, terminal exact answer",
        "task_class_count": 5 if family == "storyworld" else 4,
        "physical_visits_per_depth": model.h_cycles * (model.l_cycles + 1) * len(model.layers),
        "official_arc1_evaluated": False,
        "task_label_provenance": "independent exact host task generator",
        "storyworld_endpoint": "public-state expert next action" if family == "storyworld" else None,
        "state_reset_control": "reinitialize both latent states before each outer step",
        "training_roots_and_evaluation_roots_disjoint": True})
    eval_seed = int(config.get("eval_seed", 2870001)) + {
        "sudoku4": 0, "arc_style": 10000, "storyworld": 20000}[family]
    inputs, gold = native.cases(family, eval_seed, n, "eval")
    before = tensor_state_hash(model)
    counter = [0]

    def count(_module, _args, _output):
        counter[0] += 1

    hooks = [block.register_forward_hook(count) for block in model.layers]
    rows = []
    try:
        with torch.inference_mode():
            for i in range(n):
                x = inputs[i:i+1]
                target = int(gold[i, 0]) if family == "storyworld" else gold[i].tolist()
                prompt_hash = object_hash({"family": family, "input_tokens": x[0].tolist()})
                root_id = f"{gym}:eval{eval_seed}:case{i:04d}"
                for arm in ("native", "state_reset"):
                    for depth in depths:
                        counter[0] = 0
                        started = time.perf_counter()
                        emb = model.encode_inputs(x)
                        zh, zl = model.init_states(1)
                        for step in range(depth):
                            if arm == "state_reset" and step:
                                zh, zl = model.init_states(1)
                            zh, zl = model.act_step(zh, zl, emb)
                        logits = model.digit_logits(zh)
                        classes = logits[:, :, :5 if family == "storyworld" else 4].argmax(-1)
                        prediction = int(classes[0, 0]) if family == "storyworld" else classes[0].tolist()
                        latency = (time.perf_counter() - started) * 1000
                        after = tensor_state_hash(model)
                        rows.append(_row(gym=gym, domain=f"bpd_{family}", arm=arm,
                            depth=depth, seed=seed, root_id=root_id,
                            prompt_hash=prompt_hash, prediction=prediction, target=target,
                            before=before, after=after, visits=counter[0],
                            expected=depth * metadata["physical_visits_per_depth"],
                            latency=latency, outer_depth=depth,
                            visit_unit="physical_transformer_block",
                            task_token_accuracy=(float((classes[0] == gold[i]).float().mean())
                                                 if family != "storyworld" else float(prediction == target))))
    finally:
        for hook in hooks:
            hook.remove()
    return {"metadata": metadata, "rows": rows,
            "diagnostics": {"evaluation_seed": eval_seed, "fresh_task_roots": n,
                "per_arm_rows": n * len(depths), "supervised_outer_depths": list(native.FIT),
                "parameter_hash_unchanged": tensor_state_hash(model) == before,
                "control_depth1_parity": all(
                    row["prediction"] == next(other["prediction"] for other in rows
                        if other["root_id"] == row["root_id"] and other["arm"] == "native" and other["depth"] == 1)
                    for row in rows if row["arm"] == "state_reset" and row["depth"] == 1)}}


def _router(config):
    import torch
    from mechinterp.bpd.experiments.inkling_routing import native_model as native
    depths, n, updates, seed = _bounds(config)
    gym = config["gym"]
    model, training = native.train_source(seed=seed, steps=updates,
        loops=3, width=16, batch_size=int(config.get("batch_size", 192)),
        threads=int(config.get("threads", 2)))
    metadata = _metadata(config, model, seed, training, [
        "mechinterp/bpd/experiments/inkling_routing/native_model.py"])
    metadata.update({"architecture": "TinyCrossLoopRouter shared linear routing network",
        "arms": ["native", "state_reset"],
        "transformer": False, "pretrained_inkling_weights": False,
        "depth_unit": "writer_reader_recurrent_pass", "physical_visits_per_depth": 1,
        "bpd_fit_status": "native learned routing positive control; sparse factor decomposition unfitted",
        "state_reset_control": "zero recurrent inputs at feedback and core modules",
        "task_label_provenance": "queried bit from independently generated two-slot inputs"})
    eval_seed = int(config.get("eval_seed", 2870001)) + 30000
    samples = native.make_batch(eval_seed, n)
    before = tensor_state_hash(model)
    visits = [0]

    def count(_module, _args, _output):
        visits[0] += 1

    def reset(_module, args):
        return (torch.zeros_like(args[0]),)

    counter = model.writer.register_forward_hook(count)
    original_loops = model.loops
    rows = []
    try:
        with torch.inference_mode():
            for i in range(n):
                batch = native.Batch(samples.bits[i:i+1], samples.query[i:i+1], samples.noise[i:i+1])
                target = int(batch.labels[0])
                prompt_hash = object_hash({"bits": batch.bits[0].tolist(),
                    "query": int(batch.query[0]), "noise": batch.noise[0].tolist()})
                for arm in ("native", "state_reset"):
                    controls = ([model.feedback.register_forward_pre_hook(reset),
                                 model.core.register_forward_pre_hook(reset)]
                                if arm == "state_reset" else [])
                    try:
                        for depth in depths:
                            model.loops = depth
                            visits[0] = 0
                            started = time.perf_counter()
                            output = model(batch)
                            prediction = int(output["logits"].argmax(-1)[0])
                            latency = (time.perf_counter() - started) * 1000
                            rows.append(_row(gym=gym, domain="bpd_two_slot_router", arm=arm,
                                depth=depth, seed=seed, root_id=f"{gym}:eval{eval_seed}:case{i:04d}",
                                prompt_hash=prompt_hash, prediction=prediction, target=target,
                                before=before, after=tensor_state_hash(model),
                                visits=visits[0], expected=depth, latency=latency,
                                visit_unit="physical_writer", outer_depth=depth))
                    finally:
                        for control in controls:
                            control.remove()
    finally:
        counter.remove()
        model.loops = original_loops
    return {"metadata": metadata, "rows": rows,
            "diagnostics": {"evaluation_seed": eval_seed, "fresh_task_roots": n,
                "parameter_hash_unchanged": tensor_state_hash(model) == before}}


def _ncg02(config):
    """Replay engineering weights; depth varies the post-observation delay."""
    import torch
    gym = config["gym"]
    depths, n, _updates, _ignored_seed = _bounds(config)
    root = Path(config["bpd_root"]).resolve()
    experiment = root / "mechinterp/bpd/experiments/ncg02_boundary_steering"
    spec = importlib.util.spec_from_file_location("_nocot_ncg02_pilot", experiment / "pilot.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    expected_vendor = experiment / "vendor"
    actual_model_source = Path(sys.modules[module.ComponentStateMemory.__module__].__file__).resolve()
    if not actual_model_source.is_relative_to(expected_vendor):
        raise RuntimeError("NCG02 must load the original vendored native model")
    torch.set_num_threads(int(config.get("threads", 2)))
    seeds = config.get("engineering_seeds", [962600, 962601])
    if (not seeds or len(seeds) > 2 or len(set(seeds)) != len(seeds)
            or any(s not in module.ENGINEERING for s in seeds)):
        raise ValueError("NCG02 accepts only its two excluded engineering checkpoint roots")
    manifest = json.loads((experiment / "ARTIFACT_HASHES.json").read_text())
    rows, receipts = [], []
    stream = int(config.get("eval_stream", 287001))
    for seed in seeds:
        batch = module.batch(seed, stream, n, max(depths))
        for arm in ("warmup", "A_task", "B_causal", "C_rotated"):
            rel = f"results/engineering/root_{seed}_{arm}.pt"
            checkpoint = experiment / rel
            file_hash = sha256(checkpoint.read_bytes()).hexdigest()
            if file_hash != manifest[rel]:
                raise AssertionError(f"NCG02 engineering checkpoint custody mismatch: {rel}")
            model = module.ComponentStateMemory(width=16, input_dim=8, values=6, components=16)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(payload if arm == "warmup" else payload["state_dict"])
            model.eval()
            before = tensor_state_hash(model)
            receipts.append({"arm": arm, "seed": seed, "file_sha256": file_hash,
                "tensor_state_sha256": before, "source_path": rel})
            visits = [0]

            def count(_module, _args, _output):
                visits[0] += 1

            counter = model.recurrent.register_forward_hook(count)
            try:
                with torch.inference_mode():
                    for i in range(n):
                        target = batch["y"][i].int().tolist()
                        # This defines the fixed sensory input plus the frozen future NOOP stream.
                        # A depth consumes that stream through a shorter or longer prefix.
                        prompt_hash = object_hash({"sensor_and_frozen_noop_stream": batch["x"][i].tolist()})
                        for depth in depths:
                            inputs = batch["x"][i:i+1, :2+depth]
                            visits[0] = 0
                            started = time.perf_counter()
                            prediction = (model(inputs)[0] >= 0).int().tolist()
                            latency = (time.perf_counter() - started) * 1000
                            rows.append(_row(gym=gym, domain="bpd_binary_triangle_delay", arm=arm,
                                depth=depth, seed=seed, root_id=f"{gym}:seed{seed}:stream{stream}:case{i:04d}",
                                prompt_hash=prompt_hash, prediction=prediction, target=target,
                                before=before, after=tensor_state_hash(model), visits=visits[0],
                                expected=depth+2, latency=latency,
                                visit_unit="physical_BPD_GRU_write", outer_depth=depth,
                                input_token_count=depth+2,
                                executed_input_sha256=object_hash(inputs[0].tolist())))
            finally:
                counter.remove()
    return {"metadata": {
        "gym": gym, "source_repository": "MoralityLabAI/BPD", "source_commit": BPD_PIN,
        "vendored_model_commit": module.PIN,
        "architecture": "ComponentStateMemory GRU with native trained BPD V/U factors",
        "transformer": False, "evidence_class": "engineering_only_frozen_checkpoint_memory_delay_control",
        "official_nocot_eligible": False,
        "official_nocot_exclusion": "binary task head; delay changes consumed NOOP input prefix",
        "depth_unit": "post_observation_NOOP_tokens", "observation_tokens": 2,
        "fixed_prompt_recurrence_comparison": False,
        "checkpoint_hash_kind": "canonical_tensor_state_sha256",
        "checkpoints": receipts, "parameter_count": sum(p.numel() for p in model.parameters()),
        "confirmation_cohorts_opened": False,
        "statistical_unit": "paired sensor/noise root conditional on engineering checkpoint and shared 64 semantic assignments",
        "source_files": [_file_receipt(path, root) for path in
                         (experiment / "pilot.py", actual_model_source, experiment / "ARTIFACT_HASHES.json")]},
        "rows": rows, "diagnostics": {"engineering_seeds": seeds,
            "fresh_eval_stream": stream, "evaluation_cases_per_checkpoint": n,
            "trained_during_run": False, "checkpoint_file_hashes_verified": True}}


def _slm(config):
    """Compare trace-SFT and final-only SFT under one-token final-answer probes."""
    import torch
    from mechinterp.bpd.components import PassMaskSchedule
    from mechinterp.bpd.experiments.loop_reinforcement import decoder_pilot as native

    depths, n, _updates, seed = _bounds(config)
    steps = int(config.get("slm_steps", 128))
    factor_steps = int(config.get("factor_steps", 64))
    if not 1 <= steps <= 1600 or not 1 <= factor_steps <= 128:
        raise ValueError("slm_steps must be 1..1600 and factor_steps 1..128")
    gym = config["gym"]
    bpd_root = Path(config["bpd_slm_root"]).resolve()
    looped_root = Path(config["looped_slm_root"]).resolve()
    torch.set_num_threads(int(config.get("threads", 2)))
    torch.manual_seed(seed)
    seen = set()
    train_seed = int(config.get("slm_root_seed", native.ROOT_SEED))
    train_x, train_y, train_ids = native.verified_roots(2048, seen, train_seed)
    calibration_x, _calibration_y, calibration_ids = native.verified_roots(32, seen, train_seed + 100000)
    evaluation_seed = int(config.get("eval_seed", 2870001)) + 40000
    eval_x, eval_y, eval_ids = native.verified_roots(n, seen, evaluation_seed)
    train_x, calibration_x, eval_x = map(native.pack_prompt, (train_x, calibration_x, eval_x))
    base = native.load_decoder(looped_root)
    decoder_path = Path(sys.modules[type(base).__module__].__file__).resolve()
    if not decoder_path.is_relative_to(looped_root):
        raise RuntimeError("SLM imported a decoder from a different checkout")
    models, recipes, checkpoints = {}, {}, {}
    for recipe_name, labels in (("trace_sft", train_y), ("final_only_sft", train_y[:, -1:])):
        model = copy.deepcopy(base)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
        rng = torch.Generator().manual_seed(seed + 9)
        started = time.perf_counter()
        losses = []
        for _ in range(steps):
            indices = torch.randint(len(train_x), (32,), generator=rng)
            loss = native.response_loss(model, train_x[indices], labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite SLM response-token training loss")
            losses.append(float(loss.detach()))
        model.eval()
        recipe = {"name": recipe_name, "seed": seed, "updates": steps,
            "batch_size": 32, "training_outer_depth": native.PASSES,
            "training_root_seed": train_seed, "semantic_training_roots": len(train_ids),
            "supervised_response_tokens": steps * 32 * labels.shape[1],
            "supervised_response_length": labels.shape[1],
            "loss": "causal next-token NLL on response tokens only",
            "label_rule": "three verified hops" if recipe_name == "trace_sft" else "verified third hop only",
            "initial_loss": losses[0], "final_loss": losses[-1],
            "training_seconds": time.perf_counter() - started}
        models[recipe_name] = model
        recipes[recipe_name] = recipe
        checkpoints[recipe_name] = _save_checkpoint(model, config, gym + "_" + recipe_name, seed, recipe)

    final_core = models["final_only_sft"]
    before_factor_fit = tensor_state_hash(final_core)
    bpd, trainer, fit = native.fit_bpd(final_core, train_x, calibration_x, factor_steps, seed)
    if tensor_state_hash(final_core) != before_factor_fit:
        raise AssertionError("fitting BPD factors changed the dense final-only SLM")
    bpd.eval()
    wrapper = bpd.wrappers[native.SITE]
    selected = (wrapper.V.norm(dim=0) * wrapper.U.norm(dim=1)).argsort(
        descending=True, stable=True)[:8].tolist()
    checkpoints["final_only_bpd"] = _save_checkpoint(bpd, config, gym + "_final_only_bpd", seed,
        {"source_checkpoint_sha256": before_factor_fit, "factor_steps": factor_steps,
         "site": native.SITE, "components": native.COMPONENTS,
         "selected_by": "largest fitted V-column norm times U-row norm",
         "selected_components": selected})
    arms = {
        "trace_sft_direct_final": (models["trace_sft"], models["trace_sft"]),
        "final_only_sft": (final_core, final_core),
        "final_only_bpd_reconstruction": (bpd.target_model, bpd),
        "final_only_bpd_sham": (bpd.target_model, bpd),
        "final_only_bpd_ablate": (bpd.target_model, bpd),
    }
    rows, parity_errors, sham_errors = [], [], []
    trace_reference = native.score(models["trace_sft"], eval_x, eval_y)
    trace_reference.update({"scoring_set": "same fresh engineering task roots",
        "emitted_tokens": native.PASSES, "reasoning_prefix_tokens": native.PASSES - 1,
        "included_in_nocot_rows": False})
    with torch.inference_mode():
        for arm, (executed, state_model) in arms.items():
            before = tensor_state_hash(state_model)
            visits = [0]

            def count(_module, _args, _output):
                visits[0] += 1

            hooks = [block.register_forward_hook(count) for block in executed.blocks]
            try:
                for i in range(n):
                    prompt = eval_x[i:i+1]
                    prompt_hash = object_hash({"synthetic_tokenizer": "8 node IDs + 64 edge IDs + delimiter",
                        "tokens": prompt[0].tolist(), "task_goal": "third pointer hop"})
                    target = int(eval_y[i, -1])
                    for depth in depths:
                        context = nullcontext()
                        if arm == "final_only_bpd_reconstruction":
                            schedule = PassMaskSchedule(
                                comp_mask=torch.ones(1, depth, prompt.shape[1], native.COMPONENTS),
                                delta_mask=torch.ones(1, depth, prompt.shape[1]))
                            context = bpd.masked_components({native.SITE: schedule})
                        elif arm in {"final_only_bpd_sham", "final_only_bpd_ablate"}:
                            context = bpd.intervene(native.SITE, selected, passes={native.VISIT},
                                mode="scale" if arm.endswith("sham") else "ablate", scale=1.0)
                        visits[0] = 0
                        started = time.perf_counter()
                        with context:
                            output = executed(prompt, depth_visits=depth)
                        logits = output.logits[0, -1]
                        prediction = int(logits.argmax())
                        latency = (time.perf_counter() - started) * 1000
                        if len(output.visit_outputs) != depth:
                            raise AssertionError("native SLM visit trace differs from requested recurrence")
                        after = tensor_state_hash(state_model)
                        rows.append(_row(gym=gym, domain="bpd_pointer_chase_third_hop", arm=arm,
                            depth=depth, seed=seed, root_id=f"{gym}:eval{evaluation_seed}:{eval_ids[i]}",
                            prompt_hash=prompt_hash, prediction=prediction, target=target,
                            before=before, after=after, visits=visits[0], expected=depth,
                            latency=latency, visit_unit="physical_transformer_block", outer_depth=depth,
                            emitted_answer_tokens=1, synthetic_vocabulary_size=native.VOCAB,
                            first_hop_target=int(eval_y[i, 0]),
                            first_hop_correct=prediction == int(eval_y[i, 0]),
                            learned_bpd_components_executed=arm == "final_only_bpd_reconstruction",
                            fitted_component_intervention=arm == "final_only_bpd_ablate" and depth > native.VISIT))
                        if arm in {"final_only_bpd_reconstruction", "final_only_bpd_sham"}:
                            dense = final_core(prompt, depth_visits=depth).logits[0, -1]
                            error = float((dense - logits).abs().max())
                            (parity_errors if arm.endswith("reconstruction") else sham_errors).append(error)
                            if error > 1e-5:
                                raise AssertionError(f"SLM native reconstruction/sham full-logit parity failed: {error}")
            finally:
                for hook in hooks:
                    hook.remove()
    sources = [
        bpd_root / "mechinterp/bpd/experiments/loop_reinforcement/decoder_pilot.py",
        bpd_root / "mechinterp/bpd/experiments/loop_reinforcement/native_pilot.py",
        bpd_root / "mechinterp/bpd/components.py", bpd_root / "mechinterp/bpd/trainer.py",
        decoder_path, looped_root / "research_gym/neural/schedule_executor.py"]
    metadata = {
        "gym": gym, "source_repository": "MoralityLabAI/BPD", "source_commit": SLM_BPD_PIN,
        "looped_source_commit": SLM_LOOPED_PIN,
        "architecture": "LoopedDecoderLM causal transformer with one shared physical block",
        "evidence_class": "engineering_only_native_symbolic_SLM_direct_answer",
        "official_nocot_eligible": False,
        "official_nocot_exclusion": "73-token symbolic pointer vocabulary; general-language benchmark interface absent",
        "task_goal": "third hop of a verified eight-node pointer permutation",
        "direct_answer_policy": "one first response token with the unchanged prompt",
        "trace_training_alignment": "trace SFT teaches hop1 at the first token; direct-final probe scores that token against hop3",
        "final_only_training_alignment": "distinct final-only SFT recipe teaches hop3 at the first token",
        "training_budget_comparison": "same optimizer updates and sampled roots; trace SFT supervises three times as many response tokens",
        "recipes": recipes, "checkpoints": checkpoints,
        "train_steps": steps, "train_steps_scope": "each of two independent SFT recipes",
        "total_teacher_updates": 2 * steps, "factor_train_steps": factor_steps,
        "checkpoint_hash_kind": "canonical_tensor_state_sha256",
        "parameter_count": sum(p.numel() for p in final_core.parameters()),
        "depth_unit": "shared_transformer_block_visit", "physical_visits_per_depth": 1,
        "arms": list(arms), "selected_components": selected,
        "component_intervention_pass_zero_indexed": native.VISIT,
        "ablation_mode": wrapper.ablation.mode,
        "ablation_sphere_rescale": wrapper.ablation.sphere_rescale,
        "factor_fitting_calibration_roots": len(calibration_ids),
        "full_reconstruction_residual_retained": True,
        "statistical_unit": "fresh semantic graph/query root conditional on one initialization and recipe",
        "confirmation_cohorts_opened": False,
        "source_files": [_file_receipt(path) for path in sources],
    }
    return {"metadata": metadata, "rows": rows, "diagnostics": {
        "evaluation_seed": evaluation_seed, "fresh_task_roots": n,
        "semantic_root_overlap": 0,
        "trace_enabled_reference": trace_reference,
        "native_factor_fit": fit,
        "full_logit_reconstruction_max_abs": max(parity_errors),
        "identity_sham_max_abs": max(sham_errors),
        "factor_fit_competence_gate_used_to_filter_roots": False,
        "factor_fidelity_status": ("PASS" if fit["relative_weight_residual"] <= .1
            and fit["development_reconstruction"]["final_kl"] <= .5 else "HOLD_factor_fidelity"),
        "dense_parameters_unchanged_by_factor_fit": tensor_state_hash(final_core) == before_factor_fit}}


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Execute one bounded native gym selected by ``config['gym']``."""
    gym = config.get("gym")
    if gym not in GYMS:
        raise ValueError(f"unknown BPD gym {gym!r}; expected one of {GYMS}")
    if gym == "bpd_loop_slm":
        slm_root = Path(config["bpd_slm_root"]).resolve()
        _assert_revision(slm_root, SLM_BPD_PIN)
        with _source_tree(slm_root), _decoder_tree(Path(config["looped_slm_root"]).resolve()):
            return _slm(config)
    root = Path(config["bpd_root"]).resolve()
    if not (root / "mechinterp/bpd").is_dir():
        raise FileNotFoundError("bpd_root must point to the pinned BPD checkout")
    _assert_revision(root, BPD_PIN)
    if gym == "bpd_ncg02":
        experiment = root / "mechinterp/bpd/experiments/ncg02_boundary_steering"
        with _source_tree(root, vendor=experiment / "vendor", extra=experiment):
            return _ncg02(config)
    with _source_tree(root):
        return _trm(config) if gym.startswith("bpd_trm_") else _router(config)
