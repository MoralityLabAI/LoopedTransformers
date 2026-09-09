"""Freeze and evaluate the preregistered cyclic broadcast experiment; never optimize."""
import argparse
import hashlib
import json
from pathlib import Path

from research_gym.scripts import arc_neural_cyclic_broadcast_v0_1 as compiler
from research_gym.scripts import arc_cyclic_broadcast_data_v0_1 as data

base = compiler.base
SOURCES = {"compiler": Path(compiler.__file__), "generator": Path(data.__file__),
           "runner": Path(__file__)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def matrix(config):
    return [(policy, seed) for policy in config["policies"] for seed in config["seeds"]]


def frozen_inputs(config_path):
    config = read_json(config_path)
    compiler.transfer.check_components(config)
    if base.sha(Path(config["prior_registration"])) != config["prior_registration_sha256"]:
        raise RuntimeError("Prior registration changed")
    prior = read_json(config["prior_registration"])
    for name in ("source", "baseline", "catalog"):
        if base.sha(Path(config["source_root"]) / prior[name]["path"]) != prior[name]["sha256"]:
            raise RuntimeError("Frozen ARC input mismatch:" + name)
    predecessor = read_json(config["components"]["closed_interaction_result"]["path"])
    expected_gates = {"arc_2454_full_and_all_folds": False, "collision_exact": True,
                      "equivariance": False, "legacy_extrapolation": False,
                      "legacy_test": True, "replay": True}
    if (predecessor["status"] != "complete" or predecessor["run_count"] != 9
            or predecessor["promotion_gates"] != expected_gates
            or predecessor["registered_loop_effect"] or predecessor["registered_relation_effect"]
            or predecessor["nominate_for_separate_compatibility_audit"]
            or predecessor["integrated"] or predecessor["environment_mastery_established"]):
        raise RuntimeError("Closed predecessor identity/gates changed")
    transfer = read_json(config["components"]["transfer_config"]["path"])
    compiler.transfer.check_components(transfer)
    receipts = []
    for policy, seed in matrix(config):
        checkpoint = Path(transfer["checkpoint_directory"]) / f"{policy}_seed{seed}.pt"
        expected = transfer["checkpoints"][policy][str(seed)]
        if base.sha(checkpoint) != expected:
            raise RuntimeError("Frozen checkpoint mismatch")
        # Inspect tensors and metadata, without predicting any symbols or outcomes.
        saved = compiler.transfer.torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ((saved["policy"], saved["seed"]) != (policy, seed)
                or saved["config_sha256"] != transfer["components"]["cell_config"]["sha256"]
                or saved["source_sha256"] != transfer["components"]["cell_source"]["sha256"]):
            raise RuntimeError("Checkpoint metadata mismatch")
        parameters = sum(value.numel() for value in saved["state_dict"].values())
        if parameters != 9796:
            raise RuntimeError("Checkpoint parameter identity changed")
        receipts.append({"policy": policy, "seed": seed, "path": str(checkpoint),
                         "sha256": expected, "parameters": parameters})
    return {"registration_sha256": base.sha(config_path),
            "source_hashes": {name: base.sha(path) for name, path in SOURCES.items()},
            "checkpoints": receipts, "closed_predecessor_gates": expected_gates}


def corpus_checks(corpus, config):
    positives, negatives = corpus["positives"], corpus["negatives"]
    counts = {
        "positive_cases": len(positives), "negative_cases": len(negatives),
        "canonical_positive_bases": len({case["canonical_base"] for case in positives}),
        "wrap_required": sum(case["wrap_required"] for case in positives),
        "no_wrap": sum(not case["wrap_required"] for case in positives),
        "equality_cases": len(corpus["references"]["equalities"]),
        "phase_cases": len(corpus["references"]["phases"]),
        "distinct_positive_inputs": len({digest(case["input"]) for case in positives}),
        "distinct_negative_inputs": len({digest(case["input"]) for case in negatives})}
    expected = {"positive_cases": 640, "negative_cases": 112, "canonical_positive_bases": 80,
                "wrap_required": 352, "no_wrap": 288, "equality_cases": 1024, "phase_cases": 464}
    failures = [f"count:{key}" for key, value in expected.items() if counts[key] != value]
    programs = data.ExactTeacher(config).programs()
    for case in positives:
        canonical = compiler.parse(case["input"], case["program"])
        target = compiler.orient(case["output"], case["program"]["orientation"])
        # Independent audit of the stored direct-address target and phase budget.
        width = len(canonical[0])
        valid = target[:2] == canonical[:2]
        for index, row in enumerate(target[2:]):
            valid = valid and row == [canonical[0][index % width]] * width
        valid = valid and 25 * (len(canonical) - 3) <= 675
        if not valid:
            failures.append("positive_reference:" + case["case_id"])
    for case in negatives:
        for program in programs:
            try:
                compiler.parse(case["input"], program)
            except compiler.Refusal:
                continue
            failures.append("negative_structure:" + case["case_id"] + ":" + str(program))
    if corpus["references"]["equalities"] != [
            {"left": a, "right": b, "expected": int(a == b)} for a in range(32) for b in range(32)]:
        failures.append("equality_references")
    if corpus["references"]["phases"] != [
            {"width": w, "phase": p, "expected": (p + 1) % w}
            for w in range(2, 31) for p in range(w)]:
        failures.append("phase_references")
    return counts, failures


def prepare(config_path):
    config = read_json(config_path)
    directory = Path(config["outputs"]["directory"])
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError("Refusing to regenerate or overwrite preparation")
    identity = frozen_inputs(config_path)
    corpus = data.generate(config)
    counts, failures = corpus_checks(corpus, config)
    write_json(directory / "corpus.json", corpus)
    manifest = {**identity, "schema": "arc-cyclic-broadcast-preparation-v0.1",
                "status": "failed" if failures else "prepared",
                "corpus_sha256": base.sha(directory / "corpus.json"), "counts": counts,
                "reference_sha256": digest(corpus["references"]),
                "fixtures_sha256": digest(corpus["fixtures"]), "failures": failures,
                "trained_checkpoints_scored": 0, "neural_optimizer_steps": 0,
                "official_rows_evaluated": 0, "protected_evaluation_accessed": False}
    write_json(directory / "manifest.json", manifest)
    if failures:
        raise RuntimeError("Preparation failed; corpus and failures preserved")
    return manifest


def verified_preparation(config_path):
    config = read_json(config_path)
    directory = Path(config["outputs"]["directory"])
    manifest = read_json(directory / "manifest.json")
    if manifest["status"] != "prepared" or manifest["failures"]:
        raise RuntimeError("Preparation is not successful")
    identity = frozen_inputs(config_path)
    if any(manifest[key] != value for key, value in identity.items()):
        raise RuntimeError("Prepared identity changed")
    if base.sha(directory / "corpus.json") != manifest["corpus_sha256"]:
        raise RuntimeError("Prepared corpus changed")
    corpus = read_json(directory / "corpus.json")
    counts, failures = corpus_checks(corpus, config)
    if (failures or counts != manifest["counts"]
            or digest(corpus["references"]) != manifest["reference_sha256"]
            or digest(corpus["fixtures"]) != manifest["fixtures_sha256"]):
        raise RuntimeError("Prepared reference/count audit failed")
    return config, corpus, manifest


def rendered(module, grid, program, force_advance=None):
    try:
        keywords = {"with_trace": True}
        if force_advance is not None:
            keywords["force_advance"] = force_advance
        output, trace = module.draw(grid, program, **keywords)
        return {"prediction": output, "reason": None, "trace": trace}
    except compiler.Refusal as exc:
        return {"prediction": None, "reason": str(exc), "trace": exc.trace}


def probes(module, fixtures, neural):
    ambiguity = {}
    for name in ("extent", "orientation"):
        fixture = fixtures[name]
        rule, reason, attempts = module.fit(fixture["pairs"])
        output, error, traces = module.predict_trace(fixture["query"], rule)
        retained = rule["programs"] if rule else []
        retained_expected = ({"fill_available", "two_cycles_only"} <=
                             {p["extent_mode"] for p in retained} if name == "extent" else
                             {0, 4} <= {p["orientation"] for p in retained})
        ambiguity[name] = {
            "rule": rule, "fit_reason": reason, "attempts": attempts, "prediction": output,
            "reason": error, "traces": traces, "retained_expected": retained_expected,
            "passed": bool(rule) and retained_expected and output is None
                      and error == fixture["expected_refusal"]}
    interventions = {}
    if neural:
        fixture = fixtures["intervention"]
        normal = rendered(module, fixture["input"], fixture["program"])
        early = rendered(module, fixture["input"], fixture["program"], 0)
        boundary = rendered(module, fixture["input"], fixture["program"], 2)
        nt, et, bt = (result["trace"] or {} for result in (normal, early, boundary))
        ne, ee, be = (trace.get("advances", []) for trace in (nt, et, bt))
        early_pass = (
            normal["prediction"] is not None and early["prediction"] is not None
            and len(ne) >= 2 and len(ee) >= 2
            and nt["phase_trajectory"] == fixture["normal_phases"]
            and ee[0].get("next_phase") == 0 and ne[0].get("next_phase") == 1
            and ee[1]["phase"] == 0 and ee[1]["left_integer"] == 1
            and ne[1]["left_integer"] == 2
            and normal["prediction"] != early["prediction"])
        boundary_pass = (boundary["prediction"] is None and boundary["reason"] == "phase_out_of_bounds"
                         and len(be) == 3 and be[-1].get("phase") == 2
                         and be[-1].get("next_phase") == 3
                         and bt["phase_trajectory"] == [0, 1, 2])
        interventions = {"normal": normal, "early": early, "boundary": boundary,
                         "early_passed": bool(early_pass), "boundary_passed": bool(boundary_pass)}
    return {"ambiguity": ambiguity, "interventions": interventions}


def local_cases(module, corpus):
    equalities, phases = [], []
    for case in corpus["references"]["equalities"]:
        try:
            measured = dict(module.runtime.compare(compiler.bits(case["left"]),
                                                   compiler.bits(case["right"])))
            reason = None
        except base.Unsupported as exc:
            measured, reason = None, str(exc)
        equalities.append({**case, "measured": measured, "reason": reason,
                           "exact": measured is not None and measured["prediction"] == case["expected"]})
    for case in corpus["references"]["phases"]:
        try:
            measured = module.advance(case["phase"], case["width"])
            reason = None
        except compiler.Refusal as exc:
            measured, reason = exc.trace, str(exc)
        phases.append({**case, "measured": measured, "reason": reason,
                       "exact": reason is None and measured["next_phase"] == case["expected"]})
    return {"equalities": equalities, "phases": phases}


def score(config_path, module, corpus, neural):
    local = local_cases(module, corpus) if neural else None
    positives = []
    for case in corpus["positives"]:
        result = rendered(module, case["input"], case["program"])
        # Target accessed for scoring after execution only.
        positives.append({"case_id": case["case_id"], "wrap_required": case["wrap_required"],
                          **result, "exact": result["prediction"] == case["output"]})
    negatives = []
    for case in corpus["negatives"]:
        outcomes = [rendered(module, case["input"], program) for program in module.programs()]
        negatives.append({"case_id": case["case_id"], "outcomes": outcomes,
                          "exact": all(row["prediction"] is None and row["reason"] is not None
                                       for row in outcomes)})
    probe_results = probes(module, corpus["fixtures"], neural)
    def evaluator(pairs, config, baseline_synthesizer=None):
        result = module.evaluate(pairs, config, baseline_synthesizer)
        for fold in result["omitted_demo_folds"]:
            prediction, reason, traces = module.predict_trace(
                pairs[fold["omitted_pair_index"]]["input"], fold["rule"])
            if fold["rule"] and (prediction != fold["prediction"]
                                 or reason != fold["inference_refusal_reason"]):
                raise RuntimeError("Omitted-fold trace replay differs")
            fold["execution_traces"] = traces
        return result
    arc = base.run(config_path, evaluator=evaluator)
    if arc["selected_tasks"] != 90 or arc["official_rows_evaluated"] or arc["protected_evaluation_accessed"]:
        raise RuntimeError("ARC evaluation boundary changed")
    result = {"positives": positives, "negatives": negatives, "probes": probe_results, "arc": arc}
    if neural:
        result["local"] = local
    result["summary"] = {
        "positive_exact": sum(row["exact"] for row in positives), "positive_cases": len(positives),
        "wrap_required_exact": sum(row["exact"] for row in positives if row["wrap_required"]),
        "wrap_required_cases": sum(row["wrap_required"] for row in positives),
        "no_wrap_exact": sum(row["exact"] for row in positives if not row["wrap_required"]),
        "negative_exact": sum(row["exact"] for row in negatives), "negative_cases": len(negatives),
        "arc_accepted_sources": sorted(i for ids in arc["accepted_source_indices"] for i in ids),
        "ambiguities_passed": all(row["passed"] for row in probe_results["ambiguity"].values())}
    if neural:
        result["summary"].update(
            equality_exact=sum(row["exact"] for row in result["local"]["equalities"]),
            phase_exact=sum(row["exact"] for row in result["local"]["phases"]),
            interventions_passed=all(probe_results["interventions"][key]
                                     for key in ("early_passed", "boundary_passed")))
    return result


def teacher(config_path):
    config, corpus, manifest = verified_preparation(config_path)
    result = {"schema": "arc-cyclic-broadcast-teacher-v0.1",
              "manifest_sha256": base.sha(Path(config["outputs"]["directory"]) / "manifest.json"),
              "registration_sha256": manifest["registration_sha256"],
              **score(config_path, data.ExactTeacher(config), corpus, False)}
    verified_preparation(config_path)
    return result


def checkpoint_run(config_path, policy, seed):
    config, corpus, manifest = verified_preparation(config_path)
    if (policy, seed) not in matrix(config):
        raise ValueError("Unregistered checkpoint")
    learned, checkpoint = compiler.transfer.load(
        Path(config["components"]["transfer_config"]["path"]), policy, seed)
    expected = next(row for row in manifest["checkpoints"] if (row["policy"], row["seed"]) == (policy, seed))
    if checkpoint != {key: expected[key] for key in ("path", "sha256", "parameters")}:
        raise RuntimeError("Loaded checkpoint identity differs")
    module = compiler.LearnedCyclicBroadcast(learned.runtime, config)
    table = list(module.runtime.table)
    result = {"schema": "arc-cyclic-broadcast-run-v0.1", "policy": policy, "seed": seed,
              "checkpoint": checkpoint, "prediction_table": table,
              "prediction_table_sha256": hashlib.sha256(bytes(table)).hexdigest(),
              "manifest_sha256": base.sha(Path(config["outputs"]["directory"]) / "manifest.json"),
              "registration_sha256": manifest["registration_sha256"],
              "neural_optimizer_steps": 0, **score(config_path, module, corpus, True)}
    verified_preparation(config_path)
    return result


def aggregate(config_path):
    config, corpus, manifest = verified_preparation(config_path)
    directory = Path(config["outputs"]["directory"])
    reference = read_json(directory / "teacher.json")
    runs, hashes = [], {}
    for policy, seed in matrix(config):
        path = directory / f"{policy}_seed{seed}.json"
        replay_path = directory / f"{policy}_seed{seed}_replay.json"
        result, replay = read_json(path), read_json(replay_path)
        if ((result["policy"], result["seed"]) != (policy, seed)
                or result["manifest_sha256"] != base.sha(directory / "manifest.json")
                or result["registration_sha256"] != manifest["registration_sha256"]
                or result["neural_optimizer_steps"] != 0):
            raise RuntimeError("Saved run identity changed")
        if (replay["status"] != "fresh_checkpoint_replay_exact"
                or replay["result_sha256"] != base.sha(path)
                or replay["prediction_table_sha256"] != result["prediction_table_sha256"]):
            raise RuntimeError("Saved replay changed")
        if result["arc"]["selected_tasks"] != 90:
            raise RuntimeError("Saved denominator changed")
        runs.append(result)
        hashes[path.name] = base.sha(path)
        hashes[replay_path.name] = base.sha(replay_path)
    primary = [r["summary"] for r in runs if r["policy"] == "typed_cell"]
    controls = [r["summary"] for r in runs if r["policy"] != "typed_cell"]
    old = read_json(config["components"]["hybrid_result"]["path"])
    old_sources = {i for ids in old["accepted_source_indices"] for i in ids}
    advantage = min(r["wrap_required_exact"] / 352 for r in primary) - max(
        r["wrap_required_exact"] / 352 for r in controls)
    gates = {
        "each_typed_equality_exact": all(r["equality_exact"] == 1024 for r in primary),
        "each_typed_phase_exact": all(r["phase_exact"] == 464 for r in primary),
        "each_typed_positive_grid_exact": all(r["positive_exact"] == 640 for r in primary),
        "each_typed_structural_negative_refusal": all(r["negative_exact"] == 112 for r in primary),
        "each_typed_preserves_both_ambiguities": all(r["ambiguities_passed"] for r in primary),
        "each_typed_forced_error_changes_actual_state_and_output_or_refusal":
            all(r["interventions_passed"] for r in primary),
        "each_typed_matches_exact_teacher_arc_sources":
            all(r["arc_accepted_sources"] == reference["summary"]["arc_accepted_sources"] for r in primary),
        "each_typed_adds_source2457_beyond_frozen_hybrid":
            2457 not in old_sources and all(2457 in r["arc_accepted_sources"] for r in primary),
        "minimum_typed_wrap_required_grid_advantage_over_best_masked_control":
            advantage >= config["gates"]["minimum_typed_wrap_required_grid_advantage_over_best_masked_control"],
        "all_checkpoint_replays_exact": True}
    if set(gates) != set(config["gates"]):
        raise RuntimeError("Promotion gate inventory changed")
    return {"schema": "arc-cyclic-broadcast-matched-v0.1", "status": "complete",
            "registration_sha256": manifest["registration_sha256"],
            "manifest_sha256": base.sha(directory / "manifest.json"),
            "teacher_sha256": base.sha(directory / "teacher.json"),
            "run_count": len(runs), "artifact_hashes": hashes,
            "runs": [{"policy": r["policy"], "seed": r["seed"], **r["summary"]} for r in runs],
            "teacher_summary": reference["summary"], "gates": gates,
            "wrap_required_advantage": advantage,
            "nominate_for_separate_compatibility_audit": all(gates.values()),
            "integrated": False, "environment_mastery_established": False,
            "official_rows_evaluated": 0, "protected_evaluation_accessed": False,
            "neural_optimizer_steps": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "verify-prepare", "teacher", "run",
                                          "verify-run", "aggregate", "verify-aggregate"))
    parser.add_argument("--config", type=Path, default=compiler.DEFAULT_CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    directory = Path(config["outputs"]["directory"])
    if args.action == "prepare":
        result = prepare(args.config)
        print(json.dumps({"status": result["status"], "counts": result["counts"]}))
        return
    if args.action == "verify-prepare":
        _, _, result = verified_preparation(args.config)
        print(json.dumps({"status": "preparation_reverified", "counts": result["counts"]}))
        return
    if args.action == "teacher":
        path = directory / "teacher.json"
        if path.exists():
            raise RuntimeError("Refusing to rerun/overwrite exact teacher")
        result = teacher(args.config)
        write_json(path, result)
    elif args.action in ("run", "verify-run"):
        if (args.policy, args.seed) not in matrix(config):
            raise ValueError("Unregistered checkpoint")
        index = matrix(config).index((args.policy, args.seed))
        if not (directory / "teacher.json").exists():
            raise RuntimeError("Exact teacher must run first")
        for previous_policy, previous_seed in matrix(config)[:index]:
            if not (directory / f"{previous_policy}_seed{previous_seed}_replay.json").exists():
                raise RuntimeError("Registered run order/replay incomplete")
        path = directory / f"{args.policy}_seed{args.seed}.json"
        replay_path = directory / f"{args.policy}_seed{args.seed}_replay.json"
        if args.action == "run":
            if path.exists() or replay_path.exists():
                raise RuntimeError("Refusing to overwrite saved run")
            result = checkpoint_run(args.config, args.policy, args.seed)
            write_json(path, result)
        else:
            if replay_path.exists():
                raise RuntimeError("Refusing to overwrite saved replay")
            saved = read_json(path)
            result = checkpoint_run(args.config, args.policy, args.seed)
            if result != saved:
                raise RuntimeError("Fresh checkpoint replay differs; saved run preserved")
            write_json(replay_path, {"status": "fresh_checkpoint_replay_exact",
                                    "result_sha256": base.sha(path),
                                    "prediction_table_sha256": result["prediction_table_sha256"]})
    else:
        path = directory / "matched_result.json"
        if args.action == "aggregate" and path.exists():
            raise RuntimeError("Refusing to overwrite aggregate")
        result = aggregate(args.config)
        if args.action == "verify-aggregate":
            if read_json(path) != result:
                raise RuntimeError("Aggregate replay differs")
        else:
            write_json(path, result)
    print(json.dumps({"action": args.action, "sha256": base.sha(path),
                      "summary": result.get("summary", result.get("gates", {}))}))


if __name__ == "__main__":
    main()
