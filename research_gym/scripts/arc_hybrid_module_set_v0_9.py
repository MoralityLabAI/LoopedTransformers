"""Preregistered cyclic extension sharing the inherited learned relational runtime."""
import argparse
import hashlib
import json
from pathlib import Path

from research_gym.scripts import arc_hybrid_module_set_v0_8 as previous
from research_gym.scripts import arc_neural_cyclic_broadcast_v0_1 as cyclic
from research_gym.scripts import evaluate_arc_cyclic_broadcast_v0_1 as audit

DEFAULT_CONFIG = Path("configs/arc_hybrid_module_set_v0_9.json")
OLD_FAMILIES = {"periodic", "marker", "counting", "reflection", "multiplicity",
                "affine", "marker_axis", "notch_packing"}
REPLAY_GATE = "full_integrated_checkpoint_replay_exact"


class ModuleSet:
    def __init__(self, old_module, cyclic_module):
        self.previous = old_module
        self.cyclic = cyclic_module

    def fit(self, pairs):
        bundle = dict(self.previous.fit(pairs))
        rule, _, _ = self.cyclic.fit(pairs)
        if rule is not None:
            bundle["cyclic_broadcast"] = rule
        return bundle

    def predict(self, grid, bundle):
        if not bundle:
            return None, "no_fitted_module"
        if set(bundle) - (OLD_FAMILIES | {"cyclic_broadcast"}):
            return None, "unknown_module_family"
        outputs = []
        old_bundle = {key: value for key, value in bundle.items() if key != "cyclic_broadcast"}
        if old_bundle:
            output, reason = self.previous.predict(grid, old_bundle)
            if output is None:
                return None, reason
            outputs.append(output)
        if "cyclic_broadcast" in bundle:
            output, reason = self.cyclic.execute(grid, bundle["cyclic_broadcast"])
            if output is None:
                return None, "cyclic_broadcast_refused:" + str(reason)
            outputs.append(output)
        if not outputs:
            return None, "empty_hypothesis_set"
        if any(output != outputs[0] for output in outputs[1:]):
            return None, "cross_module_prediction_disagreement"
        return outputs[0], None


def check_components(config):
    previous.check_components(config)
    nomination = audit.read_json(config["components"]["operator_result"]["path"])
    if (nomination["run_count"] != 9 or not all(nomination["gates"].values())
            or not nomination["nominate_for_separate_compatibility_audit"]
            or nomination["integrated"] or nomination["environment_mastery_established"]):
        raise RuntimeError("Frozen cyclic nomination not satisfied")
    manifest = audit.read_json(config["components"]["operator_manifest"]["path"])
    if manifest["status"] != "prepared" or manifest["failures"]:
        raise RuntimeError("Frozen cyclic preparation not satisfied")
    # All three prepared cyclic source files remain immutable, not just its compiler.
    for name, path in audit.SOURCES.items():
        if cyclic.base.sha(path) != manifest["source_hashes"][name]:
            raise RuntimeError("Frozen cyclic source changed:" + name)


def identity(module):
    inherited = module.previous
    relational = inherited.previous.previous.previous
    affine = inherited.previous.previous.affine
    periodic = relational.previous.previous
    return {
        "neural_table_sha256": hashlib.sha256(bytes(periodic.table)).hexdigest(),
        "relational_table_sha256": hashlib.sha256(bytes(relational.learned.runtime.table)).hexdigest(),
        "cyclic_table_sha256": hashlib.sha256(bytes(module.cyclic.runtime.table)).hexdigest(),
        "relational_checkpoint": relational.checkpoint,
        "affine_shares_relational_runtime": affine.consensus.runtime is relational.learned.runtime,
        "cyclic_shares_relational_runtime": module.cyclic.runtime is relational.learned.runtime}


def load(config_path):
    config = audit.read_json(config_path)
    check_components(config)
    old, rows, hashes = previous.load(Path(config["components"]["base_config"]["path"]))
    shared = old.previous.previous.previous.learned.runtime
    operator_config = audit.read_json(config["components"]["operator_config"]["path"])
    module = ModuleSet(old, cyclic.LearnedCyclicBroadcast(shared, operator_config))
    actual = identity(module)
    old_result = audit.read_json(config["components"]["base_result"]["path"])
    chosen = audit.read_json(config["components"]["operator_typed307"]["path"])
    if (actual["neural_table_sha256"] != old_result["neural_table_sha256"]
            or actual["relational_table_sha256"] != old_result["relational_table_sha256"]
            or actual["cyclic_table_sha256"] != chosen["prediction_table_sha256"]
            or actual["relational_checkpoint"] != chosen["checkpoint"]
            or actual["relational_checkpoint"] != old_result["relational_checkpoint"]
            or not actual["affine_shares_relational_runtime"]
            or not actual["cyclic_shares_relational_runtime"]):
        raise RuntimeError("Actual inherited table/checkpoint/runtime identity changed")
    return module, rows, hashes


def preparation(config_path):
    config = audit.read_json(config_path)
    check_components(config)
    return {"schema": "arc-hybrid-v0.9-preparation", "status": "prepared",
            "registration_sha256": cyclic.base.sha(config_path),
            "integration_source_sha256": cyclic.base.sha(Path(__file__)),
            "components": config["components"], "integrated_results_produced": 0}


def verify_preparation(config_path):
    config = audit.read_json(config_path)
    manifest = audit.read_json(config["outputs"]["manifest"])
    if manifest != preparation(config_path):
        raise RuntimeError("Integration preparation identity changed")
    return config


def compatibility_probes(module, config):
    corpus = audit.read_json(config["components"]["operator_corpus"]["path"])
    fixtures = corpus["fixtures"]
    operator = audit.probes(module.cyclic, fixtures, True)
    joint = {}
    for name in ("extent", "orientation"):
        fixture = fixtures[name]
        bundle = module.fit(fixture["pairs"])
        output, reason = module.predict(fixture["query"], bundle)
        cyclic_rule = bundle.get("cyclic_broadcast")
        retained = cyclic_rule["programs"] if cyclic_rule else []
        expected_retained = ({"fill_available", "two_cycles_only"} <=
                             {p["extent_mode"] for p in retained} if name == "extent" else
                             {0, 4} <= {p["orientation"] for p in retained})
        joint[name] = {"bundle": bundle, "prediction": output, "reason": reason,
                       "retained_expected": expected_retained,
                       "passed": bool(cyclic_rule) and expected_retained and output is None
                                 and reason is not None and operator["ambiguity"][name]["passed"]}
    return {"operator": operator, "joint": joint}


def inherited_bundles_unchanged(new_records, old_records):
    if len(new_records) != len(old_records):
        return False
    def project(bundle):
        return {key: value for key, value in bundle.items() if key != "cyclic_broadcast"}
    for new, old in zip(new_records, old_records):
        if (new["source_indices"] != old["source_indices"]
                or new["canonical_sha256"] != old["canonical_sha256"]
                or project(new["bundle"]) != old["bundle"]
                or len(new["omitted_demo_folds"]) != len(old["omitted_demo_folds"])):
            return False
        for new_fold, old_fold in zip(new["omitted_demo_folds"], old["omitted_demo_folds"]):
            if (new_fold["omitted_pair_index"] != old_fold["omitted_pair_index"]
                    or project(new_fold["bundle"]) != old_fold["bundle"]):
                return False
    return True


def run(config_path):
    config = verify_preparation(config_path)
    module, rows, hashes = load(config_path)
    before = identity(module)
    old = audit.read_json(config["components"]["base_result"]["path"])
    old_replay = previous.evaluation.evaluate(module.previous, rows)
    result = previous.evaluation.evaluate(module, rows)
    if result["selected_tasks"] != 90 or old_replay["selected_tasks"] != 90:
        raise RuntimeError("Registered denominator changed")
    probes = compatibility_probes(module, config)
    after = identity(module)
    old_sources = {i for ids in old["accepted_source_indices"] for i in ids}
    new_sources = {i for ids in result["accepted_source_indices"] for i in ids}
    chosen = audit.read_json(config["components"]["operator_typed307"]["path"])
    gates = {
        "all_nine_prior_accepts_preserved": old_sources == set(config["old_accepted_sources"])
                                           and old_sources <= new_sources,
        "source2457_newly_accepted": 2457 in new_sources - old_sources,
        "inherited_records_replay_exact": old_replay["results"] == old["results"],
        "all_inherited_bundle_entries_unchanged": inherited_bundles_unchanged(result["results"], old["results"]),
        "both_actual_neural_tables_preserved": before == after
            and after["neural_table_sha256"] == old["neural_table_sha256"]
            and after["relational_table_sha256"] == old["relational_table_sha256"],
        "cyclic_shares_existing_relational_runtime": after["cyclic_shares_relational_runtime"]
                                                     and after["affine_shares_relational_runtime"],
        "cyclic_matches_frozen_typed307_table_and_checkpoint":
            after["cyclic_table_sha256"] == chosen["prediction_table_sha256"]
            and after["relational_checkpoint"] == chosen["checkpoint"],
        "both_joint_ambiguity_probes_refuse_with_hypotheses_retained":
            all(row["passed"] for row in probes["joint"].values()),
        "shared_runtime_forced_error_probes_pass":
            probes["operator"]["interventions"]["early_passed"]
            and probes["operator"]["interventions"]["boundary_passed"]}
    if set(gates) != set(config["gates"]) - {REPLAY_GATE}:
        raise RuntimeError("Registered gate inventory changed")
    verify_preparation(config_path)
    result.update(
        schema=config["schema"], status="evaluation_complete_replay_receipt_required",
        registration_sha256=cyclic.base.sha(config_path),
        integration_source_sha256=cyclic.base.sha(Path(__file__)),
        manifest_sha256=cyclic.base.sha(Path(config["outputs"]["manifest"])),
        inputs=hashes, actual_identity=after, execution_gates=gates, compatibility_probes=probes,
        inherited_records_sha256=audit.digest(old_replay["results"]),
        frozen_inherited_records_sha256=audit.digest(old["results"]),
        previous_accepted_sources=sorted(old_sources), newly_accepted_sources=sorted(new_sources - old_sources),
        lost_previous_sources=sorted(old_sources - new_sources), prior_coverage_preserved=old_sources <= new_sources,
        neural_optimizer_steps=0, official_rows_evaluated=0, protected_evaluation_accessed=False,
        environment_mastery_established=False, boundaries=config["boundaries"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = audit.read_json(args.config)
    if args.action == "prepare":
        path = Path(config["outputs"]["manifest"])
        if path.exists():
            raise RuntimeError("Refusing to overwrite preparation")
        audit.write_json(path, preparation(args.config))
        print(json.dumps({"status": "prepared", "sha256": cyclic.base.sha(path)}))
        return
    path = Path(config["outputs"]["result"])
    replay_path = Path(config["outputs"]["replay"])
    if args.action == "run" and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    if args.action == "verify" and replay_path.exists():
        raise RuntimeError("Refusing to overwrite replay")
    expected = audit.read_json(path) if args.action == "verify" else None
    result = run(args.config)
    if args.action == "run":
        audit.write_json(path, result)
        print(json.dumps({"status": result["status"], "accepted": result["accepted_source_indices"],
                          "execution_gates": result["execution_gates"]}))
    else:
        exact = expected == result
        gates = {**expected["execution_gates"], REPLAY_GATE: exact}
        receipt = {"status": "full_integrated_checkpoint_replay_exact" if exact else "replay_failed",
                   "result_sha256": cyclic.base.sha(path), "gates": gates,
                   "verified_v0_9_candidate": all(gates.values()),
                   "environment_mastery_established": False,
                   "official_rows_evaluated": 0, "protected_evaluation_accessed": False}
        audit.write_json(replay_path, receipt)
        if not exact:
            raise RuntimeError("Integrated replay differs; failure receipt preserved")
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
