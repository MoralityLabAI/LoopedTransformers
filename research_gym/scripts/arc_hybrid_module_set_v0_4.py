"""Conservative relational-shape extension of the frozen hybrid module set."""
import argparse
import json
from pathlib import Path

from research_gym.scripts import arc_hybrid_module_set_v0_3 as previous
from research_gym.scripts import arc_shape_multiplicity_v0_1 as multiplicity


class ModuleSet:
    def __init__(self, previous_module, multiplicity_config):
        self.previous = previous_module
        self.multiplicity_config = multiplicity_config

    def fit(self, pairs):
        bundle = self.previous.fit(pairs)
        rule, _, _ = multiplicity.fit(pairs, self.multiplicity_config)
        if rule is not None:
            bundle["multiplicity"] = rule
        return bundle

    def predict(self, grid, bundle):
        if not bundle:
            return None, "no_fitted_module"
        if set(bundle) - {"periodic", "marker", "counting", "reflection", "multiplicity"}:
            return None, "unknown_module_family"
        outputs = []
        old_bundle = {key:value for key,value in bundle.items() if key != "multiplicity"}
        if old_bundle:
            output, reason = self.previous.predict(grid, old_bundle)
            if output is None:
                return None, reason
            outputs.append(output)
        if "multiplicity" in bundle:
            output, reason = multiplicity.execute(grid, bundle["multiplicity"], self.multiplicity_config)
            if output is None:
                return None, "multiplicity_hypothesis_refused:" + str(reason)
            outputs.append(output)
        if not outputs:
            return None, "empty_hypothesis_set"
        if any(output != outputs[0] for output in outputs[1:]):
            return None, "cross_module_prediction_disagreement"
        return outputs[0], None


def check_components(config):
    for name, entry in config["components"].items():
        if multiplicity.base.sha(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Frozen component mismatch:" + name)


def load(config_path):
    config = json.loads(config_path.read_text())
    check_components(config)
    old_module, rows, hashes = previous.load(Path(config["components"]["base_config"]["path"]))
    multiplicity_config = json.loads(Path(config["components"]["multiplicity_config"]["path"]).read_text())
    return ModuleSet(old_module, multiplicity_config), rows, hashes


def run(config_path):
    config = json.loads(config_path.read_text())
    module, rows, hashes = load(config_path)
    result = previous.previous.base.evaluate(module, rows)
    if result["selected_tasks"] != 90:
        raise RuntimeError("Registered denominator changed")
    old_result = json.loads(Path(config["components"]["base_result"]["path"]).read_text())
    old = {i for ids in old_result["accepted_source_indices"] for i in ids}
    new = {i for ids in result["accepted_source_indices"] for i in ids}
    check_components(config)
    result.update(schema=config["schema"], status="complete",
                  registration_sha256=multiplicity.base.sha(config_path),
                  neural_table_sha256=old_result["neural_table_sha256"], inputs=hashes,
                  previous_accepted_sources=sorted(old), newly_accepted_sources=sorted(new-old),
                  lost_previous_sources=sorted(old-new), prior_coverage_preserved=old <= new,
                  official_rows_evaluated=0, protected_evaluation_accessed=False,
                  boundaries=config["boundaries"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/arc_hybrid_module_set_v0_4.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result = run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Integrated rerun differs")
        print(json.dumps({"status":"full_rerun_exact", "result_sha256":multiplicity.base.sha(path)}))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("results","inputs","boundaries")}))


if __name__ == "__main__":
    main()
