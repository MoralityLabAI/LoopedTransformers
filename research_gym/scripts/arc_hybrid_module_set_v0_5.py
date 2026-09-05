"""Hybrid with frozen learned periodic and learned relational semantic cells."""
import argparse
import hashlib
import json
from pathlib import Path

from research_gym.scripts import arc_hybrid_module_set_v0_1 as evaluation
from research_gym.scripts import arc_hybrid_module_set_v0_4 as previous
from research_gym.scripts import arc_neural_multiplicity_transfer_v0_1 as neural


class ModuleSet:
    def __init__(self, previous_without_multiplicity, learned_multiplicity):
        self.previous = previous_without_multiplicity
        self.learned = learned_multiplicity

    def fit(self, pairs):
        bundle = self.previous.fit(pairs)
        if "multiplicity" in bundle:
            raise RuntimeError("Symbolic multiplicity must not be present in predecessor")
        rule,_,_ = self.learned.fit(pairs)
        if rule is not None:
            bundle["multiplicity"] = rule
        return bundle

    def predict(self, grid, bundle):
        if not bundle:
            return None,"no_fitted_module"
        if set(bundle)-{"periodic","marker","counting","reflection","multiplicity"}:
            return None,"unknown_module_family"
        outputs = []
        old_bundle = {key:value for key,value in bundle.items() if key != "multiplicity"}
        if old_bundle:
            output,reason = self.previous.predict(grid,old_bundle)
            if output is None:
                return None,reason
            outputs.append(output)
        if "multiplicity" in bundle:
            output,reason = self.learned.execute(grid,bundle["multiplicity"])
            if output is None:
                return None,"neural_multiplicity_refused:"+str(reason)
            outputs.append(output)
        if not outputs:
            return None,"empty_hypothesis_set"
        if any(output != outputs[0] for output in outputs[1:]):
            return None,"cross_module_prediction_disagreement"
        return outputs[0],None


def check_components(config):
    for name,entry in config["components"].items():
        if neural.base.sha(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Frozen component mismatch:"+name)


def load(config_path):
    config = json.loads(config_path.read_text())
    check_components(config)
    aggregate = json.loads(Path(config["components"]["transfer_aggregate"]["path"]).read_text())
    if aggregate["runs"] != 9 or not all(aggregate["gates"].values()):
        raise RuntimeError("Frozen transfer gate not satisfied")
    old_module,rows,hashes = previous.load(Path(config["components"]["base_config"]["path"]))
    learned,checkpoint = neural.load(Path(config["components"]["transfer_config"]["path"]),
                                    config["neural_policy"],config["neural_seed"])
    table_sha = hashlib.sha256(bytes(learned.runtime.table)).hexdigest()
    if table_sha != config["multiplicity_prediction_table_sha256"]:
        raise RuntimeError("Learned relational predictions changed")
    # v0.4 wraps v0.3; discard its symbolic multiplicity wrapper entirely.
    module = ModuleSet(old_module.previous,learned)
    module.checkpoint = checkpoint
    return module,rows,hashes


def run(config_path):
    config = json.loads(config_path.read_text())
    module,rows,hashes = load(config_path)
    result = evaluation.evaluate(module,rows)
    if result["selected_tasks"] != 90:
        raise RuntimeError("Registered denominator changed")
    old_result = json.loads(Path(config["components"]["base_result"]["path"]).read_text())
    old = {i for ids in old_result["accepted_source_indices"] for i in ids}
    new = {i for ids in result["accepted_source_indices"] for i in ids}
    check_components(config)
    result.update(schema=config["schema"],status="complete",
                  registration_sha256=neural.base.sha(config_path),inputs=hashes,
                  neural_table_sha256=old_result["neural_table_sha256"],
                  relational_table_sha256=config["multiplicity_prediction_table_sha256"],
                  relational_checkpoint=module.checkpoint,
                  previous_accepted_sources=sorted(old),newly_accepted_sources=sorted(new-old),
                  lost_previous_sources=sorted(old-new),prior_coverage_preserved=old <= new,
                  symbolic_multiplicity_fallback=False,neural_optimizer_steps=0,
                  official_rows_evaluated=0,protected_evaluation_accessed=False,
                  boundaries=config["boundaries"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_hybrid_module_set_v0_5.json"))
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    path = Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result = run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Integrated rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":neural.base.sha(path)}))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("results","inputs","boundaries")}))


if __name__ == "__main__":
    main()
