"""Extend the fixed hybrid module set with ambiguity-aware fixed-capacity counting."""
import argparse
import json
from pathlib import Path
from research_gym.scripts import arc_hybrid_module_set_v0_1 as base
from research_gym.scripts import arc_object_count_bar_v0_2 as counting


class ModuleSet(base.ModuleSet):
    def __init__(self,table,hypotheses,marker_config,count_config):
        super().__init__(table,hypotheses,marker_config)
        self.count_config=count_config

    def fit(self,pairs):
        bundle=super().fit(pairs)
        rule,_,_=counting.fit(pairs,self.count_config)
        if rule is not None:
            bundle["counting"]=rule
        return bundle

    def predict(self,grid,bundle):
        if not bundle:
            return None,"no_fitted_module"
        outputs=[]
        old_bundle={key:value for key,value in bundle.items() if key in ("periodic","marker")}
        if old_bundle:
            output,reason=super().predict(grid,old_bundle)
            if output is None:
                return None,reason
            outputs.append(output)
        if "counting" in bundle:
            output,reason=counting.execute(grid,bundle["counting"],self.count_config)
            if output is None:
                return None,"counting_hypothesis_refused:"+str(reason)
            outputs.append(output)
        if not outputs:
            return None,"empty_hypothesis_set"
        if any(output!=outputs[0] for output in outputs[1:]):
            return None,"cross_module_prediction_disagreement"
        return outputs[0],None


def check_components(config):
    for name,entry in config["components"].items():
        if base.periodic.sha(Path(entry["path"]))!=entry["sha256"]:
            raise RuntimeError("Frozen component mismatch:"+name)


def load(config_path):
    config=json.loads(config_path.read_text())
    check_components(config)
    previous,rows,hashes=base.load(Path(config["components"]["base_config"]["path"]))
    count_config=json.loads(Path(config["components"]["count_config"]["path"]).read_text())
    module=ModuleSet(previous.table,previous.hypotheses,previous.marker_config,count_config)
    return module,rows,hashes


def run(config_path):
    config=json.loads(config_path.read_text())
    module,rows,hashes=load(config_path)
    result=base.evaluate(module,rows)
    previous=json.loads(Path(config["components"]["base_result"]["path"]).read_text())
    old={i for ids in previous["accepted_source_indices"] for i in ids}
    new={i for ids in result["accepted_source_indices"] for i in ids}
    check_components(config)
    result.update(schema=config["schema"],status="complete",
                  registration_sha256=base.periodic.sha(config_path),
                  neural_table_sha256=previous["neural_table_sha256"],inputs=hashes,
                  previous_accepted_sources=sorted(old),newly_accepted_sources=sorted(new-old),
                  lost_previous_sources=sorted(old-new),prior_coverage_preserved=old<=new,
                  official_rows_evaluated=0,protected_evaluation_accessed=False,boundaries=config["boundaries"])
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_hybrid_module_set_v0_2.json"))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    path=Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result=run(args.config)
    if args.verify:
        if json.loads(path.read_text())!=result:
            raise RuntimeError("Integrated rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":base.periodic.sha(path)}))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("results","inputs","boundaries")}))


if __name__=="__main__":
    main()
