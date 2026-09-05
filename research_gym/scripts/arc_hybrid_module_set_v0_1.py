"""A fixed hybrid module set: learned periodic decisions plus induced marker programs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import torch

from research_gym.scripts import learned_periodic_cell_v0_1 as periodic
from research_gym.scripts import arc_marker_projection_v0_1 as marker


class ModuleSet:
    def __init__(self,table,hypotheses,marker_config):
        if len(table)!=59049 or any(type(x) is not int or not 0<=x<=10 for x in table):
            raise ValueError("Invalid learned table")
        self.table=tuple(table)
        self.hypotheses=hypotheses
        self.marker_config=marker_config
        self._input_cache={}

    def periodic_predict(self,grid,mask):
        key=(tuple(tuple(row) for row in grid),mask)
        if key not in self._input_cache:
            output=periodic.execute(grid,self.table,self.hypotheses,mask)
            self._input_cache[key]=None if output is None else tuple(tuple(row) for row in output)
        cached=self._input_cache[key]
        return None if cached is None else [list(row) for row in cached]

    def fit(self,pairs):
        if not pairs:
            return {}
        bundle={}
        masks=[]
        for mask in self.hypotheses["mask_colors"]:
            if all(self.periodic_predict(pair["input"],mask)==pair["output"] for pair in pairs):
                masks.append(mask)
        if masks:
            bundle["periodic"]={"mask_colors":masks}
        rule,_,_=marker.fit(pairs,self.marker_config)
        if rule is not None:
            bundle["marker"]=rule
        return bundle

    def predict(self,grid,bundle):
        if not bundle:
            return None,"no_fitted_module"
        outputs=[]
        if "periodic" in bundle:
            for mask in bundle["periodic"]["mask_colors"]:
                output=self.periodic_predict(grid,mask)
                if output is None:
                    return None,"periodic_hypothesis_refused"
                outputs.append(output)
        if "marker" in bundle:
            output,reason=marker.execute(grid,bundle["marker"],self.marker_config)
            if output is None:
                return None,"marker_hypothesis_refused:"+str(reason)
            outputs.append(output)
        if not outputs:
            return None,"empty_hypothesis_set"
        if any(output!=outputs[0] for output in outputs[1:]):
            return None,"cross_module_prediction_disagreement"
        return outputs[0],None


def load(config_path):
    config=json.loads(config_path.read_text())
    components=config["components"]
    for name,entry in components.items():
        if periodic.sha(Path(entry["path"]))!=entry["sha256"]:
            raise RuntimeError("Frozen component mismatch:"+name)
    neural_config=json.loads(Path(components["neural_config"]["path"]).read_text())
    torch.set_num_threads(1)
    model=periodic.Cell(neural_config,config["neural_policy"])
    checkpoint=torch.load(components["neural_checkpoint"]["path"],map_location="cpu",weights_only=True)
    if checkpoint["policy"]!=config["neural_policy"] or checkpoint["seed"]!=config["neural_seed"] or checkpoint["registration_sha256"]!=components["neural_config"]["sha256"]:
        raise RuntimeError("Checkpoint identity mismatch")
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    table=periodic.prediction_table(model)
    if hashlib.sha256(bytes(table)).hexdigest()!=config["neural_table_sha256"]:
        raise RuntimeError("Checkpoint predictions differ from verified table")
    hypotheses,rows,hashes=periodic.load_context(neural_config)
    marker_config=json.loads(Path(components["marker_config"]["path"]).read_text())
    return ModuleSet(table,hypotheses,marker_config),rows,hashes


def evaluate(module,rows):
    results=[]
    for row in rows:
        pairs=row["pairs"]
        bundle=module.fit(pairs)
        full_predictions=[module.predict(pair["input"],bundle)[0] for pair in pairs]
        full_exact=bool(bundle) and all(prediction==pair["output"] for prediction,pair in zip(full_predictions,pairs))
        folds=[]
        for omitted in range(len(pairs)):
            fold_bundle=module.fit(pairs[:omitted]+pairs[omitted+1:])
            output,reason=module.predict(pairs[omitted]["input"],fold_bundle)
            folds.append({"omitted_pair_index":omitted,"bundle":fold_bundle,"prediction":output,
                          "refusal_reason":reason,"exact":output is not None and output==pairs[omitted]["output"]})
        results.append({"source_indices":row["source_indices"],"canonical_sha256":row["canonical_sha256"],
                        "bundle":bundle,"full_predictions":full_predictions,"full_fit_exact":full_exact,
                        "omitted_demo_folds":folds,
                        "all_omitted_demonstrations_exact":len(pairs)>=2 and all(f["exact"] for f in folds)})
    accepted=[r for r in results if r["full_fit_exact"] and r["all_omitted_demonstrations_exact"]]
    return {"selected_tasks":len(rows),"full_fit_exact_tasks":sum(r["full_fit_exact"] for r in results),
            "all_omitted_demonstrations_exact_tasks":len(accepted),
            "accepted_source_indices":[r["source_indices"] for r in accepted],
            "accepted_module_families":dict(Counter("+".join(sorted(r["bundle"])) for r in accepted)),
            "results":results}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_hybrid_module_set_v0_1.json"))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    output_path=Path(config["outputs"]["result"])
    if not args.verify and output_path.exists():
        raise RuntimeError("Refusing to overwrite result")
    module,rows,hashes=load(args.config)
    result=evaluate(module,rows)
    result.update(schema=config["schema"],status="complete",registration_sha256=periodic.sha(args.config),
                  neural_table_sha256=config["neural_table_sha256"],inputs=hashes,
                  official_rows_evaluated=0,protected_evaluation_accessed=False,boundaries=config["boundaries"])
    if args.verify:
        if json.loads(output_path.read_text())!=result:
            raise RuntimeError("Integrated rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":periodic.sha(output_path)}))
    else:
        output_path.parent.mkdir(parents=True,exist_ok=True)
        with output_path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("results","inputs","boundaries")}))


if __name__=="__main__":
    main()
