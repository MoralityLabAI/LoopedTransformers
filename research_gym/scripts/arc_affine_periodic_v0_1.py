"""Sparse affine-phase reconstruction with exact or frozen neural consensus."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

from research_gym.scripts import arc_neural_multiplicity_transfer_v0_1 as transfer

base = transfer.base
DEFAULT_CONFIG = Path("configs/arc_affine_periodic_v0_1.json")


class OracleConsensus:
    def __call__(self, colors):
        if not colors:
            raise ValueError("Empty phase")
        return {"accepted":all(color == colors[0] for color in colors),
                "logical_semantic_steps":22*(len(colors)-1),"implementation":"oracle"}


class NeuralConsensus:
    def __init__(self, runtime):
        self.runtime = runtime
        self.cache = {}

    def __call__(self, colors, force_step=None):
        colors = tuple(colors)
        if not colors or any(type(v) is not int or not 0 <= v <= 9 for v in colors):
            raise ValueError("Invalid phase colors")
        if force_step is None and colors in self.cache:
            return self.cache[colors]
        anchor = tuple((colors[0] >> bit) & 1 for bit in range(4))
        state = 6
        states = [state]
        comparisons = []
        step_index = 0
        for color in colors[1:]:
            operand = tuple((color >> bit) & 1 for bit in range(4))
            comparison = self.runtime.compare(anchor,operand)
            comparisons.append(comparison)
            for op,bit in ((1,comparison["prediction"]),(3,0)):
                state = self.runtime.step(state,op,bit,force=step_index == force_step)
                states.append(state)
                step_index += 1
        result = {"accepted":bool(state//6),"logical_semantic_steps":22*(len(colors)-1),
                  "implementation":"neural","comparisons":comparisons,"fold_states":states}
        if force_step is None:
            self.cache[colors] = result
        return result


class AffineRepair:
    def __init__(self, consensus, config):
        self.consensus = consensus
        self.config = config
        self.cache = {}

    def draw(self, grid, program, unused_config=None, with_trace=False):
        frozen = base.freeze([grid],base.LIMITS)[0]
        grammar = self.config["grammar"]
        mask = program["mask_color"]
        direction = tuple(program["direction"])
        if mask not in grammar["mask_colors"] or list(direction) not in grammar["directions"]:
            raise ValueError("Unregistered mask or direction")
        key = (frozen,mask,direction,grammar["maximum_period"],
               grammar["minimum_total_known_cells"],grammar["minimum_known_support_per_phase"])
        if key in self.cache:
            output,trace,steps = self.cache[key]
            if steps > grammar["maximum_logical_semantic_steps_per_inference"]:
                raise base.Unsupported("semantic_step_budget_exceeded")
            return [list(row) for row in output],trace if with_trace else None
        missing = [(r,c) for r,row in enumerate(frozen) for c,value in enumerate(row) if value == mask]
        if not missing:
            raise base.Unsupported("mask_absent")
        known = [(r,c,value) for r,row in enumerate(frozen) for c,value in enumerate(row) if value != mask]
        if len(known) < grammar["minimum_total_known_cells"]:
            raise base.Unsupported("insufficient_known_cells")
        a,b = direction
        canonical = None
        witnesses = []
        ambiguous = False
        total_steps = 0
        for period in range(1,grammar["maximum_period"]+1):
            groups = [[] for _ in range(period)]
            for r,c,value in known:
                groups[(a*r+b*c)%period].append((r,c,value))
            if any(len(group) < grammar["minimum_known_support_per_phase"] for group in groups):
                continue
            total_steps += sum(22*(len(group)-1) for group in groups)
            if total_steps > grammar["maximum_logical_semantic_steps_per_inference"]:
                raise base.Unsupported("semantic_step_budget_exceeded")
            decisions = [self.consensus([value for _,_,value in group]) for group in groups]
            if not all(d["accepted"] for d in decisions):
                continue
            output = [list(row) for row in frozen]
            writes = []
            for r,c in missing:
                phase = (a*r+b*c)%period
                color = groups[phase][0][2]
                output[r][c] = color
                writes.append({"cell":[r,c],"phase":phase,"copied_color":color})
            completed = tuple(tuple(row) for row in output)
            witnesses.append(period)
            if canonical is None:
                trace = {"mask_color":mask,"direction":list(direction),"canonical_period":period,
                         "phases":[{"phase":i,"known_cells":[list(v) for v in group],
                                    "decision":decisions[i]} for i,group in enumerate(groups)],
                         "writes":writes}
                canonical = (completed,trace)
            elif canonical[0] != completed:
                ambiguous = True
        if canonical is None:
            raise base.Unsupported("no_supported_affine_period")
        if ambiguous:
            raise base.Unsupported("period_prediction_disagreement")
        output,trace = canonical
        trace["witness_periods"] = witnesses
        trace["logical_semantic_steps"] = total_steps
        self.cache[key] = (output,[trace],total_steps)
        return [list(row) for row in output],[trace] if with_trace else None

    def fit(self, pairs, unused_config=None):
        if not pairs:
            return None,"no_training_demonstrations",0
        for pair in pairs:
            base.freeze([pair["input"],pair["output"]],base.LIMITS)
            if (len(pair["input"]),len(pair["input"][0])) != (len(pair["output"]),len(pair["output"][0])):
                return None,"shape_change_unsupported",0
        attempts = 0
        retained = []
        grammar = self.config["grammar"]
        for mask in grammar["mask_colors"]:
            for direction in grammar["directions"]:
                if attempts >= grammar["maximum_program_attempts"]:
                    return None,"program_budget_exceeded",attempts
                attempts += 1
                program = {"mask_color":mask,"direction":list(direction)}
                try:
                    exact = all(self.draw(pair["input"],program)[0] == pair["output"] for pair in pairs)
                except base.Unsupported:
                    exact = False
                if exact:
                    retained.append(program)
        return ({"programs":retained},None,attempts) if retained else (None,"no_consistent_program",attempts)

    def execute(self, grid, rule, unused_config=None):
        if not rule["programs"]:
            return None,"empty_version_space"
        output = None
        for program in rule["programs"]:
            try:
                candidate,_ = self.draw(grid,program)
            except base.Unsupported as exc:
                return None,str(exc)
            if output is None:
                output = candidate
            elif output != candidate:
                return None,"program_prediction_disagreement"
        return output,None

    def evaluate(self, pairs, config, baseline_synthesizer=None):
        return base.evaluate(pairs,config,baseline_synthesizer,
                             learner=self.fit,executor=self.execute,tracer=self.draw)


def primitive_evaluation(consensus, config):
    spec = config["primitive_evaluation"]
    correct,total = 0,0
    by_length = {}
    failures = []
    sequences = (values for length in spec["exhaustive_color_sequence_lengths"]
                 for values in itertools.product(range(10),repeat=length))
    long_cases = []
    for color in range(10):
        long_cases.append((color,)*spec["long_length"])
        long_cases.append((color,)*(spec["long_length"]-1)+((color+1)%10,))
    for values in itertools.chain(sequences,long_cases):
        prediction = consensus(values)["accepted"]
        expected = all(v == values[0] for v in values)
        exact = prediction == expected
        correct += exact
        total += 1
        row = by_length.setdefault(str(len(values)),{"correct":0,"total":0})
        row["correct"] += exact
        row["total"] += 1
        if not exact and len(failures) < 5:
            failures.append({"length":len(values),"sequence_sha256":hashlib.sha256(bytes(values)).hexdigest(),
                             "expected":expected,"predicted":prediction})
    intervention = None
    if isinstance(consensus,NeuralConsensus):
        normal = consensus((2,2,2))
        forced = consensus((2,2,2),force_step=0)
        intervention = {"normal":normal,"forced":forced,
                        "error_enters_state":normal["fold_states"][1] != forced["fold_states"][1],
                        "final_changed":normal["accepted"] != forced["accepted"]}
    return {"correct":correct,"total":total,"exactness":correct/total,
            "by_length":by_length,"first_failures":failures,"intervention":intervention}


def check_components(config):
    for name,entry in config["components"].items():
        if base.sha(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Frozen component mismatch:"+name)


def load(config_path, policy, seed):
    config = json.loads(config_path.read_text())
    check_components(config)
    if policy == "oracle":
        if seed != 0:
            raise ValueError("Unregistered oracle seed")
        consensus,metadata = OracleConsensus(),{"checkpoint":None,"table_sha256":None}
    else:
        if policy not in config["runs"]["neural_policies"] or seed not in config["runs"]["neural_seeds"]:
            raise ValueError("Unregistered checkpoint")
        learned,checkpoint = transfer.load(Path(config["components"]["transfer_config"]["path"]),policy,seed)
        consensus = NeuralConsensus(learned.runtime)
        metadata = {"checkpoint":checkpoint,"table_sha256":hashlib.sha256(bytes(learned.runtime.table)).hexdigest()}
    return AffineRepair(consensus,config),metadata


def run(config_path, policy, seed):
    config = json.loads(config_path.read_text())
    module,metadata = load(config_path,policy,seed)
    result = base.run(config_path,evaluator=module.evaluate)
    if result["selected_tasks"] != 90:
        raise RuntimeError("Registered denominator changed")
    result.update(policy=policy,seed=seed,source_sha256=base.sha(Path(__file__)),
                  primitive=primitive_evaluation(module.consensus,config),neural_optimizer_steps=0,**metadata)
    check_components(config)
    return result


def run_keys(config):
    return [("oracle",0)]+[(p,s) for p in config["runs"]["neural_policies"] for s in config["runs"]["neural_seeds"]]


def aggregate(config_path):
    config = json.loads(config_path.read_text())
    check_components(config)
    results,hashes = [],{}
    for policy,seed in run_keys(config):
        path = Path(config["outputs"]["directory"])/f"{policy}_seed{seed}.json"
        result = json.loads(path.read_text())
        if (result["policy"],result["seed"]) != (policy,seed):
            raise RuntimeError("Run identity mismatch")
        if result["registration_sha256"] != base.sha(config_path) or result["source_sha256"] != base.sha(Path(__file__)):
            raise RuntimeError("Run registration or source changed")
        if result["selected_tasks"] != 90 or result["official_rows_evaluated"] or result["protected_evaluation_accessed"]:
            raise RuntimeError("Invalid evaluation boundary")
        results.append(result)
        hashes[path.name] = base.sha(path)
    oracle = results[0]
    expected = {i for ids in oracle["accepted_source_indices"] for i in ids}
    typed = [r for r in results if r["policy"] == "typed_cell"]
    controls = [r for r in results if r["policy"] not in ("oracle","typed_cell")]
    gates = {
        "oracle_teacher_available":bool(expected),
        "typed_primitive_exact":all(r["primitive"]["exactness"] == 1 for r in typed),
        "typed_preserves_oracle":all(expected <= {i for ids in r["accepted_source_indices"] for i in ids} for r in typed),
        "typed_forced_error_propagates":all(r["primitive"]["intervention"]["error_enters_state"]
                                          and r["primitive"]["intervention"]["final_changed"] for r in typed),
        "typed_advantage_over_best_control":
            min(r["all_omitted_demonstrations_exact_tasks"] for r in typed)
            - max(r["all_omitted_demonstrations_exact_tasks"] for r in controls) >= 1}
    return {"schema":config["schema"],"status":"complete","runs":len(results),"gates":gates,
            "decision":"affine_periodic_transfer_supported" if all(gates.values()) else "registered_gate_failed",
            "registration_sha256":base.sha(config_path),"artifacts":hashes,
            "summary":[{"policy":r["policy"],"seed":r["seed"],"primitive_exactness":r["primitive"]["exactness"],
                        "accepted_source_indices":r["accepted_source_indices"],
                        "peak_rss_bytes":r["resources"]["peak_rss_bytes"]} for r in results],
            "boundaries":config["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--aggregate",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.aggregate:
        path = Path(config["outputs"]["aggregate"])
    else:
        if (args.policy,args.seed) not in run_keys(config):
            parser.error("Specify a registered policy and seed")
        path = Path(config["outputs"]["directory"])/f"{args.policy}_seed{args.seed}.json"
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    started = time.perf_counter()
    result = aggregate(args.config) if args.aggregate else run(args.config,args.policy,args.seed)
    if args.verify:
        stored = json.loads(path.read_text())
        if not args.aggregate:
            stored.pop("resources")
        if stored != result:
            raise RuntimeError("Full rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":base.sha(path)}))
    else:
        if not args.aggregate:
            result["resources"] = {"wall_seconds":time.perf_counter()-started,
                                   "peak_rss_bytes":transfer.cell.peak_rss_bytes()}
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        if args.aggregate:
            print(json.dumps({k:v for k,v in result.items() if k not in ("artifacts","boundaries")}))
        else:
            print(json.dumps({"policy":args.policy,"seed":args.seed,
                              "primitive_exactness":result["primitive"]["exactness"],
                              "accepted_source_indices":result["accepted_source_indices"],
                              "resources":result["resources"]}))


if __name__ == "__main__":
    main()
