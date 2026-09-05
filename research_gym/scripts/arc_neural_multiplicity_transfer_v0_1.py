"""Transfer frozen stateful neural transitions into relational ARC programs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import torch

from research_gym.benchmarks import verified_reasoning_rollout_v0_6 as cell
from research_gym.scripts import arc_shape_multiplicity_v0_1 as teacher

base = teacher.base
DEFAULT_CONFIG = Path("configs/arc_neural_multiplicity_transfer_v0_1.json")


def state_code(state):
    return (state.left * 2 + state.right) * 3 + state.mode


class Runtime:
    """Tables contain model symbols and exact destination routing, never teacher answers."""
    def __init__(self, table):
        if len(table) != 576 or any(type(x) is not int or not 0 <= x <= 3 for x in table):
            raise ValueError("Invalid prediction table")
        self.table = tuple(table)
        transitions, flipped = [], []
        for symbol,(state,instruction) in zip(table,cell.local_examples()):
            actual,valid = cell.apply_symbol(state,instruction,symbol)
            transitions.append(state_code(actual) if valid else -1)
            changed,valid = cell.apply_symbol(state,instruction,symbol ^ 1)
            flipped.append(state_code(changed) if valid else -1)
        self.transitions = tuple(transitions)
        self.flipped = tuple(flipped)
        self.comparison_cache = {}

    def step(self, state, op, bit=0, operand_mode=0, force=False):
        index = state * 48 + op * 6 + bit * 3 + operand_mode
        actual = (self.flipped if force else self.transitions)[index]
        if actual < 0:
            raise base.Unsupported("invalid_predicted_symbol")
        return actual

    def compare(self, left, right, force_step=None, capture=False):
        left,right = tuple(left),tuple(right)
        if len(left) != len(right) or not left or any(v not in (0,1) for v in left+right):
            raise ValueError("Expected equally sized nonempty bit vectors")
        key = (left,right)
        if force_step is None and not capture and key in self.comparison_cache:
            return self.comparison_cache[key]
        state = 6  # left=1, right=0, mode=AND.
        states = bytearray([state])
        step_index = 0
        for a,b in zip(left,right):
            saved_accumulator = state // 6
            for op,bit in ((1,b),(5,a),(7,0),(1,saved_accumulator),(3,0)):
                state = self.step(state,op,bit,force=step_index == force_step)
                states.append(state)
                step_index += 1
        result = {"prediction":state//6, "semantic_steps":step_index,
                  "state_sha256":hashlib.sha256(states).hexdigest(),
                  "prefix_states":list(states[:7]), "final_state":state}
        if capture:
            result["states"] = list(states)
        elif force_step is None:
            self.comparison_cache[key] = result
        return result

    def repeated(self, match_bits, force_step=None):
        state = 1  # left=0, right=0, mode=OR.
        states = [state]
        step_index = 0
        for bit in match_bits:
            if bit not in (0,1):
                raise ValueError("Expected predicted bit")
            for op,operand in ((1,bit),(3,0)):
                state = self.step(state,op,operand,force=step_index == force_step)
                states.append(state)
                step_index += 1
        return {"prediction":state//6, "semantic_steps":step_index, "states":states}

    def relations(self, vectors, maximum_steps):
        size = len(vectors)
        if not size or any(len(v) != len(vectors[0]) for v in vectors):
            raise ValueError("Expected nonempty, equally sized vectors")
        logical_steps = size*(size-1)*(5*len(vectors[0])+2)
        if logical_steps > maximum_steps:
            raise base.Unsupported("semantic_step_budget_exceeded")
        rows = []
        for index,vector in enumerate(vectors):
            comparisons = []
            for other,operand in enumerate(vectors):
                if other == index:
                    continue
                comparison = dict(self.compare(vector,operand))
                comparison["other_object_index"] = other
                comparisons.append(comparison)
            fold = self.repeated([c["prediction"] for c in comparisons])
            rows.append({"comparisons":comparisons, "accumulation":fold,
                         "class":"repeated" if fold["prediction"] else "unique"})
        return rows,logical_steps


class LearnedMultiplicity:
    def __init__(self, table, teacher_config, transfer_config):
        self.runtime = Runtime(table)
        self.teacher_config = teacher_config
        self.transfer_config = transfer_config
        self.feature_cache = {}

    def features(self, grid, program):
        frozen = base.freeze([grid],base.LIMITS)[0]
        key = (frozen,program["equivalence"],program["color_sensitive"])
        if key in self.feature_cache:
            if self.feature_cache[key][3] > self.transfer_config["runtime"]["maximum_semantic_steps_per_features"]:
                raise base.Unsupported("semantic_step_budget_exceeded")
            if len(self.feature_cache[key][0]) > self.transfer_config["runtime"]["maximum_objects"]:
                raise base.Unsupported("object_budget_exceeded")
            return self.feature_cache[key]
        parts = base.selected(grid,"all")
        if not parts:
            raise base.Unsupported("no_foreground_objects")
        if len(parts) > self.transfer_config["runtime"]["maximum_objects"]:
            raise base.Unsupported("object_budget_exceeded")
        signatures,vectors = [],[]
        for part in parts:
            shape = teacher.shape_signature(teacher.normalized(part.cells),program["equivalence"])
            signatures.append(shape)
            coordinates = set(shape)
            bits = tuple(int((r,c) in coordinates) for r in range(30) for c in range(30))
            if program["color_sensitive"]:
                bits += tuple((part.color >> index) & 1 for index in range(4))
            vectors.append(bits)
        relations,logical_steps = self.runtime.relations(
            vectors,self.transfer_config["runtime"]["maximum_semantic_steps_per_features"])
        result = (parts,signatures,relations,logical_steps)
        self.feature_cache[key] = result
        return result

    def draw(self, grid, program, unused_config=None, with_trace=False):
        parts,signatures,relations,logical_steps = self.features(grid,program)
        output = [list(row) for row in grid]
        trace = [] if with_trace else None
        for index,(part,shape,relation) in enumerate(zip(parts,signatures,relations)):
            label = relation["class"]
            if label not in program["mapping"]:
                raise base.Unsupported("unobserved_multiplicity_class")
            color = program["mapping"][label]
            if type(color) is not int or not 1 <= color <= 9:
                raise ValueError("Invalid target color")
            for r,c in part.cells:
                output[r][c] = color
            if with_trace:
                trace.append({"object_index":index,"cells":[list(p) for p in part.cells],
                              "shape_signature":[list(p) for p in shape],
                              "signature_color":part.color if program["color_sensitive"] else None,
                              "neural_relation":relation,"output_color":color,
                              "grid_logical_semantic_steps":logical_steps})
        return output,trace

    def fit(self, pairs, unused_config=None):
        if not pairs:
            return None,"no_training_demonstrations",0
        try:
            labels = teacher.training_labels(pairs,self.teacher_config)
        except base.Unsupported as exc:
            return None,str(exc),0
        grammar = self.teacher_config["grammar"]
        attempts = 0
        retained = []
        for equivalence in grammar["shape_equivalences"]:
            for color_sensitive in grammar["color_sensitive"]:
                if attempts >= grammar["maximum_program_attempts"]:
                    return None,"program_budget_exceeded",attempts
                attempts += 1
                program = {"equivalence":equivalence,"color_sensitive":color_sensitive,"mapping":{}}
                consistent = True
                try:
                    for pair,colors in zip(pairs,labels):
                        _,_,relations,_ = self.features(pair["input"],program)
                        for relation,color in zip(relations,colors):
                            label = relation["class"]
                            if label in program["mapping"] and program["mapping"][label] != color:
                                consistent = False
                            program["mapping"][label] = color
                except base.Unsupported:
                    consistent = False
                if set(program["mapping"]) != set(grammar["classes"]):
                    consistent = False
                if len(set(program["mapping"].values())) != 2:
                    consistent = False
                if consistent:
                    if not all(self.draw(pair["input"],program)[0] == pair["output"] for pair in pairs):
                        raise RuntimeError("Neural class map did not replay")
                    retained.append(program)
        return ({"programs":retained},None,attempts) if retained else (None,"no_consistent_program",attempts)

    def execute(self, grid, rule, unused_config=None):
        if not rule["programs"]:
            return None,"empty_version_space"
        consensus = None
        for program in rule["programs"]:
            try:
                output,_ = self.draw(grid,program)
            except base.Unsupported as exc:
                return None,str(exc)
            if consensus is None:
                consensus = output
            elif output != consensus:
                return None,"program_prediction_disagreement"
        return consensus,None

    def evaluate(self, pairs, config, baseline_synthesizer=None):
        return base.evaluate(pairs,config,baseline_synthesizer,
                             learner=self.fit,executor=self.execute,tracer=self.draw)


def synthetic(runtime, config):
    spec = config["synthetic"]
    rng = random.Random(spec["seed"])
    equalities = []
    for length in spec["equality_lengths"]:
        for case_index in range(spec["equality_cases_per_length"]):
            left = tuple(rng.randrange(2) for _ in range(length))
            right = list(left)
            if case_index >= spec["equality_cases_per_length"] // 2:
                position = rng.randrange(length)
                right[position] ^= 1
            right = tuple(right)
            measured = runtime.compare(left,right)
            expected = int(left == right)  # Separate diagnostic reference, after execution.
            equalities.append({"length":length,"case_index":case_index,"expected":expected,
                               "measured":measured,"exact":measured["prediction"] == expected,
                               "operands_sha256":hashlib.sha256(bytes(left+right)).hexdigest()})
    groups = []
    for size in spec["group_sizes"]:
        for width in spec["group_bit_widths"]:
            for case_index in range(spec["group_cases_per_size_width"]):
                vectors = [tuple(rng.randrange(2) for _ in range(width)) for _ in range(size)]
                if case_index:
                    for index in range(1,size,2):
                        vectors[index] = vectors[index-1]
                measured,steps = runtime.relations(vectors,config["runtime"]["maximum_semantic_steps_per_features"])
                expected = ["repeated" if any(vectors[i] == vectors[j] for j in range(size) if j != i)
                            else "unique" for i in range(size)]
                pair_exact = all(c["prediction"] == int(vectors[i] == vectors[c["other_object_index"]])
                                 for i,row in enumerate(measured) for c in row["comparisons"])
                groups.append({"size":size,"width":width,"case_index":case_index,
                               "expected":expected,"predicted":[r["class"] for r in measured],
                               "semantic_steps":steps,"pair_comparisons_exact":pair_exact,
                               "exact":pair_exact and expected == [r["class"] for r in measured],
                               "operands_sha256":hashlib.sha256(bytes(v for vec in vectors for v in vec)).hexdigest()})
    zeros = (0,)*900
    equality_normal = runtime.compare(zeros,zeros)
    equality_forced = runtime.compare(zeros,zeros,force_step=1)
    fold_normal = runtime.repeated([0,0,0])
    fold_forced = runtime.repeated([0,0,0],force_step=0)
    interventions = {
        "equality":{"normal":equality_normal,"forced":equality_forced,
                    "error_enters_state":equality_normal["prefix_states"][2] != equality_forced["prefix_states"][2],
                    "final_changed":equality_normal["prediction"] != equality_forced["prediction"]},
        "repeated":{"normal":fold_normal,"forced":fold_forced,
                    "error_enters_state":fold_normal["states"][1] != fold_forced["states"][1],
                    "final_changed":fold_normal["prediction"] != fold_forced["prediction"]}}
    return {"equality_cases":equalities,"group_cases":groups,"interventions":interventions,
            "equality_exactness":sum(r["exact"] for r in equalities)/len(equalities),
            "relation_exactness":sum(r["exact"] for r in groups)/len(groups)}


def check_components(config):
    for name,entry in config["components"].items():
        if base.sha(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Frozen component mismatch:"+name)


def load(config_path, policy, seed):
    config = json.loads(config_path.read_text())
    check_components(config)
    if policy not in config["policies"] or seed not in config["seeds"]:
        raise ValueError("Unregistered checkpoint")
    path = Path(config["checkpoint_directory"])/f"{policy}_seed{seed}.pt"
    checkpoint_sha = config["checkpoints"][policy][str(seed)]
    if base.sha(path) != checkpoint_sha:
        raise RuntimeError("Frozen checkpoint mismatch")
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    if (checkpoint["policy"],checkpoint["seed"]) != (policy,seed):
        raise RuntimeError("Checkpoint identity mismatch")
    if checkpoint["config_sha256"] != config["components"]["cell_config"]["sha256"]:
        raise RuntimeError("Checkpoint config mismatch")
    if checkpoint["source_sha256"] != config["components"]["cell_source"]["sha256"]:
        raise RuntimeError("Checkpoint source mismatch")
    torch.set_num_threads(config["runtime"]["cpu_threads"])
    neural_config = json.loads(Path(config["components"]["cell_config"]["path"]).read_text())
    model = cell.Cell(neural_config["model"],policy)
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    table = model.predict(cell.local_examples())
    teacher_config = json.loads(Path(config["components"]["teacher_config"]["path"]).read_text())
    module = LearnedMultiplicity(table,teacher_config,config)
    return module,{"path":str(path),"sha256":checkpoint_sha,
                   "parameters":sum(p.numel() for p in model.parameters())}


def run(config_path, policy, seed):
    config = json.loads(config_path.read_text())
    module,checkpoint = load(config_path,policy,seed)
    measured_synthetic = synthetic(module.runtime,config)
    result = base.run(config_path,evaluator=module.evaluate)
    if result["selected_tasks"] != 90:
        raise RuntimeError("Registered denominator changed")
    reference = json.loads(Path(config["components"]["teacher_result"]["path"]).read_text())
    old = {i for ids in reference["accepted_source_indices"] for i in ids}
    new = {i for ids in result["accepted_source_indices"] for i in ids}
    table = list(module.runtime.table)
    # Local reference is diagnostics only; it never changes symbols or branches.
    local_exact = sum(symbol == cell.semantic_target(state,instruction)
                      for symbol,(state,instruction) in zip(table,cell.local_examples()))/len(table)
    check_components(config)
    if base.sha(Path(checkpoint["path"])) != checkpoint["sha256"]:
        raise RuntimeError("Checkpoint changed during execution")
    result.update(policy=policy,seed=seed,checkpoint=checkpoint,source_sha256=base.sha(Path(__file__)),
                  prediction_table=table,prediction_table_sha256=hashlib.sha256(bytes(table)).hexdigest(),
                  local_exactness=local_exact,synthetic=measured_synthetic,
                  symbolic_accepted_sources=sorted(old),lost_symbolic_sources=sorted(old-new),
                  added_sources=sorted(new-old),symbolic_coverage_preserved=old <= new,
                  neural_optimizer_steps=0)
    return result


def aggregate(config_path):
    config = json.loads(config_path.read_text())
    check_components(config)
    runs = []
    hashes = {}
    for policy in config["policies"]:
        for seed in config["seeds"]:
            path = Path(config["outputs"]["directory"])/f"{policy}_seed{seed}.json"
            result = json.loads(path.read_text())
            if (result["policy"],result["seed"]) != (policy,seed):
                raise RuntimeError("Run identity mismatch")
            if result["registration_sha256"] != base.sha(config_path) or result["source_sha256"] != base.sha(Path(__file__)):
                raise RuntimeError("Run code or registration changed")
            if result["checkpoint"]["sha256"] != config["checkpoints"][policy][str(seed)]:
                raise RuntimeError("Run checkpoint mismatch")
            if result["selected_tasks"] != 90 or result["official_rows_evaluated"] or result["protected_evaluation_accessed"]:
                raise RuntimeError("Invalid evaluation boundary")
            hashes[path.name] = base.sha(path)
            runs.append(result)
    primary = [r for r in runs if r["policy"] == "typed_cell"]
    controls = [r for r in runs if r["policy"] != "typed_cell"]
    gates = {
        "typed_local_exact":all(r["local_exactness"] == 1 for r in primary),
        "typed_synthetic_equality_exact":all(r["synthetic"]["equality_exactness"] == 1 for r in primary),
        "typed_synthetic_relation_exact":all(r["synthetic"]["relation_exactness"] == 1 for r in primary),
        "typed_symbolic_coverage_preserved":all(r["symbolic_coverage_preserved"] for r in primary),
        "typed_advantage_over_best_control":
            min(r["all_omitted_demonstrations_exact_tasks"] for r in primary)
            - max(r["all_omitted_demonstrations_exact_tasks"] for r in controls)
            >= config["gates"]["minimum_typed_accepted_task_advantage_over_best_masked_control"],
        "typed_error_propagation":all(all(i["error_enters_state"] and i["final_changed"]
                                        for i in r["synthetic"]["interventions"].values()) for r in primary)}
    return {"schema":config["schema"],"status":"complete","runs":len(runs),"gates":gates,
            "decision":"frozen_cell_transfer_supported" if all(gates.values()) else "registered_transfer_gate_failed",
            "registration_sha256":base.sha(config_path),"artifacts":hashes,
            "summary":[{"policy":r["policy"],"seed":r["seed"],"local_exactness":r["local_exactness"],
                        "equality_exactness":r["synthetic"]["equality_exactness"],
                        "relation_exactness":r["synthetic"]["relation_exactness"],
                        "accepted_source_indices":r["accepted_source_indices"],
                        "peak_rss_bytes":r["resources"]["peak_rss_bytes"]} for r in runs],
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
        if args.policy not in config["policies"] or args.seed not in config["seeds"]:
            parser.error("Specify one registered policy and seed")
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
                                   "peak_rss_bytes":cell.peak_rss_bytes()}
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        if args.aggregate:
            print(json.dumps({k:v for k,v in result.items() if k not in ("artifacts","boundaries")}))
        else:
            print(json.dumps({"policy":args.policy,"seed":args.seed,
                              "equality_exactness":result["synthetic"]["equality_exactness"],
                              "relation_exactness":result["synthetic"]["relation_exactness"],
                              "accepted_source_indices":result["accepted_source_indices"],
                              "resources":result["resources"]}))


if __name__ == "__main__":
    main()
