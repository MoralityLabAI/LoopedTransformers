"""Fixed-budget interaction fitting corpus, disjoint from collision diagnostics."""
from collections import Counter
from copy import deepcopy
import itertools
import json
from pathlib import Path
from research_gym.scripts import notch_collision_forks_v0_1 as forks

parent,base,graph,teacher = forks.parent,forks.base,forks.graph,forks.teacher
CONFIG = Path("configs/relational_notch_interaction_training_v0_1.json")


def context(path=CONFIG):
    reg = json.loads(path.read_text())
    for key,entry in reg["components"].items():
        if teacher.base.sha(Path(entry["path"]))!=entry["sha256"]:
            raise RuntimeError("Frozen component mismatch: "+key)
    cfg,raw,tc,old,old_probs,factors,parent_receipt = parent.prepared(Path(reg["components"]["parent_config"]["path"]))
    fork_reg,fork_cfg,fork_tc,fork_corpus,fork_receipt = forks.prepared(Path(reg["components"]["collision_config"]["path"]))
    for key in ("epochs","batch_size","optimizer_updates","learning_rate","weight_decay","positive_weight","torch_threads","optimizer"):
        if reg["training"][key]!=cfg["training"][key]:
            raise RuntimeError("Matched training setting changed: "+key)
    if reg["policies"]!=cfg["policies"] or reg["seeds"]!=cfg["seeds"] or tc!=fork_tc:
        raise RuntimeError("Matched model matrix or teacher changed")
    cfg = deepcopy(cfg)
    cfg["outputs"] = reg["outputs"]
    return reg,cfg,raw,tc,old,old_probs,factors,fork_reg,fork_corpus


def shape(height,extension,direction):
    return [(r,0) for r in range(height)]+[(height-1,direction*c) for c in range(1,extension+1)]


def candidate_pool(reg, forbidden_groups):
    spec = reg["generator"]
    pool = []
    for h,a,b,d in itertools.product(spec["stem_heights"],spec["tail_extensions"],
                                      spec["tail_extensions"],spec["slot_spacings"]):
        if not max(a,b)<d<=a+b:
            continue
        shapes = [shape(h,a,1),shape(h,b,-1)]
        groups = sorted({base.digest(base.canonical_shape(s)) for s in shapes})
        if set(groups)&forbidden_groups:
            continue
        geometry = {"stem_height":h,"tail_a":a,"tail_b":b,"spacing":d}
        key = base.digest(geometry)
        turns = int(key,16)%4
        left,right = spec["left_slot"],spec["left_slot"]+d
        grid = [[spec["host_color"] if r<h else 0 for c in range(spec["width"])] for r in range(spec["height"])]
        for r,c in itertools.product(range(1,h),(left,right)):
            grid[r][c] = 0
        target = deepcopy(grid)
        for cells,source,dest in ((shapes[0],spec["source_a"],(1,right)),
                                  (shapes[1],spec["source_b"],(1,left))):
            for r,c in cells:
                sr,sc = source[0]+r,source[1]+c
                dr,dc = dest[0]+r,dest[1]+c
                if grid[sr][sc]!=0 or target[dr][dc]!=0:
                    raise RuntimeError("Selected construction overlaps")
                grid[sr][sc] = spec["piece_color"]
                target[dr][dc] = spec["placed_color"]
        pool.append({"id":f"fit-h{h}-tails{a}-{b}-gap{d}-r{turns}","split":"train",
                     **geometry,"geometry_sha256":key,"turns":turns,"shape_groups":groups,
                     "input":parent.factors.rotate(grid,turns),"target":parent.factors.rotate(target,turns),
                     "program":{"host_color":spec["host_color"],"piece_color":spec["piece_color"],
                                "placed_color":spec["placed_color"]}})
    return sorted(pool,key=lambda c:c["geometry_sha256"])


def new_case_states(case, root, reference_reg, cfg, tc):
    prob = base.problem(case["input"],case["program"],tc)
    valid,attempts = forks.all_assignments(prob,case["program"],tc,reference_reg["cartesian_assignment_budget_per_case"])
    oracle = base.Oracle(prob,reference_reg["oracle_budget_per_case"])
    fixed = forks.alias.FixedOrderReference(prob,reference_reg["fixed_order_budget_per_case"])
    remaining = tuple(root["remaining"])
    chosen = root["chosen"]
    pair = root["pairs"][0]
    states = []
    for kind,forced in (("root",None),("good_successor",pair["positive_candidate_index"]),
                         ("bad_successor",pair["negative_candidate_index"])):
        rem = remaining if forced is None else tuple(i for i in remaining if i!=chosen)
        occupied = 0 if forced is None else prob["candidates"][chosen][forced]["bits"]
        g = graph.encode(prob,rem,occupied,cfg)
        if g is None:
            raise RuntimeError("New state cannot be encoded: "+kind)
        rest = tuple(i for i in rem if i!=g.chosen)
        labels = []
        for i,j,p in g.entries:
            if i!=g.chosen:
                continue
            expected = any([i,j] in r["assignment"] and
                           (forced is None or [chosen,forced] in r["assignment"]) for r in valid)
            if (oracle.feasible(rest,occupied|p["bits"])!=expected or
                fixed.feasible(rest,occupied|p["bits"])!=expected):
                raise RuntimeError("New action reference disagreement")
            labels.append([j,int(expected)])
        if (kind=="bad_successor") == any(label for _,label in labels):
            raise RuntimeError("New state's expected feasibility changed")
        states.append({"remaining":list(rem),"occupied":occupied,"chosen":g.chosen,"labels":labels})
    coverage = parent.prior.coverage.path_coverage(prob,root["target_certificate"],states)
    if len(coverage)!=2 or not all(s["state_present_in_sampled_corpus"] for s in coverage):
        raise RuntimeError("New successful path incomplete")
    return prob,states,{"id":case["id"],"successful_path_states":len(coverage),
                       "oracle_nodes":oracle.nodes,"fixed_order_nodes":fixed.nodes,
                       "cartesian_attempts":attempts}


def legacy_slots(cfg, old, old_probs):
    rows = parent.rows_for(old,"train")
    _,_,_,_,_,receipt = parent.prior.inherited(Path(cfg["components"]["parent_config"]["path"]))
    certificates = {r["id"]:r["certificate"] for r in receipt["baselines"]}
    keys = set()
    for case in old["cases"]:
        if case["split"]!="train":
            continue
        steps = parent.prior.coverage.path_coverage(old_probs[case["id"]],certificates[case["id"]],
                                                    old["states"][case["id"]])
        if not all(s["state_present_in_sampled_corpus"] for s in steps):
            raise RuntimeError("Legacy successful path missing")
        keys.update((case["id"],tuple(s["remaining"]),s["occupied"]) for s in steps)
    retained = {i for i,(key,state) in enumerate(rows) if (key,tuple(state["remaining"]),state["occupied"]) in keys}
    if len(rows)!=190 or len(retained)!=96:
        raise RuntimeError("Legacy row/path count changed")
    retained.add(min(i for i in range(len(rows)) if i not in retained))
    return rows,sorted(retained),len(keys)


def source_hashes():
    return {"data":teacher.base.sha(Path(__file__)),
            "runner":teacher.base.sha(Path(__file__).with_name("relational_notch_interaction_training_v0_1.py"))}


def build(values):
    reg,cfg,raw,tc,old,old_probs,factors,fork_reg,fork_corpus = values
    forbidden_groups = {g for r in fork_corpus["roots"] for g in r["shape_groups"]}
    forbidden_inputs = {base.digest(c["input"]) for c in fork_corpus["cases"]+factors+
                        [c for c in old["cases"] if c["split"]!="train"]}
    pool = candidate_pool(reg,forbidden_groups)
    if len(pool)!=reg["generator"]["expected_pool"]:
        raise RuntimeError("Input-only pool count changed")
    cases = pool[:reg["generator"]["selected_cases"]]
    legacy,retained,path_count = legacy_slots(cfg,old,old_probs)
    new_states,new_probs,roots,audits,failures = {},{},[],[],[]
    for case in cases:
        try:
            if base.digest(case["input"]) in forbidden_inputs or set(case["shape_groups"])&forbidden_groups:
                raise RuntimeError("New fitting case overlaps a frozen diagnostic")
            root = forks.certify_case(case,{"reference":reg["generator"]["reference"]},cfg,tc)
            prob,states,audit = new_case_states(case,root,reg["generator"]["reference"],cfg,tc)
            roots.append(root)
            new_states[case["id"]],new_probs[case["id"]] = states,prob
            audits.append(audit)
        except (RuntimeError,ValueError) as exc:
            failures.append({"id":case["id"],"reason":str(exc)})
    replacement = [(c["id"],state) for c in cases for state in new_states.get(c["id"],[])]
    retained_set = set(retained)
    slots = [i for i in range(len(legacy)) if i not in retained_set]
    mixed = []
    next_new = iter(replacement)
    for i,(key,state) in enumerate(legacy):
        if i in retained_set:
            mixed.append({"slot":i,"case_id":key,"origin":"legacy","state":deepcopy(state)})
        else:
            row = next(next_new,None)
            if row is not None:
                mixed.append({"slot":i,"case_id":row[0],"origin":"interaction","state":row[1]})
    manifest,labels = [],Counter()
    all_probs = {**old_probs,**new_probs}
    for row in mixed:
        g,y = graph.labelled_graph(all_probs[row["case_id"]],row["state"],cfg)
        manifest.append({"slot":row["slot"],"case_id":row["case_id"],"origin":row["origin"],
                         "state_sha256":base.digest(row["state"]),"nodes":len(g.features),
                         "features_sha256":base.digest(g.features.tolist()),
                         "relations_sha256":base.digest(g.relations.tolist()),"labels_sha256":base.digest(y.tolist())})
        labels.update(map(int,y[y>=0].tolist()))
    rotations = 0
    if len(new_probs)==len(cases):
        rotations = sum(len(variants) for key,g,variants in parent.root_variants(cases,new_probs,tc,cfg))
    same_retained = all(mixed[i]["case_id"]==legacy[i][0] and mixed[i]["state"]==legacy[i][1]
                        for i in retained) if len(mixed)==190 else False
    passed = (not failures and len(mixed)==190 and len(retained)==97 and len(replacement)==93
              and len(cases)==31 and rotations==93 and same_retained and path_count==96
              and sum(a["successful_path_states"] for a in audits)==62)
    payload = {"cases":cases,"states":new_states,"rows":mixed,"roots":roots,
               "retained_slots":retained,"replaced_slots":slots}
    receipt = {"status":"passed" if passed else "failed","candidate_pool":len(pool),"new_cases":len(cases),
               "training_rows":len(mixed),"retained_legacy_rows":len(retained),"new_rows":len(replacement),
               "retained_rows_unchanged":same_retained,"legacy_path_states":path_count,
               "new_path_states":sum(a["successful_path_states"] for a in audits),
               "root_rotation_isomorphisms":rotations,"train_labels":dict(labels),
               "new_state_kinds":{"root":len(new_states),"good_successor":len(new_states),"bad_successor":len(new_states)},
               "diagnostic_input_and_shape_overlap":0 if not failures else None,
               "failures":failures,"new_case_audits":audits,
               "legacy_cases_sha256":base.digest(old["cases"]),"legacy_states_sha256":base.digest(old["states"])}
    return payload,manifest,receipt


def prepare(path=CONFIG):
    values = context(path)
    root = Path(values[0]["outputs"]["directory"])
    if any((root/name).exists() for name in ("training_corpus.json","graph_manifest.json","preparation.json")):
        raise RuntimeError("Refusing to overwrite preparation")
    corpus,manifest,receipt = build(values)
    base.write_json(root/"training_corpus.json",corpus)
    base.write_json(root/"graph_manifest.json",manifest)
    receipt.update(registration_sha256=teacher.base.sha(path),source_hashes=source_hashes(),
                   corpus_sha256=teacher.base.sha(root/"training_corpus.json"),
                   manifest_sha256=teacher.base.sha(root/"graph_manifest.json"))
    base.write_json(root/"preparation.json",receipt)
    return receipt


def prepared(path=CONFIG):
    values = context(path)
    reg,cfg,raw,tc,old,old_probs,factors,fork_reg,fork_corpus = values
    root = Path(reg["outputs"]["directory"])
    receipt = json.loads((root/"preparation.json").read_text())
    if (receipt["status"]!="passed" or receipt["registration_sha256"]!=teacher.base.sha(path)
        or receipt["source_hashes"]!=source_hashes()
        or receipt["corpus_sha256"]!=teacher.base.sha(root/"training_corpus.json")
        or receipt["manifest_sha256"]!=teacher.base.sha(root/"graph_manifest.json")
        or receipt["legacy_cases_sha256"]!=base.digest(old["cases"])
        or receipt["legacy_states_sha256"]!=base.digest(old["states"])):
        raise RuntimeError("Preparation/source/corpus gate mismatch")
    corpus = json.loads((root/"training_corpus.json").read_text())
    return (*values,corpus,receipt)

