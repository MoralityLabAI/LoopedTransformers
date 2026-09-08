"""Post-hoc description of successful-path coverage; never changes training or gates."""
import argparse
from collections import Counter
import json
from pathlib import Path
from research_gym.scripts import learned_notch_controller_v0_1 as cell


def path_coverage(prob, certificate, sampled):
    remaining = tuple(range(len(prob["pieces"])))
    occupied = 0
    known = {(tuple(state["remaining"]),state["occupied"]) for state in sampled}
    assigned = {p["piece_id"]:p for p in certificate}
    steps = []
    while remaining:
        legal,chosen = cell.legal_state(prob,remaining,occupied)
        if chosen is None:
            raise RuntimeError("Saved successful certificate cannot replay")
        target = assigned[chosen]
        j,p = next((j,p) for j,p in legal[chosen] if p["translation"]==target["translation"]
                   and p["cells"]==target["destination_cells"])
        steps.append({"piece_id":chosen,"candidate_index":j,
                      "state_present_in_sampled_corpus":(remaining,occupied) in known,
                      "remaining":list(remaining),"occupied":occupied})
        occupied |= p["bits"]
        remaining = tuple(i for i in remaining if i!=chosen)
    if occupied&prob["holes"] != prob["holes"]:
        raise RuntimeError("Saved path left holes")
    return steps


def audit():
    config,teacher_config,corpus,probs,preparation = cell.prepared()
    baseline = {r["id"]:r for r in preparation["baselines"]}
    cases = []
    for case in corpus["cases"]:
        steps = path_coverage(probs[case["id"]],baseline[case["id"]]["certificate"],
                              corpus["states"][case["id"]])
        sampled = corpus["states"][case["id"]]
        cases.append({"id":case["id"],"split":case["split"],"steps":steps,
                      "sampled_states":len(sampled),
                      "sampled_states_with_any_positive":sum(any(label for _,label in s["labels"]) for s in sampled)})
    summaries = {}
    for split in ("train","test","extrapolation"):
        subset = [c for c in cases if c["split"]==split]
        steps = [s for c in subset for s in c["steps"]]
        summaries[split] = {"path_states":len(steps),
                            "path_states_in_sampled_corpus":sum(s["state_present_in_sampled_corpus"] for s in steps),
                            "sampled_states":sum(c["sampled_states"] for c in subset),
                            "sampled_states_with_any_positive":sum(c["sampled_states_with_any_positive"] for c in subset),
                            "cases_with_complete_successful_path_in_sampled_corpus":
                            sum(all(s["state_present_in_sampled_corpus"] for s in c["steps"]) for c in subset)}
    return {"schema":"learned-notch-controller-coverage-audit-v0.1","status":"complete",
            "analysis_status":"post_hoc_descriptive_not_a_registered_gate",
            "registration_sha256":preparation["registration_sha256"],
            "corpus_sha256":preparation["corpus_sha256"],"summary":summaries,"cases":cases,
            "limits":"One saved canonical successful path per case. Missing that path does not prove all successful alternatives are missing. Test/extrapolation sampled states are evaluation-only. No model retraining or target repair."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    config,_ = cell.load_config()
    path = Path(config["outputs"]["directory"])/"coverage_audit.json"
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite audit")
    result = audit()
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Coverage replay differs")
        print("coverage_audit_replay_exact")
    else:
        cell.write_json(path,result)
        print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()

