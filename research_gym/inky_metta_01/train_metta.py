"""INKY-METTA-01: bench vanilla Inky on MeTTa, adapter-train it, bench again (Linux venv, native Tinker).

Tasks and verification come from metta-storyworld `research/inky_metta_gym` (Hyperon 0.2.10). Hyperon is
installed only on the Windows side, so verification is a batch call to the Windows interpreter through
WSL interop; model-written MeTTa runs there in a sandbox process (blocklist, Job Object, timeout).

Subcommands
  bench  --tasks F --checkpoint base|<sampler path> --out F    greedy, effort 0.2, cap 4096
  train  --train F --dev F --out DIR --generations N           cost-sensitive GSPO (audit-03 arm E recipe)
Training recipe (fixed before any held-out sampling): per generation 8 train problems x 4 unseeded on-policy
samples, reward = verified - 0.5 * tokens/4096 - 0.5 * repetition - 0.25 * incomplete, group-relative
advantages, one GSPO step with the sampler's own logprobs, AdamW 5e-5, LoRA rank 8; frozen audit-02
acceptance on paired greedy dev evaluation; at most 4 generations; rejected checkpoints persisted.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "research_gym/ink_fp_audit_03"))
import adapter_pilot as ap  # noqa: E402  (Native client, host-memory reader, reward helpers)
from research_gym.ink_fp_audit_02 import acceptance as acc  # noqa: E402
from research_gym.ink_fp_audit_02 import rewards as rw  # noqa: E402
from research_gym.ink_fp_audit_02.ledger import Ledger, append_jsonl, iter_jsonl  # noqa: E402

WIN_PY = "/mnt/c/Users/patri/AppData/Local/Programs/Python/Python312/python.exe"
GYM_DIR = r"C:\Users\patri\OneDrive\Documents\GitHub\metta-storyworld\metta-storyworld\research\inky_metta_gym"
GYM = GYM_DIR + r"\metta_gym.py"  # --gym v2 switches to metta_gym2.py
EFFORT, CAP, LR, LAM = 0.2, 4096, 5e-5, 0.5


def verify_batch(pairs: list[tuple[dict, str]]) -> list[dict]:
    """Verify (task, text) pairs with the Windows Hyperon verifier; one process per batch."""
    if not pairs:
        return []
    inp = "".join(json.dumps({"task": t, "text": x}) + "\n" for t, x in pairs)
    proc = subprocess.run([WIN_PY, "-I", GYM, "verify"], input=inp, text=True, capture_output=True,
                          timeout=60 + 15 * len(pairs))
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != len(pairs):
        raise RuntimeError(f"verifier returned {len(lines)} results for {len(pairs)} requests: {proc.stderr[-300:]}")
    return [json.loads(ln) for ln in lines]


def load(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


class Sampler:
    def __init__(self):
        self.nat = ap.Native()

    def prompt(self, task):
        p = self.nat.r.build_generation_prompt([{"role": "user", "content": task["prompt"]}], effort=EFFORT)
        if p.length + CAP > 16_384:
            raise ValueError("context ceiling")
        return p

    def sample(self, sc, task, n, temperature, seed):
        p = self.prompt(task)
        res = sc.sample(prompt=p, num_samples=n, sampling_params=self.nat.types.SamplingParams(
            max_tokens=CAP, temperature=temperature, seed=seed, stop=self.nat.r.get_stop_sequences())).result()
        self.nat.requests += 1
        out = []
        for seq in res.sequences:
            toks = list(seq.tokens)
            self.nat.sample_tokens += len(toks)
            out.append({"tokens": toks, "logprobs": list(seq.logprobs or []), "stop_reason": str(getattr(seq, "stop_reason", "")),
                        "text": ap.message_text(self.nat.r.parse_response(toks)[0])})
        return p, out


def evaluate(s: Sampler, path, tasks, cache: Path) -> list[dict]:
    done = {r["task_id"]: r for r in iter_jsonl(cache)} if cache.exists() else {}
    todo = [t for t in tasks if t["task_id"] not in done]
    if todo:
        sc = s.nat.sampler(path)
        for i in range(0, len(todo), 8):
            chunk = todo[i:i + 8]
            texts = [s.sample(sc, t, 1, 0.0, 0)[1][0] for t in chunk]
            for t, o, v in zip(chunk, texts, verify_batch([(t, o["text"]) for t, o in zip(chunk, texts)])):
                rec = {"task_id": t["task_id"], "family": t["family"], "correct": v["correct"], "completed": v["completed"],
                       "repetition": v["repetition"], "error": v.get("error"), "completion_tokens": len(o["tokens"]),
                       "stop_reason": o["stop_reason"], "text_tail": o["text"][-600:]}
                append_jsonl(cache, rec)
                done[t["task_id"]] = rec
    return [{k: done[t["task_id"]][k] for k in ("task_id", "family", "correct", "completed", "repetition")} for t in tasks]


def reward(o, v):
    r = (1.0 if v["correct"] else 0.0) - LAM * len(o["tokens"]) / CAP
    return r - (0.5 if v["repetition"] else 0.0) - (0.0 if v["completed"] else 0.25)


def train(a):
    s = Sampler()
    nat = s.nat
    train_tasks, dev = load(a.train), load(a.dev)
    a.out.mkdir(parents=True, exist_ok=True)
    led = Ledger(a.out / "ledger.jsonl")
    crit = acc.Criteria()
    arm = "E_metta"
    if acc.accepted_head(led, arm) is None:
        acc.register_base(led, arm, "base")
        led.append("arm_config", {"arm": arm, "effort": EFFORT, "cap": CAP, "lr": LR, "lam": LAM, "rank": ap.RANK,
                                  "problems_per_generation": 8, "samples_per_problem": 4})
    paths = {"base": {"state_path": None, "sampler_path": None}}
    for b in led.kinds("checkpoint"):
        paths[b["tag"]] = b["meta"]
    done = {b["generation"] for b in led.kinds("generation_done")}
    monitor = ap.res.ResourceMonitor(reader=ap.host_free_bytes, poll_seconds=30)
    for g in range(a.generations):
        if g in done:
            continue
        monitor.gate()
        head = acc.accepted_head(led, arm)
        sc = nat.sampler(paths[head]["sampler_path"])
        rng = random.Random(7_100_000 + g)
        batch = rng.sample(train_tasks, 8)
        items, stats = [], defaultdict(lambda: [0, 0])
        for t in batch:
            p, outs = s.sample(sc, t, 4, 1.0, None)  # unseeded: a fixed seed makes the 4 samples identical
            vs = verify_batch([(t, o["text"]) for o in outs])
            rs = [reward(o, v) for o, v in zip(outs, vs)]
            adv = rw.group_advantages(rs)
            for o, v, r_, a_ in zip(outs, vs, rs, adv):
                append_jsonl(a.out / f"rollouts_g{g}.jsonl", {"generation": g, "task_id": t["task_id"], "family": t["family"],
                             "correct": v["correct"], "completed": v["completed"], "repetition": v["repetition"],
                             "error": v.get("error"), "completion_tokens": len(o["tokens"]), "reward": r_, "advantage": a_,
                             "text_tail": o["text"][-500:], "policy": head})
                stats[t["family"]][0] += v["correct"]
                stats[t["family"]][1] += 1
                if a_ != 0.0 and o["tokens"] and len(o["logprobs"]) == len(o["tokens"]):
                    items.append(nat.datum_rl(p, o["tokens"], o["logprobs"], a_))
        if not items:
            led.append("generation_done", {"arm": arm, "generation": g, "trained": False, "reason": "no training signal",
                                           "train_correct": {f: v for f, v in stats.items()}})
            continue
        tc = nat.trainer(paths[head]["state_path"])
        fb = tc.forward_backward(items, "gspo", None).result()
        tc.optim_step(nat.types.AdamParams(learning_rate=LR)).result()
        ntok = sum(x.model_input.length for x in items)
        tag = f"inky-metta-g{g}-{int(time.time())}"
        st, sw = tc.save_state(tag).result(), tc.save_weights_for_sampler(tag + "-s").result()
        paths[tag] = {"state_path": st.path, "sampler_path": sw.path}
        led.append("checkpoint", {"arm": arm, "generation": g, "tag": tag, "meta": paths[tag]})
        monitor.gate()
        pred = evaluate(s, paths[head]["sampler_path"], dev, a.out / f"dev_{head}.jsonl")
        cand = evaluate(s, paths[tag]["sampler_path"], dev, a.out / f"dev_{tag}.jsonl")
        dec = acc.record_candidate(led, crit, generation=g, arm=arm, predecessor_checkpoint=head, candidate_checkpoint=tag,
                                   predecessor_cases=pred, candidate_cases=cand,
                                   hyperparameters={"lr": LR, "lam": LAM, "effort": EFFORT, "cap": CAP, "rank": ap.RANK},
                                   scales_examined=[LR])["decision"]
        led.append("generation_done", {"arm": arm, "generation": g, "trained": True, "datums": len(items), "train_tokens": ntok,
                                       "accepted": dec["accepted"], "checks": dec["checks"], "primary_gain": dec["primary_gain"],
                                       "train_correct": {f: v for f, v in stats.items()},
                                       "metrics": dict(getattr(fb, "metrics", {}) or {}), "requests": nat.requests})
    head = acc.accepted_head(led, arm)
    summary = {"head": head, "head_paths": paths[head], "replay_mismatches": len(acc.replay(led)["mismatches"]),
               "usage": {"requests": nat.requests, "sample_tokens": nat.sample_tokens}}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


IDIOM = ("MeTTa functions over Cons/Nil lists are written as separate equations whose heads pattern-match the "
         "argument: one equation for Nil and one for (Cons $h $t). MeTTa has no car or cdr, and (match &self ...) "
         "queries the atom space rather than a list argument.")


def demo_text(task, rationale: bool = False) -> str:
    """Hyperon-verified reference answer in the task's required final format. With rationale, define-type demos
    are preceded by a fixed template sentence about head pattern matching (template-written, not model-written)."""
    if task.get("verify_as", task["family"]) == "eval":
        return "ANSWER: " + task["answer"]
    lead = (IDIOM + "\n\n") if rationale and task["family"] == "define2" else ""
    return lead + "```metta\n" + task["answer"] + "\n```"


def train_sft(a):
    """Verified SFT on reference demonstrations (externally generated, Hyperon-checked), one AdamW step per
    generation on 32 demonstrations, same frozen dev acceptance and ledger as `train`."""
    s = Sampler()
    nat = s.nat
    T = nat.types
    train_tasks, dev = load(a.train), load(a.dev)
    demos = load(a.demos) if a.demos else None
    mix = [t for t in train_tasks if t["family"] != "define2"] if demos else None
    a.out.mkdir(parents=True, exist_ok=True)
    led = Ledger(a.out / "ledger.jsonl")
    crit = acc.Criteria()
    arm = a.arm
    lr = a.lr
    if acc.accepted_head(led, arm) is None:
        acc.register_base(led, arm, "base")
        led.append("arm_config", {"arm": arm, "effort": EFFORT, "lr": lr, "rank": ap.RANK, "demos_per_step": 32,
                                  "steps_per_generation": a.steps_per_gen, "rationale": a.rationale,
                                  "demonstrations": (f"{a.demos.name}: 24 targeted define demos + 8 rehearsal demos "
                                                     "from the other v2 families per step") if demos else
                                  "train-split reference answers verified by Hyperon"})
    paths = {"base": {"state_path": None, "sampler_path": None}}
    for b in led.kinds("checkpoint"):
        paths[b["tag"]] = b["meta"]
    done = {b["generation"] for b in led.kinds("generation_done")}
    monitor = ap.res.ResourceMonitor(reader=ap.host_free_bytes, poll_seconds=30)
    for g in range(a.generations):
        if g in done:
            continue
        monitor.gate()
        head = acc.accepted_head(led, arm)
        tc = nat.trainer(paths[head]["state_path"])
        batch_fams, ntok, metrics = Counter(), 0, []
        for step in range(a.steps_per_gen):
            rng = random.Random(8_200_000 + 100 * g + step)
            batch = (rng.sample(demos, 24) + rng.sample(mix, 8)) if demos else rng.sample(train_tasks, 32)
            datums = []
            for t in batch:
                msgs = [{"role": "user", "content": t["prompt"]},
                        {"role": "assistant", "content": demo_text(t, a.rationale)}]
                mi, w = nat.r.build_supervised_example(msgs, effort=EFFORT)
                toks, w = mi.to_ints(), [float(x) for x in w.tolist()]
                datums.append(T.Datum(model_input=T.ModelInput.from_ints(toks[:-1]),
                                      loss_fn_inputs={"target_tokens": nat.td(toks[1:], "int64"),
                                                      "weights": nat.td(w[1:], "float32")}))
            fb = tc.forward_backward(datums, "cross_entropy", None).result()
            tc.optim_step(T.AdamParams(learning_rate=lr)).result()
            batch_fams.update(t["family"] for t in batch)
            ntok += sum(d.model_input.length for d in datums)
            metrics.append(dict(getattr(fb, "metrics", {}) or {}).get("loss:sum"))
        batch = []  # per-step batches are summarised in batch_fams
        tag = f"inky-metta-sft-g{g}-{int(time.time())}"
        st, sw = tc.save_state(tag).result(), tc.save_weights_for_sampler(tag + "-s").result()
        paths[tag] = {"state_path": st.path, "sampler_path": sw.path}
        led.append("checkpoint", {"arm": arm, "generation": g, "tag": tag, "meta": paths[tag]})
        monitor.gate()
        pred = evaluate(s, paths[head]["sampler_path"], dev, a.out / f"dev_{head}.jsonl")
        cand = evaluate(s, paths[tag]["sampler_path"], dev, a.out / f"dev_{tag}.jsonl")
        dec = acc.record_candidate(led, crit, generation=g, arm=arm, predecessor_checkpoint=head, candidate_checkpoint=tag,
                                   predecessor_cases=pred, candidate_cases=cand,
                                   hyperparameters={"lr": lr, "effort": EFFORT, "rank": ap.RANK, "loss": "cross_entropy"},
                                   scales_examined=[lr])["decision"]
        led.append("generation_done", {"arm": arm, "generation": g, "trained": True,
                                       "datums": 32 * a.steps_per_gen, "steps": a.steps_per_gen, "train_tokens": ntok,
                                       "accepted": dec["accepted"], "checks": dec["checks"], "primary_gain": dec["primary_gain"],
                                       "batch_families": dict(batch_fams), "loss_sum_per_step": metrics,
                                       "requests": nat.requests})
    head = acc.accepted_head(led, arm)
    summary = {"head": head, "head_paths": paths[head], "replay_mismatches": len(acc.replay(led)["mismatches"]),
               "usage": {"requests": nat.requests, "sample_tokens": nat.sample_tokens}}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


def bench(a):
    s = Sampler()
    tasks = load(a.tasks)
    path = None if a.checkpoint == "base" else a.checkpoint
    cases = evaluate(s, path, tasks, a.out)
    by = defaultdict(lambda: [0, 0])
    for c in cases:
        by[c["family"]][0] += c["correct"]
        by[c["family"]][1] += 1
    toks = sum(r["completion_tokens"] for r in iter_jsonl(a.out))
    out = {"checkpoint": a.checkpoint, "correct": sum(c["correct"] for c in cases), "n": len(cases),
           "by_family": {f: f"{v[0]}/{v[1]}" for f, v in sorted(by.items())}, "completion_tokens": toks,
           "requests": s.nat.requests}
    print(json.dumps(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--tasks", type=Path, required=True)
    b.add_argument("--checkpoint", default="base")
    b.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", type=Path, required=True)
    t.add_argument("--dev", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--generations", type=int, default=4)
    sf = sub.add_parser("train-sft")
    sf.add_argument("--train", type=Path, required=True)
    sf.add_argument("--dev", type=Path, required=True)
    sf.add_argument("--out", type=Path, required=True)
    sf.add_argument("--generations", type=int, default=4)
    sf.add_argument("--lr", type=float, default=1e-4)
    sf.add_argument("--demos", type=Path, help="targeted demonstration file (define2); mixes 24 + 8 rehearsal per step")
    sf.add_argument("--steps-per-gen", type=int, default=1)
    sf.add_argument("--rationale", action="store_true", help="prefix define demos with the fixed idiom sentence")
    sf.add_argument("--arm", default="SFT_ref")
    for sp in (b, t, sf):
        sp.add_argument("--gym", choices=["v1", "v2"], default="v1")
    a = p.parse_args()
    global GYM
    GYM = GYM_DIR + (r"\metta_gym2.py" if a.gym == "v2" else r"\metta_gym.py")
    if a.cmd in ("train", "train-sft") and a.generations > 4:
        raise SystemExit("at most four generations")
    {"bench": bench, "train": train, "train-sft": train_sft}[a.cmd](a)


if __name__ == "__main__":
    main()
