"""Candidate C v0.6: literal state feedback, without teacher repair at execution."""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
import torch
from torch import nn
from research_gym.neural.reasoning_shaper_training import peak_rss_bytes

OPS = ("write_left", "write_right", "set_mode", "combine",
       "route_left", "route_right", "swap", "invert_left")
POLICIES = ("typed_cell", "state_masked", "instruction_masked")

@dataclass(frozen=True)
class State:
    left: int
    right: int
    mode: int

@dataclass(frozen=True)
class Instruction:
    op: int
    bit: int
    mode: int

@dataclass(frozen=True)
class Program:
    identity: str
    initial: State
    instructions: tuple[Instruction, ...]

def legal_count(instruction):
    return 3 if instruction.op == 2 else 4 if instruction.op == 6 else 2

def semantic_target(state, instruction):
    """Teacher used for local supervision only; execution never calls this."""
    op = instruction.op
    if op in (0, 1): return instruction.bit
    if op == 2: return instruction.mode
    if op == 3:
        return (state.left & state.right, state.left | state.right,
                state.left ^ state.right)[state.mode]
    if op == 4: return state.left ^ instruction.bit
    if op == 5: return state.right ^ instruction.bit
    if op == 6: return state.right * 2 + state.left
    if op == 7: return 1 - state.left
    raise ValueError("Unknown instruction")

def apply_symbol(state, instruction, symbol):
    """Typed destination write only. A legal wrong symbol is never repaired."""
    if type(symbol) is not int or not 0 <= symbol < legal_count(instruction):
        return state, False
    op = instruction.op
    if op in (0, 3, 5, 7): return replace(state, left=symbol), True
    if op in (1, 4): return replace(state, right=symbol), True
    if op == 2: return replace(state, mode=symbol), True
    if op == 6: return State(symbol // 2, symbol % 2, state.mode), True
    raise ValueError("Unknown instruction")

def oracle_step(state, instruction):
    """Independent reference implementation, never called by neural rollout."""
    l, r, m = state.left, state.right, state.mode
    op, b, a = instruction.op, instruction.bit, instruction.mode
    if op == 0: l = b
    elif op == 1: r = b
    elif op == 2: m = a
    elif op == 3:
        l = int((bool(l) and bool(r)) if m == 0 else
                (bool(l) or bool(r)) if m == 1 else (bool(l) != bool(r)))
    elif op == 4: r = int(bool(l) != bool(b))
    elif op == 5: l = int(bool(r) != bool(b))
    elif op == 6: l, r = r, l
    elif op == 7: l = int(not l)
    else: raise ValueError("Unknown instruction")
    return State(l, r, m)

def local_examples():
    return [(State(l, r, m), Instruction(op, b, a))
            for l, r, m, op, b, a in itertools.product(
                range(2), range(2), range(3), range(8), range(2), range(3))]

def features(rows):
    return torch.tensor([[s.left, s.right, s.mode, i.op, i.bit, i.mode]
                         for s, i in rows], dtype=torch.long)

class Cell(nn.Module):
    def __init__(self, config, policy):
        super().__init__()
        if policy not in POLICIES: raise ValueError(policy)
        self.policy = policy
        width = config["d_model"]
        self.values = nn.Embedding(9, width)
        self.slots = nn.Embedding(6, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=config["nhead"],
            dim_feedforward=config["dim_feedforward"], dropout=config["dropout"],
            batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=config["layers"])
        self.head = nn.Linear(width * 6, 4)

    def forward(self, x):
        visible = x.clone()
        if self.policy == "state_masked": visible[:, :3] = 8
        if self.policy == "instruction_masked": visible[:, 3] = 8
        hidden = self.values(visible) + self.slots(torch.arange(6))[None, :, :]
        logits = self.head(self.encoder(hidden).flatten(1))
        # Only the known output type is enforced; no target information is used.
        count = torch.where(x[:, 3] == 2, 3, torch.where(x[:, 3] == 6, 4, 2))
        return logits.masked_fill(torch.arange(4)[None, :] >= count[:, None], -1e9)

    def predict(self, rows):
        self.eval()
        with torch.no_grad():
            return self(features(rows)).argmax(-1).tolist()

def make_programs(config):
    rng = random.Random(config["evaluation"]["seed"])
    programs, seen = [], set()
    for length in config["evaluation"]["lengths"]:
        for index in range(config["evaluation"]["episodes_per_length"]):
            initial = State(rng.randrange(2), rng.randrange(2), rng.randrange(3))
            ops = tuple(Instruction(rng.randrange(8), rng.randrange(2), rng.randrange(3))
                        for _ in range(length))
            key = (initial, ops)
            if key in seen: raise RuntimeError("Duplicate program")
            seen.add(key)
            programs.append(Program(f"v06-length{length}-group{index}", initial, ops))
    return programs

def oracle_trace(program):
    states = [program.initial]
    for instruction in program.instructions:
        states.append(oracle_step(states[-1], instruction))
    return states

def rollout(programs, predict, *, force_first=False):
    """The next predict call receives the actual states returned by apply_symbol."""
    if len({len(p.instructions) for p in programs}) != 1:
        raise ValueError("Batch must have equal lengths")
    states = [p.initial for p in programs]
    traces = [[s] for s in states]
    records = [[] for _ in programs]
    for position in range(len(programs[0].instructions)):
        instructions = [p.instructions[position] for p in programs]
        proposals = predict(list(zip(states, instructions)))
        if len(proposals) != len(states): raise ValueError("Bad predictor batch")
        next_states = []
        for n, (state, instruction, proposal) in enumerate(zip(states, instructions, proposals)):
            symbol = ((proposal + 1) % legal_count(instruction)
                      if force_first and position == 0 else proposal)
            actual, valid = apply_symbol(state, instruction, symbol)
            records[n].append({"proposal": proposal, "applied": symbol, "valid": valid})
            traces[n].append(actual)
            next_states.append(actual)
        states = next_states
    return traces, records

def trace_metrics(programs, traces, records):
    step_correct = whole = final = invalid = 0
    total = sum(len(p.instructions) for p in programs)
    for program, trace, record in zip(programs, traces, records):
        expected = oracle_trace(program)
        correct = [a == b for a, b in zip(trace[1:], expected[1:])]
        valid = all(r["valid"] for r in record)
        step_correct += sum(correct)
        whole += int(all(correct) and valid)
        final += int(trace[-1] == expected[-1] and valid)
        invalid += sum(not r["valid"] for r in record)
    return {"state_exactness": step_correct / total, "whole_trace_exactness": whole / len(programs),
            "final_state_exactness": final / len(programs), "invalid_outputs": invalid}

def evaluate(model, config):
    programs = make_programs(config)
    per_length, samples = {}, []
    for length in config["evaluation"]["lengths"]:
        group = [p for p in programs if len(p.instructions) == length]
        traces, records = rollout(group, model.predict)
        changed = [replace(p, initial=replace(p.initial, left=1-p.initial.left)) for p in group]
        altered, altered_records = rollout(changed, model.predict)
        forced, forced_records = rollout(group, model.predict, force_first=True)
        metrics = trace_metrics(group, traces, records)
        metrics["counterfactual"] = trace_metrics(changed, altered, altered_records)
        metrics["forced_error"] = trace_metrics(group, forced, forced_records)
        metrics["forced_first_state_changed_rate"] = sum(
            a[1] != b[1] for a, b in zip(traces, forced)) / len(group)
        per_length[str(length)] = metrics
        p = group[0]
        samples.append({"program": asdict(p), "oracle": [asdict(s) for s in oracle_trace(p)],
                        "actual": [asdict(s) for s in traces[0]], "records": records[0],
                        "forced": [asdict(s) for s in forced[0]], "forced_records": forced_records[0]})
    def mean(key):
        return sum(v[key] for v in per_length.values()) / len(per_length)
    return {"by_length": per_length, "whole_trace_exactness": mean("whole_trace_exactness"),
            "final_state_exactness": mean("final_state_exactness"),
            "counterfactual_trace_exactness": sum(
                v["counterfactual"]["whole_trace_exactness"] for v in per_length.values()) / len(per_length),
            "forced_error_enters_state": all(v["forced_first_state_changed_rate"] == 1.0
                                             for v in per_length.values()),
            "invalid_outputs": sum(v["invalid_outputs"] + v["counterfactual"]["invalid_outputs"]
                                   + v["forced_error"]["invalid_outputs"] for v in per_length.values()),
            "episodes": len(programs), "samples": samples}

def train_run(config, policy, seed):
    torch.set_num_threads(config["training"]["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    started = time.perf_counter()
    examples = local_examples()
    x = features(examples)
    y = torch.tensor([semantic_target(s, i) for s, i in examples])
    model = Cell(config["model"], policy)
    count = sum(p.numel() for p in model.parameters())
    if count > config["model"]["maximum_parameters"]: raise RuntimeError("Parameter cap")
    t = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"],
                                  weight_decay=t["weight_decay"])
    history, steps = [], 0
    for epoch in range(t["epochs"]):
        model.train()
        order = torch.randperm(len(examples))
        total_loss = 0.0
        for start in range(0, len(order), t["batch_size"]):
            batch = order[start:start+t["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"])
            if not torch.isfinite(norm): raise RuntimeError("Nonfinite gradient")
            optimizer.step()
            steps += 1
            total_loss += loss.item() * len(batch)
        history.append({"epoch": epoch+1, "loss": total_loss / len(examples)})
    predictions = model.predict(examples)
    local = sum(p == int(target) for p, target in zip(predictions, y)) / len(y)
    result = {"schema": "candidate-c-rollout-run-v0.6", "policy": policy, "seed": seed,
              "parameters": count, "optimizer_steps": steps, "local_rows": len(examples),
              "local_exactness": local, "history": history, "evaluation": evaluate(model, config),
              "wall_seconds": time.perf_counter()-started, "peak_rss_bytes": peak_rss_bytes()}
    if result["peak_rss_bytes"] > config["gate"]["maximum_peak_rss_bytes"]:
        raise RuntimeError("RSS cap exceeded")
    return result, model

def aggregate(config, runs):
    if sorted((r["policy"], r["seed"]) for r in runs) != sorted(
            (p, s) for p in config["policies"] for s in config["training"]["seeds"]):
        raise ValueError("Complete registered run matrix required")
    primary = [r for r in runs if r["policy"] == "typed_cell"]
    means = {p: sum(r["evaluation"]["whole_trace_exactness"] for r in runs
                    if r["policy"] == p) / len(config["training"]["seeds"])
             for p in config["policies"]}
    gate = config["gate"]
    checks = {
        "typed_local": all(r["local_exactness"] >= gate["each_typed_local_exactness"] for r in primary),
        "typed_traces": all(r["evaluation"]["whole_trace_exactness"] >= gate["each_typed_whole_trace_exactness"] for r in primary),
        "typed_counterfactuals": all(r["evaluation"]["counterfactual_trace_exactness"] >= gate["each_typed_counterfactual_trace_exactness"] for r in primary),
        "control_advantage": means["typed_cell"] - max(means[p] for p in config["policies"] if p != "typed_cell") >= gate["minimum_typed_trace_advantage_over_best_control"],
        "forced_error_feedback": all(r["evaluation"]["forced_error_enters_state"] for r in primary),
        "zero_invalid": all(r["evaluation"]["invalid_outputs"] == 0 for r in runs),
        "equal_parameters": len({r["parameters"] for r in runs}) == 1,
        "equal_steps": {r["optimizer_steps"] for r in runs} == {config["training"]["epochs"] * 6},
        "rss_cap": all(r["peak_rss_bytes"] <= gate["maximum_peak_rss_bytes"] for r in runs),
    }
    return {"schema": "candidate-c-rollout-result-v0.6",
            "status": "passed" if all(checks.values()) else "failed_registered_gate",
            "checks": checks, "policy_mean_whole_trace_exactness": means,
            "per_seed": [{k:r[k] for k in ("policy","seed","local_exactness","parameters","optimizer_steps",
                                          "peak_rss_bytes")} | {"evaluation": {k:v for k,v in r["evaluation"].items() if k != "samples"}}
                         for r in runs],
            "boundaries": config["boundaries"]}
