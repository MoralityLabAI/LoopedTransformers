"""GSF-10 development capture, matched 1M fit, and measured verification."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn

from native_gsf import (BLOCK_LENGTHS, REGISTRATION, REGISTRATION_PATH, NativeTarget, Work,
                        cache_tensors, configure_cpu, digest, tensor_bytes, tensor_hash, write_json)


PRIMARY_ARMS = ("first", "final", "ordered")
FIT_ARMS = (*PRIMARY_ARMS, "rank_random", "shuffled")
SLOTS = max(BLOCK_LENGTHS)
CONTEXT = REGISTRATION["context_tokens"]
GENERATE = REGISTRATION["generation_tokens"]
CUTS = range(1, GENERATE - SLOTS + 1)
WIDTH = 32
FAMILIES = REGISTRATION["source_families"]


def identity(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def source_world(family, split, index):
    root = identity(["LF-DFLASH-01/GSF10/world/v1", family, split, index])
    rng = random.Random(int(root, 16))
    values = [rng.randrange(11) for _ in range(8)]
    if family == "arithmetic":
        response = [(values[0] + i * values[1] + i * i * values[2]) % 11 for i in range(8)]
    elif family == "pointer-chase":
        pointer = values[0] % 8
        response = []
        for _ in values:
            response.append(pointer)
            pointer = values[pointer] % 8
    elif family == "boolean-repair":
        response = [int(v % 2 != values[(i + 1) % 8] % 2) for i, v in enumerate(values)]
    elif family == "proof-like":
        response = [(values[i] + values[i - 1] + i) % 11 for i in range(8)]
    else:
        response = [(values[i] + 2 * values[(i + 3) % 8]) % 11 for i in range(8)]
    return {"root": root, "family": family, "split": split, "index": index, "ids": values + response}


def partitions(target):
    # Exclude exact token overlaps with the teacher's published base-fit roots.
    prefixes = {tuple(target.gym.world("base_train", i)["prefix"]) for i in range(256)}
    result = {}
    for split in ("fit", "development"):
        worlds = []
        for index in range(REGISTRATION["roots"][split]):
            world = source_world(FAMILIES[index % len(FAMILIES)], split, index)
            key = tuple(world["ids"][:8])
            if key in prefixes:
                raise RuntimeError("source worlds collide with a prior prefix")
            prefixes.add(key)
            worlds.append(world)
        result[split] = worlds
    return result


def record_features(world, state, stage, trajectory):
    cache_identity = identity([tensor_hash(tensor) for tensor in cache_tensors(state.cache)])
    for visit, feature in enumerate(state.features):
        yield {"root": world["root"], "trajectory": trajectory, "stage": stage,
               "position": len(state.tokens) - 1, "anchor_token": state.tokens[-1],
               "checkpoint_sha256": REGISTRATION["gsf10"]["checkpoint_sha256"],
               "prefix_sha256": identity(state.tokens), "cache_sha256": cache_identity,
               "physical_layer": 0, "visit": visit, "dtype": str(feature.dtype),
               "shape": list(feature.shape), "content_sha256": tensor_hash(feature)}


def log_row(handle, row):
    handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


@torch.no_grad()
def capture(target, worlds, log):
    work = Work()
    features, caches, labels = [], [], []
    started = time.perf_counter()
    audit_seconds = 0.0
    retained_bytes = 0
    for world in worlds:
        state = target.prefill(world["ids"], work)
        ids, root_features, root_caches = [], [], []
        for pos in range(1, GENERATE + 1):
            ids.append(int(state.logits.argmax()))
            state = target.append(state, ids[-1], work, capture=pos in CUTS)
            if pos in CUTS:
                root_features.append(torch.stack(state.features))
                root_caches.append(state.cache[-1])
                audit_start = time.perf_counter()
                for row in record_features(world, state, "on_policy", world["root"]):
                    log_row(log, row)
                audit_seconds += time.perf_counter() - audit_start
        features.append(torch.stack(root_features))
        caches.append(root_caches)
        labels.append([ids[pos:pos + SLOTS] for pos in CUTS])
        retained_bytes += sum(tensor_bytes(t) for kv in root_caches for t in kv)
    features = torch.stack(features)
    labels = torch.tensor(labels, device="cpu")
    counts = Counter(tuple(row) for row in labels.flatten(0, 1).tolist())
    return (features, caches, labels), {
        "roots": len(worlds), "fixed_anchors_per_root": len(CUTS),
        "unique_target_tokens": sorted(set(labels.flatten().tolist())),
        "unique_16_token_blocks": len(counts), "largest_block_fraction": max(counts.values()) / sum(counts.values()),
        "target_label_sha256": tensor_hash(labels), "retained_cache_bytes": retained_bytes,
        "retained_feature_bytes": tensor_bytes(features), "retained_label_bytes": tensor_bytes(labels),
        "work": asdict(work), "provenance_seconds": audit_seconds, "wall_seconds": time.perf_counter() - started,
    }


def inputs(features, arm):
    if arm == "first":
        return features[..., 0, :]
    if arm == "final":
        return features[..., -1, :]
    if arm == "shuffled":
        return torch.cat((features.roll(1, dims=0)[..., :-1, :], features[..., -1:, :]), dim=-2).flatten(-2)
    return features.flatten(-2)


class Projection:
    def __init__(self, fit, arm):
        rows = fit.flatten(0, 1)
        self.mean = rows.mean(0)
        self.scale = rows.std(0).clamp_min(1e-5)
        normalized = (rows - self.mean) / self.scale
        if arm == "rank_random":
            generator = torch.Generator(device="cpu").manual_seed(60223)
            random_basis = torch.randn(rows.shape[-1], WIDTH, generator=generator, device="cpu")
            self.basis = torch.linalg.qr(random_basis).Q
        else:
            self.basis = torch.linalg.svd(normalized, full_matrices=False).Vh[:WIDTH].T.contiguous()
        self.active_rank = int(torch.linalg.matrix_rank(normalized @ self.basis))

    def __call__(self, values):
        return ((values - self.mean) / self.scale) @ self.basis

    def receipt(self):
        return {"mean_sha256": tensor_hash(self.mean), "scale_sha256": tensor_hash(self.scale),
                "basis_sha256": tensor_hash(self.basis), "input_width": len(self.mean),
                "projected_width": self.basis.shape[-1], "active_rank": self.active_rank}


class Drafter(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        hidden, expanded = 192, 812
        self.slots = nn.Parameter(torch.randn(SLOTS, hidden) * 0.02)
        self.feature = nn.Linear(WIDTH, hidden)
        self.key = nn.Linear(WIDTH, hidden)
        self.value = nn.Linear(WIDTH, hidden)
        self.query = nn.Linear(hidden, hidden)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(hidden, expanded), nn.GELU(),
                                                   nn.Linear(expanded, hidden)) for _ in range(3))
        self.head = nn.Linear(hidden, vocab)

    def forward(self, features, keys, values, k):
        hidden = self.feature(features).unsqueeze(1) + self.slots[:k]
        query = self.query(hidden)
        scores = (query @ self.key(keys).transpose(-1, -2)) * query.shape[-1] ** -0.5
        hidden = hidden + scores.softmax(-1) @ self.value(values)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.head(hidden)

    def flops(self, k, prefix_tokens):
        # Multiply/add FLOPs for affine weights and attention matmuls.
        per_slot = self.query.weight.numel() + self.head.weight.numel()
        per_slot += sum(layer.weight.numel() for block in self.blocks for layer in (block[0], block[2]))
        return 2 * (self.feature.weight.numel() + per_slot * k
                    + (self.key.weight.numel() + self.value.weight.numel()) * prefix_tokens
                    + 2 * k * prefix_tokens * self.query.out_features)


def batch_cache(caches, index, roots):
    keys, values = zip(*(caches[root][index] for root in roots), strict=True)
    return torch.cat(keys), torch.cat(values)


def fit(target, features, cache, labels, seed):
    torch.manual_seed(seed)
    model = Drafter(target.vocab)
    count = sum(p.numel() for p in model.parameters())
    expected = REGISTRATION["parameters_target"]
    assert abs(count - expected) <= expected * REGISTRATION["parameter_relative_tolerance"]
    rng = random.Random(seed)
    batch = REGISTRATION["fit_batch"]
    steps = REGISTRATION["fit_updates"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    work = Counter()
    started = time.perf_counter()
    for _ in range(steps):
        pos = rng.randrange(len(CUTS))
        roots = rng.sample(range(len(cache)), batch)
        keys, values = batch_cache(cache, pos, roots)
        result = model(features[roots, pos], keys, values, SLOTS)
        loss = nn.functional.cross_entropy(result.flatten(0, 1), labels[roots, pos].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        work["forward_linear_attention_flops"] += batch * model.flops(SLOTS, keys.shape[1])
        work["logical_cache_read_bytes"] += tensor_bytes(keys) + tensor_bytes(values)
        work["batch_cache_copy_bytes"] += tensor_bytes(keys) + tensor_bytes(values)
    work["forward_backward_matmul_flops_estimate"] = 3 * work["forward_linear_attention_flops"]
    return model.eval().requires_grad_(False), {"seed": seed, "parameters": count, "tokens": steps * batch * SLOTS,
                                                "updates": steps, "loss": float(loss.detach()),
                                                "wall_seconds": time.perf_counter() - started, **work}


@torch.no_grad()
def matched_anchors(model, features, cache, labels):
    draft_blocks = []
    started = time.perf_counter()
    cost = Counter()
    for pos in range(len(CUTS)):
        keys, values = batch_cache(cache, pos, range(len(cache)))
        draft_blocks.append(model(features[:, pos], keys, values, SLOTS).argmax(-1))
        cost["draft_linear_attention_flops"] += len(cache) * model.flops(SLOTS, keys.shape[1])
        cost["logical_cache_read_bytes"] += tensor_bytes(keys) + tensor_bytes(values)
        cost["batch_cache_copy_bytes"] += tensor_bytes(keys) + tensor_bytes(values)
    draft_blocks = torch.stack(draft_blocks, dim=1)
    lengths = (draft_blocks == labels).to(torch.int64).cumprod(dim=-1).sum(-1).tolist()
    return lengths, draft_blocks.tolist(), {**cost, "wall_seconds": time.perf_counter() - started}


def ordinary(target, world):
    work = Work()
    started = time.perf_counter()
    state = target.prefill(world["ids"], work)
    for _ in range(GENERATE):
        state = target.append(state, int(state.logits.argmax()), work)
    return {"ids": list(state.tokens[CONTEXT:]), "wall_seconds": time.perf_counter() - started, "work": asdict(work)}


def speculative(target, world, model, arm, projection, k, trace=None, trajectory=None):
    work = Work()
    started = time.perf_counter()
    state = target.prefill(world["ids"], work)
    rounds, audit = [], []
    goal = CONTEXT + GENERATE
    while len(state.tokens) < goal:
        anchor_token = int(state.logits.argmax())
        n = min(k, goal - len(state.tokens) - 1)
        state = target.append(state, anchor_token, work, capture=bool(n))
        if n == 0:
            break
        if trace is not None:
            # Keep instrumentation outside the paired inference timer, while
            # retaining the exact committed state needed by the provenance log.
            audit.append(state)
        draft_start = time.perf_counter()
        values = inputs(torch.stack(state.features).reshape(1, 1, 4, WIDTH), arm)[0, 0]
        projected = projection(values)
        keys, values_cache = state.cache[-1]
        proposal = model(projected.unsqueeze(0), keys, values_cache, n).argmax(-1)[0].tolist()
        work.draft_seconds += time.perf_counter() - draft_start
        work.draft_feature_read_bytes += tensor_bytes(values)
        work.draft_cache_read_bytes += tensor_bytes(keys) + tensor_bytes(values_cache)
        work.draft_projection_write_bytes += tensor_bytes(projected)
        work.draft_linear_flops += model.flops(n, keys.shape[1]) + 2 * projection.basis.numel()
        state, row = target.verify(state, proposal, goal - len(state.tokens), work)
        rounds.append({"anchor": anchor_token, **row})
    elapsed = time.perf_counter() - started
    audit_start = time.perf_counter()
    for anchor in audit:
        for row in record_features(world, anchor, "measured", trajectory):
            log_row(trace, row)
    retained = sum(tensor_bytes(t) for state in audit for t in cache_tensors(state.cache))
    return {"ids": list(state.tokens[CONTEXT:]), "wall_seconds": elapsed, "work": asdict(work),
            "rounds": rounds, "audit_retained_cache_bytes": retained,
            "audit_seconds": time.perf_counter() - audit_start}


def pilot_inputs(worlds, scores):
    rows = []
    k = REGISTRATION["primary_block_length"]
    for idx, world in enumerate(worlds):
        root = {arm: [Fraction(sum(min(n, k) for n in seed[idx]), k * len(CUTS)) for seed in values]
                for arm, values in scores.items()}
        effect = sum(fused - final for fused, final in zip(root["ordered"], root["final"], strict=True)) / len(root["final"])
        final = root["final"]
        shams = [a - b for idx, a in enumerate(final) for b in final[idx + 1:]]
        shams += [value - base for arm in ("rank_random", "shuffled")
                  for value, base in zip(root[arm], final, strict=True)]
        rows.append({"unit_id": world["root"], "paired_effect": str(effect), "sham_effects": list(map(str, shams))})
    return {"schema_version": 1, "experiment_id": "LF-DFLASH-01-GSF10-137-development",
            "independent_unit": "fresh generated source world", "alpha": "0.05",
            "scientific_min_effect": "0.05", "target_effect": "0.10", "sham_quantile": "0.95",
            "sham_confidence": "0.95", "measurement_resolution": str(Fraction(1, k * len(CUTS))),
            "planned_comparisons": 1, "confirm_units_planned": 128,
            "pilot_from_development_only": True, "heldout_sealed": False,
            "units_independent": True, "pilot": rows}


def new_summary():
    return {"episodes": 0, "proposal_rounds": 0, "accepted": 0,
            "emitted_per_proposal_round_numerator": 0, "eligible": [0] * SLOTS, "survived": [0] * SLOTS,
            "ar_seconds": 0.0, "spec_seconds": 0.0, "ar_work": Counter(), "spec_work": Counter(),
            "audit_seconds": 0.0, "peak_audit_retained_cache_bytes": 0}


def aggregate(summary, ar, spec):
    summary["episodes"] += 1
    summary["ar_seconds"] += ar["wall_seconds"]
    summary["spec_seconds"] += spec["wall_seconds"]
    summary["audit_seconds"] += spec["audit_seconds"]
    summary["peak_audit_retained_cache_bytes"] = max(summary["peak_audit_retained_cache_bytes"],
                                                    spec["audit_retained_cache_bytes"])
    for key, obj in (("ar_work", ar), ("spec_work", spec)):
        for field, value in obj["work"].items():
            if field.startswith("peak_"):
                summary[key][field] = max(summary[key][field], value)
            else:
                summary[key][field] += value
    for row in spec["rounds"]:
        summary["proposal_rounds"] += 1
        summary["accepted"] += row["accepted"]
        summary["emitted_per_proposal_round_numerator"] += len(row["emitted"]) + 1
        for j in range(len(row["proposal"])):
            summary["eligible"][j] += 1
            summary["survived"][j] += int(j < row["accepted"])


def run(target, out, report):
    worlds = partitions(target)
    write_json(out / "gsf10-split-manifest.json", {"worlds": worlds, "manifest_sha256": identity(worlds),
                                                  "confirmation_created": False})
    with gzip.open(out / "gsf10-features.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as feature_log:
        fit_data, report["fit_capture"] = capture(target, worlds["fit"], feature_log)
        dev_data, report["development_capture"] = capture(target, worlds["development"], feature_log)
        for split in ("fit_capture", "development_capture"):
            if report[split]["unique_16_token_blocks"] < 2:
                raise RuntimeError(f"{split} has a single target continuation block")
        scores = defaultdict(list)
        summary = defaultdict(new_summary)
        fit_receipts = report["fits"]
        with gzip.open(out / "gsf10-development.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as raw:
            for arm in FIT_ARMS:
                start = time.perf_counter()
                projection = Projection(inputs(fit_data[0], arm), arm)
                fit_features = projection(inputs(fit_data[0], arm))
                dev_features = projection(inputs(dev_data[0], arm))
                report["projections"][arm] = {**projection.receipt(), "wall_seconds": time.perf_counter() - start,
                                              "projected_bytes": tensor_bytes(fit_features) + tensor_bytes(dev_features)}
                for seed in REGISTRATION["fit_seeds"]:
                    model, fit_record = fit(target, fit_features, *fit_data[1:], seed)
                    lengths, blocks, cost = matched_anchors(model, dev_features, *dev_data[1:])
                    scores[arm].append(lengths)
                    fit_receipts.append({"arm": arm, **fit_record, "matched_anchor_eval": cost})
                    for idx, world in enumerate(worlds["development"]):
                        log_row(raw, {"kind": "matched_anchors", "root": world["root"], "arm": arm, "seed": seed,
                                      "anchor_cuts": list(CUTS), "acceptance": lengths[idx], "drafts": blocks[idx],
                                      "target_tokens": dev_data[2][idx].tolist()})
                    if arm not in PRIMARY_ARMS:
                        continue
                    with torch.no_grad():
                        for k in BLOCK_LENGTHS:
                            warm = worlds["fit"][0]
                            ordinary(target, warm)
                            speculative(target, warm, model, arm, projection, k)
                            for idx, world in enumerate(worlds["development"]):
                                trajectory = identity([world["root"], arm, seed, k])
                                order = "ar_first" if idx % 2 == 0 else "spec_first"
                                if order == "ar_first":
                                    ar = ordinary(target, world)
                                spec = speculative(target, world, model, arm, projection, k, feature_log, trajectory)
                                if order == "spec_first":
                                    ar = ordinary(target, world)
                                parity = ar["ids"] == spec["ids"]
                                log_row(raw, {"kind": "paired", "root": world["root"], "trajectory": trajectory,
                                              "arm": arm, "seed": seed, "k": k, "order": order, "parity": parity,
                                              "ordinary": ar, "speculative": spec})
                                if not parity:
                                    raise AssertionError(f"greedy mismatch in {trajectory}")
                                aggregate(summary[(arm, k)], ar, spec)
    report["measurements"] = [{"arm": arm, "k": k, **value} for (arm, k), value in summary.items()]
    report["weights_unchanged"] = target.gym.weight_hash(target.model) == target.spec["trained_state_sha256"]
    assert report["weights_unchanged"]
    write_json(out / "gsf10-evalmath-input.json", pilot_inputs(worlds["development"], scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gate = args.out / "gsf10-parity.json"
    parity = json.loads(gate.read_text(encoding="utf-8"))
    if not (parity["status"] == "passed" and parity["registration_sha256"] == digest(REGISTRATION_PATH)
            and parity["target"] == REGISTRATION["gsf10"]):
        raise RuntimeError("The registered GSF-10 Stage 0 gate is required before fitting")
    report = {"status": "failed", "runtime": configure_cpu(), "parity_receipt_sha256": digest(gate),
              "fits": [], "projections": {}, "confirmation_created": False}
    try:
        target = NativeTarget(args.source, args.checkpoint)
        run(target, args.out, report)
        report["status"] = "development_complete"
    finally:
        write_json(args.out / "gsf10-pilot.json", report)


if __name__ == "__main__":
    main()
