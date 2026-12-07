"""Direct A Stage 0 audit against the pinned FP32 CPU runner."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from native_gsf import BLOCK_LENGTHS, configure_cpu, digest, tensor_bytes, tensor_hash, write_json


PIN = {
    "checkpoint_sha256": "2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8",
    "tokenizer_sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "fixture_sha256": "90ebbeed45b4f28428283b01bfe4d02e2063b5a4fed59a0b84216e981a7dd716",
    "engine_sha256": "392eb40688907931c66cf7e1908e9ab2d80b77f8d568cf056099dd8b167273d4",
    "bindings_sha256": "490ac38d56d80227005a5b394721e3c088a41a783d2d4a61b434be98d83b2cec",
}
ATOL = 0.0005
PROMPT = (504, 3575, 282, 4649, 314)


def load_runner(source):
    for name, key in (("engine.py", "engine_sha256"), ("native_backend.py", "bindings_sha256")):
        if digest(source / name) != PIN[key]:
            raise ValueError(f"Direct A source hash mismatch: {name}")
    sys.path.insert(0, str(source))
    import engine
    return engine


def suffix(engine, model, ids, past, *, capture=False):
    """Extend one row with causal attention and a fresh KV bank per logical visit."""
    tokens = torch.tensor([ids], dtype=torch.long, device="cpu")
    model.check_ids(tokens)
    start = 0 if past is None else past[0][0].shape[2]
    if start + tokens.shape[1] > model.cfg.context:
        raise ValueError("Direct A context overflow")
    x = model.embed(tokens).float()
    table = engine.rotary_table(model.cfg.width // model.cfg.heads, start, len(ids))
    # Query t may see the committed prefix and current suffix positions <= t.
    mask = torch.arange(start + len(ids))[None, :] <= start + torch.arange(len(ids))[:, None]
    bank, features = [], []
    for visit, physical in enumerate(model.make_schedule()):
        block = model.blocks[physical]
        z = engine.rms(x, block.n1)
        q = engine.rope(engine.linear(z, block.q).view(1, len(ids), block.h, block.k).transpose(1, 2), table)
        k = engine.rope(engine.linear(z, block.kp).view(1, len(ids), block.kv, block.k).transpose(1, 2), table)
        v = engine.linear(z, block.v).view(1, len(ids), block.kv, block.k).transpose(1, 2)
        if past is not None:
            k = torch.cat((past[visit][0], k), dim=2)
            v = torch.cat((past[visit][1], v), dim=2)
        expanded_k = k.repeat_interleave(block.h // block.kv, dim=1)
        expanded_v = v.repeat_interleave(block.h // block.kv, dim=1)
        attention = F.scaled_dot_product_attention(q, expanded_k, expanded_v, attn_mask=mask)
        x = x + engine.linear(attention.transpose(1, 2).reshape_as(x), block.o).float()
        z = engine.rms(x, block.n2)
        x = x + engine.linear(F.silu(engine.linear(z, block.gate)) * engine.linear(z, block.up), block.down).float()
        bank.append((k, v))
        if capture:
            features.append((visit, physical, x[0, -1].clone()))
    logits = F.linear(engine.rms(x, model.norm), model.embed.weight).float()[0]
    return logits, tuple(bank), features


def bank_identity(bank):
    return [tensor_hash(tensor) for pair in bank for tensor in pair]


def assert_logits(actual, expected):
    error = float((actual - expected).abs().max())
    greedy_equal = bool(torch.equal(actual.argmax(-1), expected.argmax(-1)))
    return {"max_abs_error": error, "greedy_equal": greedy_equal,
            "passed": error <= ATOL and greedy_equal,
            "batched_argmax": actual.argmax(-1).tolist(), "serial_argmax": expected.argmax(-1).tolist()}


@torch.inference_mode()
def audit(engine, model, receipt, path):
    started = time.perf_counter()
    serial = model.session(1, len(PROMPT) + max(BLOCK_LENGTHS) + 1)
    ids = torch.tensor([PROMPT], device="cpu")
    ordinary_prefix = serial.advance(ids)[0]
    prefix, bank, features = suffix(engine, model, PROMPT, None, capture=True)
    identity = bank_identity(bank)
    prefix_comparison = assert_logits(prefix[-1], ordinary_prefix)
    receipt.update(prefix_comparison=prefix_comparison, fixture_ids=list(PROMPT), cache_sha256=identity,
                   feature_bytes=sum(tensor_bytes(x) for _, _, x in features),
                   prefix_kv_bytes=sum(tensor_bytes(x) for pair in bank for x in pair))
    receipt["features"] = [{"physical_layer": physical, "visit": visit, "position": len(PROMPT) - 1,
                            "dtype": str(x.dtype), "shape": list(x.shape), "sha256": tensor_hash(x)}
                           for visit, physical, x in features]
    write_json(path, receipt)
    if not prefix_comparison["passed"]:
        raise AssertionError("Direct A prefill differs from ordinary target")
    assert len(features) == 24 and len({p for _, p, _ in features}) == 14
    serial_logits, greedy = [], []
    scores = ordinary_prefix
    for _ in range(max(BLOCK_LENGTHS)):
        next_token = int(scores.argmax())
        greedy.append(next_token)
        scores = serial.advance(torch.tensor([[next_token]], device="cpu"))[0]
        serial_logits.append(scores)
    ordinary_scores = torch.stack(serial_logits)
    receipt["frozen_greedy"] = greedy
    write_json(path, receipt)
    for k in BLOCK_LENGTHS:
        logits, provisional, _ = suffix(engine, model, greedy[:k], bank)
        comparison = assert_logits(logits, ordinary_scores[:k])
        receipt["rounds"].append({"k": k, "case": "full", "candidate_ids": greedy[:k], **comparison})
        write_json(path, receipt)
        if not comparison["passed"]:
            raise AssertionError(f"Direct A native block parity failure at k={k}")
        assert all(torch.equal(old, new[:, :, :len(PROMPT)]) for old_pair, new_pair in zip(bank, provisional, strict=True)
                   for old, new in zip(old_pair, new_pair, strict=True))

    rejected_token = (greedy[1] + 1) % model.cfg.vocab
    logits, provisional, _ = suffix(engine, model, [greedy[0], rejected_token], bank)
    assert int(logits[0].argmax()) == greedy[1]
    copied = tuple((k[:, :, :len(PROMPT) + 1].clone(), v[:, :, :len(PROMPT) + 1].clone())
                   for k, v in provisional)
    correction, restored, _ = suffix(engine, model, [greedy[1]], copied)
    comparison = assert_logits(correction[0], ordinary_scores[1])
    assert comparison["passed"]
    _, expected_cache, _ = suffix(engine, model, [*PROMPT, *greedy[:2]], None)
    max_cache_error = max(float((a - b).abs().max())
                          for aa, bb in zip(restored, expected_cache, strict=True) for a, b in zip(aa, bb, strict=True))
    assert max_cache_error <= ATOL and bank_identity(bank) == identity
    receipt["rounds"].append({"case": "mismatch_rollback", "k": 2, "candidate_ids": [greedy[0], rejected_token],
                              "committed_ids": greedy[:2], "cache_max_abs_error": max_cache_error, **comparison})
    receipt.update(status="passed", audit_seconds=time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = {"stage": 0, "status": "failed", "logit_atol": ATOL, "logit_rtol": 0,
               "rounds": [], "pins": PIN, "implementation_sha256": digest(Path(__file__))}
    try:
        started = time.perf_counter()
        receipt["runtime"] = configure_cpu()
        engine = load_runner(args.runner)
        for path, key in ((args.tokenizer, "tokenizer_sha256"), (args.fixture, "fixture_sha256")):
            if digest(path) != PIN[key]:
                raise ValueError(f"Direct A asset hash mismatch: {key}")
        cfg = engine.Config.aleph_1b()
        receipt["native_config"] = asdict(cfg)
        receipt["schedule"] = list(engine.schedule())
        receipt["last_completed"] = "source_tokenizer_fixture_verified"
        write_json(args.receipt, receipt)
        model = engine.AlephCPU.load(args.checkpoint, PIN["checkpoint_sha256"], cfg=cfg, dtype="fp32")
        receipt["last_completed"] = "checkpoint_verified_and_loaded"
        receipt["cold_start_seconds"] = time.perf_counter() - started
        write_json(args.receipt, receipt)
        audit(engine, model, receipt, args.receipt)
    finally:
        write_json(args.receipt, receipt)


if __name__ == "__main__":
    main()
