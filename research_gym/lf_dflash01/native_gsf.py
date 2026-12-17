"""Cache and capture adapter for the hash-pinned GSF-10 causal target."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
import types

import torch


REGISTRATION_PATH = Path(__file__).with_name("native_registration.json")
REGISTRATION = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
BLOCK_LENGTHS = REGISTRATION["block_lengths"]
ATOL = REGISTRATION["logit_atol"]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def cache_tensors(cache):
    return (tensor for pair in cache or () for tensor in pair)


def configure_cpu():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("Use the cached CPU-only PyTorch build")
    return {"torch": torch.__version__, "device": "cpu", "intraop": torch.get_num_threads(),
            "interop": torch.get_num_interop_threads()}


@dataclass
class Work:
    forward_calls: int = 0
    token_block_visits: int = 0
    provisional_token_block_visits: int = 0
    discarded_token_block_visits: int = 0
    target_prefix_kv_read_bytes: int = 0
    target_kv_write_bytes: int = 0
    rollback_read_bytes: int = 0
    rollback_write_bytes: int = 0
    capture_read_bytes: int = 0
    capture_write_bytes: int = 0
    draft_cache_read_bytes: int = 0
    draft_feature_read_bytes: int = 0
    draft_projection_write_bytes: int = 0
    draft_linear_flops: int = 0
    peak_provisional_cache_bytes: int = 0
    forward_seconds: float = 0.0
    capture_seconds: float = 0.0
    rollback_seconds: float = 0.0
    draft_seconds: float = 0.0


@dataclass(frozen=True)
class Prefix:
    tokens: tuple
    logits: torch.Tensor
    cache: tuple
    features: tuple = ()


class NativeTarget:
    def __init__(self, source, checkpoint):
        self.spec = REGISTRATION["gsf10"]
        if digest(source) != self.spec["source_sha256"]:
            raise ValueError("GSF-10 source hash mismatch")
        if digest(checkpoint) != self.spec["checkpoint_sha256"]:
            raise ValueError("GSF-10 checkpoint file hash mismatch")
        self.gym = types.ModuleType("pinned_gsf10")
        exec(compile(source.read_bytes(), "pinned_gsf10/gym.py", "exec"), self.gym.__dict__)
        self.model = self.gym.Target().to(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        if self.gym.weight_hash(self.model) != self.spec["trained_state_sha256"]:
            raise ValueError("GSF-10 checkpoint does not match training receipt")
        self.loops = self.gym.LOOPS
        self.context = self.gym.MAX_POS
        self.vocab = self.gym.VOCAB

    @contextmanager
    def capture_visits(self, output, work):
        def capture(_module, _inputs, result):
            started = time.perf_counter()
            feature = result[0][0, -1].detach().clone()
            output.append(feature)
            size = tensor_bytes(feature)
            work.capture_read_bytes += size
            work.capture_write_bytes += size
            work.capture_seconds += time.perf_counter() - started

        handle = self.model.block.register_forward_hook(capture)
        try:
            yield
        finally:
            handle.remove()

    def forward(self, ids, cache, work, *, capture=False, provisional=False):
        offset = 0 if cache is None else cache[0][0].shape[1]
        if not ids or len(ids) + offset > self.context:
            raise ValueError("tokens exceed GSF-10 context or are empty")
        features = []
        tokens = torch.tensor([ids], device="cpu", dtype=torch.long)
        started = time.perf_counter()
        if capture:
            if provisional:
                raise ValueError("cannot capture features from unverified tokens")
            with self.capture_visits(features, work):
                logits, updated = self.model(tokens, cache)
        else:
            logits, updated = self.model(tokens, cache)
        work.forward_seconds += time.perf_counter() - started
        work.forward_calls += 1
        visits = len(ids) * self.loops
        work.token_block_visits += visits
        work.target_prefix_kv_read_bytes += sum(map(tensor_bytes, cache_tensors(cache)))
        written = sum(map(tensor_bytes, cache_tensors(updated)))
        work.target_kv_write_bytes += written
        if provisional:
            work.provisional_token_block_visits += visits
            work.peak_provisional_cache_bytes = max(work.peak_provisional_cache_bytes, written)
        return logits[0, -1], updated, tuple(features)

    def prefill(self, ids, work, *, capture=False):
        scores, cache, features = self.forward(ids, None, work, capture=capture)
        return Prefix(tuple(ids), scores[-1], cache, features)

    def append(self, prefix, token, work, *, capture=False):
        scores, cache, features = self.forward((token,), prefix.cache, work, capture=capture)
        return Prefix((*prefix.tokens, token), scores[0], cache, features)

    def verify(self, anchor, proposal, remaining, work, eos=None):
        """Check proposals after the verified anchor in one native target call."""
        if remaining < 1 or remaining > self.context - len(anchor.tokens):
            raise ValueError("invalid generation budget")
        proposal = tuple(proposal[:remaining])
        if proposal:
            scores, provisional, _ = self.forward(proposal, anchor.cache, work, provisional=True)
            predictions = torch.cat((anchor.logits.unsqueeze(0), scores)).argmax(-1).tolist()
        else:
            predictions = [int(anchor.logits.argmax())]
            provisional = anchor.cache
        accepted = 0
        for proposed, prediction in zip(proposal, predictions):
            if proposed != prediction:
                break
            accepted += 1
            if proposed == eos:
                break
        emitted = list(proposal[:accepted])
        work.discarded_token_block_visits += (len(proposal) - accepted) * self.loops
        committed = anchor
        if accepted:
            cache = provisional
            if accepted < len(proposal):
                started = time.perf_counter()
                cache = self.gym.crop(provisional, len(anchor.tokens) + accepted)
                size = sum(map(tensor_bytes, cache_tensors(cache)))
                work.rollback_read_bytes += size
                work.rollback_write_bytes += size
                work.rollback_seconds += time.perf_counter() - started
            committed = Prefix((*anchor.tokens, *emitted), scores[accepted - 1], cache)
        if len(emitted) < remaining and (not emitted or emitted[-1] != eos):
            correction = predictions[accepted]
            committed = self.append(committed, correction, work)
            emitted.append(correction)
        return committed, {"proposal": list(proposal), "predictions": predictions,
                           "accepted": accepted, "emitted": emitted}


def cache_equal(actual, expected):
    assert len(actual) == len(expected)
    for left, right in zip(cache_tensors(actual), cache_tensors(expected), strict=True):
        torch.testing.assert_close(left, right, atol=ATOL, rtol=0)


def causal_parity(target, receipt):
    work = Work()
    ids = (4, 7, 8, 5, 2, 2, 9, 6, 3, 9, 1, 10, 4, 7, 3, 0)
    plain = target.prefill(ids, work)
    anchor = target.prefill(ids, work, capture=True)
    torch.testing.assert_close(plain.logits, anchor.logits, atol=0, rtol=0)
    cache_equal(plain.cache, anchor.cache)
    assert len(anchor.features) == 4 and all(v.shape == (32,) for v in anchor.features)
    assert len({tensor_hash(v) for v in anchor.features}) == 4
    before = [tensor_hash(t) for t in cache_tensors(anchor.cache)]
    greedy = []
    state = anchor
    max_error = 0.0
    for _ in range(max(BLOCK_LENGTHS) + 1):
        choice = int(state.logits.argmax())
        greedy.append(choice)
        state = target.append(state, choice, work)
        cold = target.prefill(state.tokens, work)
        torch.testing.assert_close(state.logits, cold.logits, atol=ATOL, rtol=0)
        assert int(state.logits.argmax()) == int(cold.logits.argmax())
        max_error = max(max_error, float((state.logits - cold.logits).abs().max()))
    for k in BLOCK_LENGTHS:
        for mismatch in range(k + 1):
            proposal = greedy[:k]
            if mismatch < k:
                proposal[mismatch] = (proposal[mismatch] + 1) % target.vocab
            batch, _, _ = target.forward(proposal, anchor.cache, work, provisional=True)
            serial = anchor
            for index, proposed in enumerate(proposal):
                serial = target.append(serial, proposed, work)
                torch.testing.assert_close(batch[index], serial.logits, atol=ATOL, rtol=0)
                assert int(batch[index].argmax()) == int(serial.logits.argmax())
                max_error = max(max_error, float((batch[index] - serial.logits).abs().max()))
            committed, row = target.verify(anchor, proposal, k + 1, work)
            assert row["accepted"] == mismatch and row["emitted"] == greedy[:mismatch + 1]
            rebuilt = target.prefill(committed.tokens, work)
            cache_equal(committed.cache, rebuilt.cache)
            assert all(t.untyped_storage().nbytes() == tensor_bytes(t) for t in cache_tensors(committed.cache))
            receipt["rounds"].append({"case": "full" if mismatch == k else "mismatch", "k": k, **row})

    for name, proposal, cap, eos in (("sequence_cap", greedy, 2, None),
                                     ("external_eos", greedy, 16, greedy[0]),
                                     ("external_eos_correction", [(greedy[0] + 1) % target.vocab], 16, greedy[0])):
        committed, row = target.verify(anchor, proposal, cap, work, eos=eos)
        expected = greedy[:2] if eos is None else greedy[:1]
        assert row["emitted"] == expected
        cache_equal(committed.cache, target.prefill(committed.tokens, work).cache)
        receipt["rounds"].append({"case": name, **row})
    boundary = target.prefill((ids * 4)[:-1], work)
    end, row = target.verify(boundary, [int(boundary.logits.argmax())] * 16, 1, work)
    assert len(end.tokens) == target.context and len(row["emitted"]) == 1
    receipt["rounds"].append({"case": "context_boundary", **row})
    try:
        target.append(end, 1, work)
    except ValueError:
        pass
    else:
        raise AssertionError("context overflow accepted")
    # This tokenizer has no pad symbol. Trim by declared length before native prefill.
    padded = torch.tensor([[*ids, -1, -1]], device="cpu")
    unpadded = target.prefill(padded[0, :len(ids)].tolist(), work)
    torch.testing.assert_close(unpadded.logits, anchor.logits, atol=0, rtol=0)
    assert int(torch.tensor([0.0, 1.0, 1.0], device="cpu").argmax()) == 1
    assert [tensor_hash(t) for t in cache_tensors(anchor.cache)] == before
    assert target.gym.weight_hash(target.model) == target.spec["trained_state_sha256"]
    receipt.update(status="passed", greedy=greedy, logit_max_abs_error=max_error,
                   feature_hashes=[tensor_hash(t) for t in anchor.features],
                   target_cache_hashes=before, work=asdict(work),
                   padding="trimmed before prefill", eos="external stop boundary", tie_break="lowest token ID")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = {"stage": 0, "status": "failed", "rounds": [], "logit_atol": ATOL,
               "registration_sha256": digest(REGISTRATION_PATH), "implementation_sha256": digest(Path(__file__))}
    try:
        started = time.perf_counter()
        receipt["runtime"] = configure_cpu()
        target = NativeTarget(args.source, args.checkpoint)
        receipt["target"] = target.spec
        receipt["cold_start_seconds"] = time.perf_counter() - started
        with torch.no_grad():
            causal_parity(target, receipt)
    finally:
        write_json(args.receipt, receipt)


if __name__ == "__main__":
    main()
