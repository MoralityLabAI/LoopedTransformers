import json

import numpy as np
import pytest
import torch

from research_gym.akc import capsules, fixtures, learning, transport
from research_gym.akc.evaluation import causal


def test_commitment_and_compositions():
    spec = fixtures.registration()
    worlds = fixtures.split_worlds(spec)
    assert fixtures.manifest(worlds) == json.loads((fixtures.REG_DIR / "splits.json").read_bytes())
    for parts in worlds.values():
        all_worlds = [w for rows in parts.values() for w in rows]
        assert len(set(w.root for w in all_worlds)) == len(all_worlds)
        for part, rows in parts.items():
            assert all(w.composition == (part == "composition") for w in rows)


def test_exact_oracles():
    from research_gym.ink_fp_audit_01.core import roots
    for seed in range(10):
        w = fixtures.make_world("pointer_chase", seed)
        assert fixtures.oracle(w.family, w.problem) == roots(seed, 1)[0]["answer"]
    p = dict(domains=[15]*4, edges=[(0, 2, (1, 2, 4, 8))], node=0, value=3, readout=2)
    assert fixtures.oracle("boundary_factor", p) == 8
    assert fixtures.oracle("boolean_repair", dict(start=0, clause=2, forbidden=3, parity=1)) == 2


def test_transport_on_unseen_affine_pairs():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(100, 6))
    q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    y = 2*x @ q + 3
    spec = fixtures.registration()
    for method, atol in (("scaled", 1e-9), ("pca", 0.005), ("ridge", 0.03)):
        c = transport.fit(x[:64], y[:64], method, spec)
        z = transport.apply(c, x[64:])
        np.testing.assert_allclose(z, y[64:], atol=atol)
        assert transport.retrieval(z, y[64:])["mrr"] == 1.
    c = transport.fit(x[:64], y[:64], "local", spec)
    np.testing.assert_allclose(transport.apply(c, x[:1]), y[:1], atol=1e-6)


def test_tied_ranks_and_familywise_null():
    z = np.zeros((20, 3))
    assert transport.retrieval(z, z)["recall10"] == 0.5
    rng = np.random.default_rng(31)
    a, b = rng.normal(size=(24, 3)), rng.normal(size=(24, 3))
    pairs = [(a, b), (b, b)]
    all_scores = transport.calibrate(pairs, 39, np.random.default_rng(1))
    alone = transport.calibrate(pairs[:1], 39, np.random.default_rng(1))
    assert all_scores[0]["p_max"] >= alone[0]["p_max"]
    assert all_scores[1]["p_max"] == 1/40


def test_swaps_and_content_address(tmp_path):
    spec = fixtures.registration()
    family = "boolean_repair"
    anchor = learning.batch([fixtures.make_world(family, s) for s in range(32)])
    test = learning.batch([fixtures.make_world(family, s) for s in range(64, 96)])
    torch.manual_seed(22)
    net = learning.Reasoner(anchor.x.shape[1], 64, spec)
    _, raw, codec, wire = causal(net, net, anchor, test, spec, np.random.default_rng(1))
    assert raw["predictions"]["self_swap"] == raw["predictions"]["untouched"]
    assert raw["predictions"]["donor_self"] == net(test.x).argmax(1).tolist()
    assert wire.nbytes == len(test.x)*spec["rank"]*2
    from research_gym.akc.evaluation import export_route
    store = capsules.Store(tmp_path)
    cid, req = export_route(store, net, net, test, codec, wire, raw, {"family": family, "route": "iteration", "seed": 22}, {})
    assert req["name"] == "remember_memory"
    assert capsules.replay(store, cid, test.worlds, spec)["prediction"] == raw["predictions"]["pca"]
    with pytest.raises(ValueError, match="scope"):
        capsules.replay(store, cid, test.worlds[::-1], spec)
    (tmp_path / cid).write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        store.get(cid)


def test_teacher_uses_fixed_inky_model(monkeypatch):
    from research_gym.ink_fp_audit_01 import tinker_remote
    monkeypatch.setenv("TINKER_API_KEY", "fixture")
    monkeypatch.setattr(tinker_remote, "sample", lambda key, payload: payload)
    w = fixtures.make_world("pointer_chase", 10)
    assert capsules.teacher_rollout(w)["model"] == tinker_remote.MODEL


def test_export_split_custody():
    worlds = fixtures.split_worlds(fixtures.registration())["pointer_chase"]
    with pytest.raises(ValueError, match="training world"):
        list(capsules.training_records(worlds["retrieval"][:1]))
    row, = capsules.training_records(worlds["train"][:1])
    assert row["training_ready"] is False and row["split"] == "train"
