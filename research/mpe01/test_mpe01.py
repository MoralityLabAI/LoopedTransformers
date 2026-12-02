from dataclasses import replace
from hashlib import sha256
import json

import pytest
import torch

from .aleph import bind_sites, sparse_auxiliary
from .experiment import DEPTH, frozen_splits
from .export_data import export, records
from .geometry import Schedule, centered_cka, certify_policy, masked_scores
from .model import LoopedTransformer
from .tasks import TASKS, rollout, verified


@pytest.mark.parametrize("n", (4, 48))
def test_cka_matches_standardized_gram_and_gradient(n):
    generator = torch.Generator().manual_seed(37)
    x = torch.randn(n, 5, generator=generator, requires_grad=True)
    y = torch.cat((torch.randn(n, 3, generator=generator), torch.ones(n, 1)), dim=1)
    hx = x - x.mean(0)
    target = y[:, :3]
    hy = (target - target.mean(0)) / target.std(0, unbiased=False)
    g, k = hx @ hx.T, hy @ hy.T
    expected = (g * k).sum() / (g.norm() * k.norm() + 1e-8)
    actual = centered_cka(x, y)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])
    assert centered_cka(x, torch.zeros_like(y)).item() == 0


def test_masking_does_not_pool_across_operations():
    x = torch.arange(8, dtype=torch.float32).reshape(4, 2, 1).requires_grad_()
    y = x.detach().clone()
    active = torch.tensor([[True, False], [True, True], [True, False], [True, True]])
    op = torch.tensor([0, 0, 1, 1])
    y[~active] = 100
    scores = masked_scores(x, y, op, active)
    assert len(scores) == 2
    torch.testing.assert_close(torch.stack(scores), torch.ones(2))
    torch.stack(scores).sum().backward()
    assert not x.grad[~active].any()


def test_adaptive_withdrawal_is_irreversible_and_window_is_bounded():
    adaptive = Schedule(100, adaptive=True)
    fixed = Schedule(100)
    assert adaptive.coefficient(4) == 0
    assert adaptive.coefficient(5) == 2
    for _ in range(20):
        adaptive.update(1)
    assert adaptive.coefficient(25) == 0
    for _ in range(100):
        adaptive.update(0)
    assert adaptive.coefficient(50) == 0
    assert fixed.coefficient(59) == 2
    assert fixed.coefficient(60) == 0


@pytest.fixture(scope="module")
def split():
    torch.set_num_threads(1)
    return frozen_splits(TASKS)


def test_frozen_roots_and_independent_trajectory_checks(split):
    cases, manifest = split
    for task, partitions in cases.items():
        roots = [{row.root for row in partition} for partition in partitions.values()]
        assert sum(map(len, roots)) == len(set.union(*roots))
        assert len({r["sha256"] for r in manifest[task].values()}) == 3
        train = partitions["train"][:36]
        traces = [rollout(case) for case in train]
        assert all(verified(case, t) for case, t in zip(train, traces))
        assert all(not verified(case, replace(t, observations=t.observations[:-1] + (999,)))
                   for case, t in zip(train, traces))
        counts = certify_policy(traces)
        assert counts["classes"] < counts["states"]
        assert counts["transitions"] == counts["classes"]


def test_capture_and_run_to_extra_depth():
    model = LoopedTransformer(3, 13)
    x = torch.ones(2, 3, dtype=torch.long)
    _, clean = model(x, DEPTH + 2)
    _, noise = model(x, DEPTH, torch.ones(2, 1, 32))
    assert len(clean) == DEPTH + 2 and len(noise) == DEPTH
    torch.testing.assert_close(noise[0][:, 1:], clean[0][:, 1:])
    torch.testing.assert_close((noise[0][:, :1] - clean[0][:, :1]).norm(dim=-1), clean[0][:, :1].norm(dim=-1))


def test_gdk_export_and_sparse_alignment(tmp_path, split):
    path = tmp_path / "export"
    manifest = export(path)
    jsonl = [path / "sft.jsonl", path / "concept-annotations.jsonl"]
    data, annotations = [[json.loads(r) for r in p.read_text().splitlines()] for p in jsonl]
    for p in jsonl:
        assert sha256(p.read_bytes()).hexdigest() == manifest["artifacts"][p.name]
    excluded = {c.root for p in split[0].values() for name in ("dev", "confirm") for c in p[name]}
    assert len(data) == len(annotations) == manifest["rows"] == 1634
    for row, annotation in zip(data, annotations):
        assert row["id"] == annotation["id"]
        assert row["root"] not in excluded and row["verification"]["passed"]
        assert row["messages"][-1]["role"] == "assistant" and not row["training_ready"]
    row, annotation = records(split[0]["modular"]["train"][0])
    prompt = row["messages"][1]["content"]
    rendered = "USER\n" + prompt + "\nASSISTANT\n"
    offsets = [(i, i + 1) for i in range(len(rendered))]
    bound = bind_sites(row, annotation, rendered, 5, offsets)
    hidden = torch.randn(2, len(rendered), 6, requires_grad=True)
    sparse_auxiliary(hidden, [bound, bound]).backward()
    inactive = sorted(set(range(len(rendered))) - {i for i, _, _ in bound})
    assert not hidden.grad[:, inactive].any()
    assert hidden.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="truncated"):
        bind_sites(row, annotation, rendered, 5, offsets[:6])
