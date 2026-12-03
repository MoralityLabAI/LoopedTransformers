import json

import numpy as np
import pytest

from research_gym.isp02.atlas import (
    Products,
    analyze,
    from_jacobians,
    from_jvp,
    load_products,
    reach,
    save_products,
)


def shift(n, weak=24):
    matrix = np.zeros((n, n))
    for i in range(n - 1):
        matrix[i + 1, i] = 2. ** (-weak if (i + 1) % 4 == 0 else -1)
    return matrix


def test_precision_and_restored_coefficient_cost():
    matrix = shift(16)
    ranks = []
    for precision in ("float32", "float64"):
        p = from_jacobians(matrix, np.eye(16)[0], 15, kind="frozen_jacobian", precision=precision)
        report = analyze(p, readout=np.eye(16), target=np.eye(16)[-1], coefficient_bits=64)
        ranks.append(report["raw"]["rank"])
        assert report["column_normalized"]["rank"] == 16
        assert report["reach"]["candidate_log2_coefficient_linf"] == 84
        assert not report["reach"]["candidate_within_budget"]
        assert report["reach"]["raw_replay_residual"] == 0
    assert ranks == [4, 8]


def test_input_rounding_is_irrecoverable():
    p = from_jacobians(shift(8, 160), np.eye(8)[0], 7, kind="frozen_jacobian", precision="float32")
    report = analyze(p)
    assert report["column_normalized"]["rank"] == 4
    assert not reach(p, np.eye(8), np.eye(8)[-1])["numerically_in_span"]


def test_ordered_products_do_not_reuse_first_jacobian():
    j0 = np.array([[1., 2.], [0., 1.]])
    j1 = np.array([[1., 0.], [3., 1.]])
    v = np.array([0., 1.])
    p = from_jacobians(np.stack([j0, j1]), v, 2, kind="trajectory_tangent")
    assert np.array_equal(p.raw[:, 2], j1 @ j0 @ v)
    assert not np.array_equal(p.raw[:, 2], j0 @ j0 @ v)
    assert np.allclose(p.unit * np.exp2(p.log2_scales), p.raw)


def test_jvp_adapter_matches_dense():
    matrix = shift(5)
    dense = from_jacobians(matrix, np.eye(5)[0], 4, kind="frozen_jacobian")
    captured = from_jvp(lambda _, v: matrix @ v, np.eye(5)[0], 4, kind="frozen_jacobian")
    assert np.array_equal(captured.raw, dense.raw)
    assert np.array_equal(captured.log2_scales, dense.log2_scales)


def test_capture_roundtrip_and_overwrite_guard(tmp_path):
    products = from_jacobians(np.eye(2), [1., 0], 3, kind="frozen_jacobian")
    path = tmp_path / "capture.npz"
    provenance = {"root_id": "example", "source": "unit test", "evidence_class": "synthetic diagnostic"}
    digest = save_products(path, products, provenance=provenance)
    loaded, meta = load_products(path)
    assert len(digest) == 64 and meta["root_id"] == "example"
    assert np.array_equal(loaded.unit, products.unit)
    with pytest.raises(FileExistsError):
        save_products(path, products, provenance=provenance)
    assert json.dumps(analyze(loaded), allow_nan=False)


@pytest.mark.parametrize("bad", [np.array([[np.nan]]), np.array([[np.inf]]), np.array([[1j]])])
def test_rejects_nonreal_or_nonfinite_operator(bad):
    with pytest.raises(ValueError):
        from_jacobians(bad, [1], 1, kind="frozen_jacobian")


def test_subnormal_source_keeps_direction():
    source = np.array([np.nextafter(np.float32(0), np.float32(1)), 0], dtype=np.float32)
    p = from_jacobians(np.eye(2), source, 1, kind="frozen_jacobian", precision="float32")
    assert np.array_equal(p.unit[:, 0], [1., 0])
    assert p.log2_scales[0] == -149


def test_rank_matched_controls_deterministic():
    p = from_jacobians(np.zeros((4, 4)), [1, 0, 0, 0], 3, kind="frozen_jacobian")
    first = analyze(p, readout=np.eye(4), target=[0, 0, 0, 1])
    second = analyze(p, readout=np.eye(4), target=[0, 0, 0, 1])
    assert first == second
    assert first["random_rank_matched_controls"]["rank"] == 1


def test_invalid_capture_scales_rejected(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, raw=np.eye(2), unit=np.eye(2), log2_scales=[np.nan, 0], metadata=np.asarray("{}"))
    with pytest.raises(ValueError):
        load_products(path)


def test_jvp_complex_output_and_fp32_overflow_are_rejected():
    with pytest.raises(ValueError, match="finite real"):
        from_jvp(lambda _, v: v.astype(complex) + 1j, [1., 0], 1, kind="frozen_jacobian")
    with pytest.raises(ValueError, match="precision"):
        from_jvp(lambda _, v: v, [1e100, 0], 0, kind="frozen_jacobian", precision="float32")
    with pytest.raises(ValueError, match="precision"):
        from_jvp(lambda _, v: v.astype(float) * 1e100, [1., 0], 1,
                 kind="frozen_jacobian", precision="float32")


@pytest.mark.parametrize("direction,scale,precision", [([1., 0.], -np.inf, "float64"),
    ([0., 0.], 0., "float64"), ([2., 0.], 0., "float64"), ([1., 0.], 0., "float32")])
def test_inconsistent_capture_cannot_claim_free_reach(tmp_path, direction, scale, precision):
    metadata = {"schema_version": 1, "kind": "frozen_jacobian", "precision": precision,
                "root_id": "bad", "source": "counterexample", "evidence_class": "synthetic"}
    path = tmp_path / "bad.npz"
    np.savez(path, raw=np.zeros((2, 1)), unit=np.asarray(direction)[:, None],
             log2_scales=[scale], metadata=np.asarray(json.dumps(metadata)))
    with pytest.raises(ValueError):
        load_products(path)


def test_direct_products_validates_and_freezes_arrays():
    with pytest.raises(ValueError, match="zero-scale"):
        Products(np.zeros((2, 1)), np.array([[1.], [0.]]), np.array([-np.inf]),
                 "frozen_jacobian", "float64")
    products = from_jacobians(np.eye(2), [1., 0], 1, kind="frozen_jacobian")
    with pytest.raises(ValueError):
        products.unit[0, 0] = 0


def test_complex_scales_rejected_before_cast(tmp_path):
    metadata = {"schema_version": 1, "kind": "frozen_jacobian", "precision": "float64",
                "root_id": "bad", "source": "counterexample", "evidence_class": "synthetic"}
    path = tmp_path / "complex-scales.npz"
    np.savez(path, raw=np.array([[1.], [0.]]), unit=np.array([[1.], [0.]]),
             log2_scales=np.array([1j]), metadata=np.asarray(json.dumps(metadata)))
    with pytest.raises(ValueError, match="real numeric"):
        load_products(path)
