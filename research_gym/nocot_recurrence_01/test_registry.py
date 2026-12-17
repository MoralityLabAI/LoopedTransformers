"""Checks that registration cannot silently broaden or mutate a capture."""

import pytest

from .registry import registration_for


def test_unknown_native_backend_cannot_borrow_a_prefix():
    with pytest.raises(ValueError, match="unregistered gym"):
        registration_for("dg_nonexistent", eval_case_count=32)


def test_adapter_mutation_cannot_change_later_registration():
    first = registration_for("dg_native_aleph", eval_case_count=32)
    first["arms"].clear()
    second = registration_for("dg_native_aleph", eval_case_count=32)
    assert len(second["arms"]) == 5


def test_memory_delay_control_requires_its_own_protocol():
    with pytest.raises(ValueError, match="unregistered gym"):
        registration_for("bpd_ncg02", eval_case_count=32)
