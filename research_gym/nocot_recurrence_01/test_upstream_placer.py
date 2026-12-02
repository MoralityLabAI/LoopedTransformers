"""Replay published count fixtures through the exact audited NoCoT placer."""

from pathlib import Path

import pytest

from .lbf21 import import_placer


@pytest.fixture(scope="module")
def placer():
    return import_placer(Path(__file__).parent / "vendor" / "nocot" / "place.py")


@pytest.mark.parametrize("name", ["gpt-6-astra", "gemini-3.8-flash", "gpt-4"])
def test_published_reasoning_count_replay(placer, name):
    counts = {rung: tuple(count) for rung, count in placer.DEMO_COUNTS[name].items()}
    assert abs(placer.place(counts)["display"] - placer.DEMO_PUBLISHED[name]) < 5e-4


def test_published_knowledge_count_replays(placer):
    assert len(placer.NCKI_DEMO) == 2
    for counts, published in placer.NCKI_DEMO.values():
        assert abs(placer.place_ncki(counts)["ncki"] - published) < 5e-3
