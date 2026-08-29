import json

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_18 import solve_wordscapes


def test_wordscapes_places_subsegments_and_crossing_words() -> None:
    question = """Complete this crossword grid:
across words: time
down words: urs,tchi,spit,jete
Puzzle (X=letter position, 0=empty):
X X X X
X X X X
X X X X
X X X X
"""
    assert json.loads(solve_wordscapes(question)) == [
        ["s", "t", "u", "j"],
        ["p", "c", "r", "e"],
        ["i", "h", "s", "t"],
        ["t", "i", "m", "e"],
    ]
