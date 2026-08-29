import json

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_14 import solve_arrow_maze


def test_arrow_maze_covers_all_eight_rays_from_center() -> None:
    question = '''Complete this arrow maze:
[
  ["↖", "↑", "↗"],
  ["←", "8", "→"],
  ["↙", "↓", "↘"]
]'''
    grid = json.loads(solve_arrow_maze(question))
    assert grid == [
        ["↖", "↑", "↗"],
        ["←", "8", "→"],
        ["↙", "↓", "↘"],
    ]
