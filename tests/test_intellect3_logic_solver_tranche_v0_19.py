import json

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_19 import solve_zebra_puzzle


def test_zebra_puzzle_solves_three_house_paraphrased_constraints() -> None:
    question = """There are 3 houses, numbered 1 to 3 from left to right.
 - Each person has a unique name: `Arnold`, `Peter`, `Eric`
 - They all have a unique favorite flower: `carnations`, `lilies`, `daffodils`
 - The people are of nationalities: `dane`, `swede`, `brit`
 - Everyone has a favorite smoothie: `cherry`, `watermelon`, `desert`
## Clues:
1. Eric is somewhere to the left of Arnold.
2. The Watermelon smoothie lover is the person who loves a carnations arrangement.
3. The person who loves the boquet of lilies is directly left of the British person.
4. Arnold is the person who likes Cherry smoothies.
5. Peter is directly left of the person who likes Cherry smoothies.
6. Eric and the Swedish person are next to each other.
```json
{'header': ['House', 'Name', 'Flower', 'Nationality', 'Smoothie'], 'rows': []}
```"""
    result = json.loads(solve_zebra_puzzle(question).split("```json\n", 1)[1].split("\n```", 1)[0])
    assert result["rows"] == [
        ["1", "Eric", "carnations", "dane", "watermelon"],
        ["2", "Peter", "lilies", "swede", "desert"],
        ["3", "Arnold", "daffodils", "brit", "cherry"],
    ]
