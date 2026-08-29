import ast
import re

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_16 import solve_goods_exchange


def test_goods_exchange_executes_name_item_and_item_owner_swaps() -> None:
    question = """Initial ownership:
Alice owned the red book.
Bob owned the blue watch.
Cara owned the green cup..
Alice and Bob swapped their items
The owners of red book and green cup exchanged these items
The person who had blue watch exchanged items with Cara
Bob really liked red book
"""
    block = re.search(r"```python\n(.*?)\n```", solve_goods_exchange(question), re.DOTALL)
    assert block is not None
    assert dict(ast.literal_eval(block.group(1))) == {
        "Alice": "red book", "Bob": "green cup", "Cara": "blue watch",
    }
