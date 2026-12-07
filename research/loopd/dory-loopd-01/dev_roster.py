"""Create a fixed, public development roster for the Dory decoder pilot."""
import json
from pathlib import Path

prompts = [
    ("reason", "A box has 3 red and 2 blue balls. If one red ball is removed, how many balls remain? Explain briefly."),
    ("reason", "Mira is older than Kai, and Kai is older than Luz. Who is youngest?"),
    ("reason", "A train leaves at 9:20 and travels for 45 minutes. When does it arrive?"),
    ("reason", "A meeting has six people. Each person shakes hands once with every other person. How many handshakes occur?"),
    ("reason", "If all roses are flowers and some flowers fade quickly, can we conclude that all roses fade quickly?"),
    ("reason", "Three switches control three lamps in another room. Suggest one way to identify the switches with one visit."),
    ("code", "Write a Python function that returns the factorial of a nonnegative integer."),
    ("code", "Write a Python function to check whether a string is a palindrome."),
    ("code", "In JavaScript, return the unique values of an array in their original order."),
    ("code", "Write SQL to count orders for each customer, including customers with no orders."),
    ("code", "Explain what a Python context manager does in one paragraph."),
    ("code", "Write a function to merge two sorted integer lists."),
    ("code", "Find the bug: for i in range(len(items)): items.pop(i)."),
    ("math", "Solve 7x + 5 = 33."),
    ("math", "Compute 17 times 24 using a clear intermediate step."),
    ("math", "What is the probability of rolling an even number on a fair six-sided die?"),
    ("math", "Find the derivative of x squared plus 3x."),
    ("math", "Convert three quarters to a decimal and a percentage."),
    ("math", "A rectangle has area 48 and width 6. Find its perimeter."),
    ("structured", "Return valid JSON with keys name and score for a player named Ada with score 12."),
    ("structured", "Give a two-column Markdown table of the first three positive integers and their squares."),
    ("structured", "Output a YAML list containing red, green, and blue."),
    ("structured", "Write a CSV header and one row for a book title and publication year."),
    ("structured", "Give three numbered steps to make a cup of tea."),
    ("structured", "Return an XML element named city containing the text Taipei."),
    ("prose", "Write a short description of a rainy morning at a train station."),
    ("prose", "Describe a quiet library in two sentences."),
    ("prose", "Write an encouraging note to someone learning to cook."),
    ("prose", "Describe how a seed becomes a plant for a young reader."),
    ("prose", "Invent a brief opening line for a mystery set on an island."),
    ("prose", "Summarize the benefits of taking a short walk during a workday."),
    ("prose", "Write a polite email asking to reschedule a meeting."),
]
assert len(prompts) == 32 and len({p for _, p in prompts}) == 32
rows = []
for i, (category, prompt) in enumerate(prompts):
    rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    for spec in ([False, True] if i % 2 == 0 else [True, False]):
        rows.append(dict(id=f"{category}-{i:02d}", prompt=rendered, tokens=16, spec=spec, width=3))
Path(__file__).with_name("development.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
