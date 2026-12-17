"""Development supplement added after the elementary suite hit 64/64.

This is an exposed-data follow-up, with four fixed arithmetic templates. Each
pair changes one digit, and both oracle answers remain a single digit. It is
not a sealed confirmation set or a population sample of mathematical reasoning.
"""
from __future__ import annotations

import random


def make_stress_fixtures(n: int = 32, seed: int = 912610) -> list[dict]:
    if not 1 <= n <= 64:
        raise ValueError("n must be in 1..64")
    rng = random.Random(seed)
    operations = ("multiply_add_last_digit", "chained_add_subtract",
                  "two_digit_add_tens", "multiply_tens_digit")
    rows, seen = [], set()
    for i in range(n):
        op = operations[i % len(operations)]
        for _ in range(10000):
            if op == "multiply_add_last_digit":
                a, b, c = [rng.randrange(1, 10) for _ in range(3)]
                options = [q for q in range(1, 10) if (a*q+c) % 10 != (a*b+c) % 10]
                q = rng.choice(options)
                clean = f"What is the last digit of ({a} * {b}) + {c}? Reply with one digit."
                corrupt = f"What is the last digit of ({a} * {q}) + {c}? Reply with one digit."
                answers = ((a*b+c) % 10, (a*q+c) % 10)
                source = dict(a=a, b=b, c=c, changed_b=q)
            elif op == "chained_add_subtract":
                a, b, c = [rng.randrange(1, 10) for _ in range(3)]
                if not 0 <= a+b-c <= 9:
                    continue
                q = rng.choice([v for v in range(1, 10) if v != b and 0 <= a+v-c <= 9])
                clean = f"Start at {a}. Add {b}, then subtract {c}. What number remains? Reply with one digit."
                corrupt = f"Start at {a}. Add {q}, then subtract {c}. What number remains? Reply with one digit."
                answers = (a+b-c, a+q-c)
                source = dict(a=a, b=b, c=c, changed_b=q)
            elif op == "two_digit_add_tens":
                a, c = rng.randrange(1, 5), rng.randrange(1, 5)
                b, d = rng.randrange(10), rng.randrange(1, 10)
                options = [q for q in range(10) if (10*a+q+10*c+d)//10 != (10*a+b+10*c+d)//10]
                q = rng.choice(options)
                clean = f"What is the tens digit of {a}{b} + {c}{d}? Reply with one digit."
                corrupt = f"What is the tens digit of {a}{q} + {c}{d}? Reply with one digit."
                answers = ((10*a+b+10*c+d)//10, (10*a+q+10*c+d)//10)
                source = dict(a=a, b=b, c=c, d=d, changed_b=q)
            else:
                a, b = rng.randrange(2, 10), rng.randrange(1, 10)
                options = [q for q in range(1, 10) if a*q//10 != a*b//10]
                q = rng.choice(options)
                clean = f"What is the tens digit of {a} * {b}? Reply with one digit."
                corrupt = f"What is the tens digit of {a} * {q}? Reply with one digit."
                answers = (a*b//10, a*q//10)
                source = dict(a=a, b=b, changed_b=q)
            if clean not in seen and corrupt not in seen:
                seen.update((clean, corrupt))
                break
        else:
            raise RuntimeError("Could not construct a distinct pair")
        assert len(clean) == len(corrupt)
        assert sum(x != y for x, y in zip(clean, corrupt)) == 1
        assert answers[0] != answers[1] and all(0 <= y <= 9 for y in answers)
        rows.append(dict(root_id=f"bc01-stress-s{seed}-r{i:03d}", family="multi_step",
                         operation=op, split="development_supplement",
                         clean_prompt=clean, corrupt_prompt=corrupt,
                         clean_answer=str(answers[0]), corrupt_answer=str(answers[1]),
                         candidate_digits=[str(x) for x in range(10)], source=source,
                         fixture_version=1))
    return rows
