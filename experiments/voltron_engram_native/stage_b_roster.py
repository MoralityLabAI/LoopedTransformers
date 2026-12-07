"""Stage B: Deterministic capability roster & exact verifiers across 10 domains.

Separates public benchmark replication items from freshly generated tasks.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def extract_code_block(text: str, lang: str = "") -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    pat = rf"```{lang}\s*(.*?)```" if lang else r"```(?:\w+)?\s*(.*?)```"
    m = re.findall(pat, text, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    m_any = re.findall(r"```(?:\w+)?\s*(.*?)```", text, flags=re.S)
    if m_any:
        return m_any[-1].strip()
    return text.strip()


def extract_final_text(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def extract_boxed_or_last_number(text: str) -> str | None:
    tail = extract_final_text(text)
    boxed = re.findall(r"\\boxed\{([^}]+)\}", tail)
    if boxed:
        return boxed[-1].strip()
    m = re.findall(r"FINAL:\s*([^\n]+)", tail, flags=re.I)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d+(?:/\d+)?", tail)
    return nums[-1] if nums else None


def verify_python(response: str, spec: dict) -> tuple[bool, str]:
    code = extract_code_block(response, "python")
    full_src = f"{code}\n\n{spec['tests']}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        path = tf.name
    try:
        import sys
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=8)
        if proc.returncode == 0:
            return True, "all_tests_passed"
        return False, f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-240:]}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def verify_lean(response: str, spec: dict) -> tuple[bool, str]:
    code = extract_code_block(response, "lean")
    # If model wrote just tactic proof body, wrap it; if full theorem, check theorem signature appears
    header = spec["theorem_header"].strip()
    if "theorem " in code and spec["theorem_name"] in code:
        src = code
    else:
        indented = "\n".join("  " + ln if ln.strip() else ln for ln in code.splitlines())
        src = f"{header} := by\n{indented}\n"
    if "sorry" in src or "admit" in src or "axiom " in src:
        return False, "forbidden_sorry_or_axiom"

    lean_win = r"C:\Users\patri\.elan\toolchains\leanprover--lean4---v4.34.1\bin\lean.exe"
    lean_direct = "/home/tester/.elan/toolchains/leanprover--lean4---v4.34.0/bin/lean"
    if platform.system() == "Windows":
        if os.path.exists(lean_win):
            cmd = [lean_win, "--stdin"]
        else:
            cmd = ["wsl", "-d", "Ubuntu-24.04", "-e", lean_direct, "--stdin"]
    else:
        cmd = [lean_direct if os.path.exists(lean_direct) else os.path.expanduser("~/.elan/bin/lean"), "--stdin"]
    try:
        proc = subprocess.run(cmd, input=src, capture_output=True, text=True, timeout=120, encoding="utf-8")
        if proc.returncode == 0:
            return True, "lean_verified"
        return False, (proc.stderr or proc.stdout)[-300:]
    except Exception as exc:
        return False, f"lean_exec_error: {exc}"


def verify_numeric(response: str, spec: dict) -> tuple[bool, str]:
    cand = extract_boxed_or_last_number(response)
    if cand is None:
        return False, "no_number_found"
    cand_clean = cand.replace(",", "").strip()
    try:
        got = Fraction(cand_clean)
        exp = Fraction(str(spec["answer"]))
        if got == exp:
            return True, f"exact_match:{got}"
        return False, f"got={got} expected={exp}"
    except Exception:
        return cand_clean == str(spec["answer"]).strip(), f"raw_cmp:{cand_clean}"


def verify_sudoku(response: str, spec: dict) -> tuple[bool, str]:
    tail = extract_final_text(response)
    digits = re.findall(r"[1-9]", tail)
    n = spec["size"]
    need = n * n
    if len(digits) < need:
        return False, f"only_{len(digits)}_digits_found_need_{need}"
    # Take the last `need` digits (after reasoning)
    grid_str = "".join(digits[-need:])
    if grid_str == spec["solution"]:
        return True, "exact_solution"
    return False, f"mismatch:{grid_str[:27]}"


def verify_boolean_repair(response: str, spec: dict) -> tuple[bool, str]:
    tail = extract_final_text(response)
    m = re.findall(r"[01](?:\s*,\s*[01]){3,}|[01]{" + str(spec["n_vars"]) + r"}", tail)
    if not m:
        return False, "no_bitstring_found"
    raw = re.sub(r"[^01]", "", m[-1])
    if len(raw) != spec["n_vars"]:
        return False, f"len={len(raw)}!=n_vars={spec['n_vars']}"
    assign = [int(c) for c in raw]
    # Verify all clauses satisfied
    for cl in spec["clauses"]:
        sat = False
        for lit in cl:
            var = abs(lit) - 1
            val = assign[var]
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                sat = True
                break
        if not sat:
            return False, f"unsat_clause:{cl}"
    dist = sum(a != b for a, b in zip(assign, spec["broken"]))
    if dist <= spec["max_dist"]:
        return True, f"sat_dist={dist}"
    return False, f"sat_but_dist={dist}>max_dist={spec['max_dist']}"


def verify_bpd_nullspace(response: str, spec: dict) -> tuple[bool, str]:
    tail = extract_final_text(response)
    # Expect JSON list of numbers or bracketed vector [a, b, c]
    m = re.findall(r"\[[^\]]+\]", tail)
    if not m:
        return False, "no_vector_found"
    try:
        vec = [float(x) for x in json.loads(m[-1])]
    except Exception:
        try:
            vec = [float(Fraction(x.strip())) for x in m[-1].strip("[]").split(",")]
        except Exception as exc:
            return False, f"parse_err:{exc}"
    if len(vec) != len(spec["x_old"][0]):
        return False, f"dim_mismatch:{len(vec)}"
    # Check X_old @ vec == 0 and X_new @ vec == r
    err_old = max(abs(sum(row[j] * vec[j] for j in range(len(vec)))) for row in spec["x_old"])
    err_new = max(abs(sum(row[j] * vec[j] for j in range(len(vec))) - spec["r"][i]) for i, row in enumerate(spec["x_new"]))
    if err_old < 1e-4 and err_new < 1e-4:
        return True, f"err_old={err_old:.2e},err_new={err_new:.2e}"
    return False, f"err_old={err_old:.3f},err_new={err_new:.3f}"


def verify_exact_label(response: str, spec: dict) -> tuple[bool, str]:
    tail = extract_final_text(response)
    m = re.findall(r"FINAL:\s*([^\n]+)", tail, flags=re.I)
    cand = (m[-1] if m else tail.splitlines()[-1] if tail.splitlines() else "").strip().strip(".`\"' ")
    exp = str(spec["answer"]).strip()
    if cand.lower() == exp.lower():
        return True, f"exact:{cand}"
    if exp.lower() in tail[-120:].lower():
        return True, f"tail_match:{exp}"
    return False, f"got={cand[:60]} expected={exp}"


def verify_ifeval(response: str, spec: dict) -> tuple[bool, str]:
    tail = extract_final_text(response)
    checks = spec["checks"]
    for chk in checks:
        kind = chk["kind"]
        if kind == "json_keys":
            raw = extract_code_block(tail, "json")
            try:
                obj = json.loads(raw)
            except Exception as exc:
                return False, f"invalid_json:{exc}"
            if not isinstance(obj, dict) or set(chk["keys"]) != set(obj.keys()):
                return False, f"keys_mismatch:{list(obj.keys()) if isinstance(obj, dict) else type(obj)}"
            for k in chk.get("int_keys", []):
                if not isinstance(obj[k], int) or isinstance(obj[k], bool):
                    return False, f"not_int:{k}"
        elif kind == "forbidden_words":
            low = tail.lower()
            for w in chk["words"]:
                if re.search(rf"\b{re.escape(w.lower())}\b", low):
                    return False, f"forbidden_word:{w}"
        elif kind == "exact_bullets":
            bullets = [ln for ln in tail.splitlines() if re.match(r"^\s*[-*]\s+\S+", ln)]
            if len(bullets) != chk["count"]:
                return False, f"bullet_count:{len(bullets)}!={chk['count']}"
        elif kind == "max_words":
            wc = len(tail.split())
            if wc > chk["max_words"]:
                return False, f"too_many_words:{wc}>{chk['max_words']}"
        elif kind == "lowercase_only":
            if any(c.isupper() for c in tail):
                return False, "contains_uppercase"
        elif kind == "required_substring":
            if chk["sub"] not in tail:
                return False, f"missing_sub:{chk['sub']}"
    return True, "all_ifeval_checks_passed"


VERIFIERS = {
    "python_code": verify_python,
    "lean_proof": verify_lean,
    "math": verify_numeric,
    "sudoku": verify_sudoku,
    "pointer_chasing": verify_numeric,
    "boolean_repair": verify_boolean_repair,
    "bpd_nullspace": verify_bpd_nullspace,
    "storyworld": verify_exact_label,
    "contextual_retrieval": verify_exact_label,
    "instruction_following": verify_ifeval,
}


def build_roster(seed: int = 20261207) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    def add(item_id: str, domain: str, source: str, prompt: str, spec: dict, gold_preview: str):
        items.append({
            "id": item_id,
            "domain": domain,
            "source": source,
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "spec": spec,
            "gold_preview": gold_preview,
        })

    # 1. Python programming (2 public-style, 2 fresh)
    add(
        "py_pub_01", "python_code", "public_benchmark_replication",
        "Write a Python function `has_close_elements(numbers: list[float], threshold: float) -> bool` that returns True if any two distinct elements in `numbers` are closer to each other than `threshold`. Return only valid Python code inside a ```python``` block.",
        {"tests": "assert has_close_elements([1.0, 2.0, 3.0], 0.5) is False\nassert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) is True\nassert has_close_elements([1.0, 1.0], 0.01) is True"},
        "def has_close_elements(numbers, threshold): ...",
    )
    add(
        "py_pub_02", "python_code", "public_benchmark_replication",
        "Write a Python function `separate_paren_groups(paren_string: str) -> list[str]` that ignores spaces and splits balanced top-level parentheses groups into a list of strings. Return only valid Python code inside a ```python``` block.",
        {"tests": "assert separate_paren_groups('( ) (( )) (( )( ))') == ['()', '(())', '(()())']\nassert separate_paren_groups('() (())') == ['()', '(())']"},
        "def separate_paren_groups(paren_string): ...",
    )
    add(
        "py_fresh_01", "python_code", "fresh_generated",
        "Write a Python function `interval_union_length(intervals: list[tuple[int, int]]) -> int` that computes the total integer length covered by the union of half-open intervals `[a, b)`. Handle empty input, unsorted intervals, and nested intervals. Return only valid Python code inside a ```python``` block.",
        {"tests": "assert interval_union_length([]) == 0\nassert interval_union_length([(1, 5), (2, 4), (7, 10), (9, 12)]) == 9\nassert interval_union_length([(0, 3), (3, 6)]) == 6"},
        "def interval_union_length(intervals): ...",
    )
    add(
        "py_fresh_02", "python_code", "fresh_generated",
        "Write a Python function `eval_rpn_strict(tokens: list[str]) -> int` that evaluates Reverse Polish Notation with operators `+`, `-`, `*`, and truncated-toward-zero integer division `//` (i.e. `int(a / b)`). Raise `ValueError` if the stack is malformed. Return only valid Python code inside a ```python``` block.",
        {"tests": "assert eval_rpn_strict(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn_strict(['4', '13', '5', '//', '+']) == 6\nassert eval_rpn_strict(['10', '-3', '//']) == -3"},
        "def eval_rpn_strict(tokens): ...",
    )

    # 2. Lean 4 theorem proving (4 live Lean 4 theorems)
    lean_tasks = [
        ("lean_pub_01", "public_benchmark_replication", "lean_add_comm",
         "theorem lean_add_comm (a b : Nat) : a + b = b + a",
         "Prove the following Lean 4 theorem without `sorry` or axioms. Return the complete Lean 4 theorem inside a ```lean``` block:\n```lean\ntheorem lean_add_comm (a b : Nat) : a + b = b + a := by\n  sorry\n```"),
        ("lean_pub_02", "public_benchmark_replication", "lean_and_comm",
         "theorem lean_and_comm (P Q : Prop) : P ∧ Q → Q ∧ P",
         "Prove the following Lean 4 theorem without `sorry` or axioms. Return the complete Lean 4 theorem inside a ```lean``` block:\n```lean\ntheorem lean_and_comm (P Q : Prop) : P ∧ Q → Q ∧ P := by\n  sorry\n```"),
        ("lean_fresh_01", "fresh_generated", "lean_mul_two_add",
         "theorem lean_mul_two_add (n m : Nat) : 2 * (n + m) = n + n + (m + m)",
         "Prove the following Lean 4 theorem without `sorry` or axioms. Return the complete Lean 4 theorem inside a ```lean``` block:\n```lean\ntheorem lean_mul_two_add (n m : Nat) : 2 * (n + m) = n + n + (m + m) := by\n  sorry\n```"),
        ("lean_fresh_02", "fresh_generated", "lean_list_len_app",
         "theorem lean_list_len_app (xs ys : List Nat) : (xs ++ ys).length = ys.length + xs.length",
         "Prove the following Lean 4 theorem without `sorry` or axioms. Return the complete Lean 4 theorem inside a ```lean``` block:\n```lean\ntheorem lean_list_len_app (xs ys : List Nat) : (xs ++ ys).length = ys.length + xs.length := by\n  sorry\n```"),
    ]
    for tid, src, tname, hdr, pr in lean_tasks:
        add(tid, "lean_proof", src, pr, {"theorem_name": tname, "theorem_header": hdr}, "Lean 4 proof")

    # 3. Mathematical reasoning (2 public AIME/MATH, 2 fresh generated)
    add(
        "math_pub_01", "math", "public_benchmark_replication",
        "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square. End with `\\boxed{answer}`.",
        {"answer": "80"}, "80",
    )
    add(
        "math_pub_02", "math", "public_benchmark_replication",
        "How many positive integers less than 1000 are divisible by 3 or 5, but not by 15? End with `\\boxed{answer}`.",
        {"answer": "400"}, "400",
    )
    for k in range(2):
        a, b, c = rng.randint(17, 89), rng.randint(13, 79), rng.randint(11, 53)
        ans = (a * b + c * c) % 97
        add(
            f"math_fresh_{k+1:02d}", "math", "fresh_generated",
            f"Compute the remainder when ({a} * {b} + {c}^2) is divided by 97. End with `\\boxed{{answer}}`.",
            {"answer": str(ans)}, str(ans),
        )

    # 4. Sudoku (2 4x4 + 2 9x9 unique-solution)
    # Valid 4x4 puzzles with unique solutions
    s4_sols = [
        ("1234341221434321", "1030041020030301"),
        ("2413132431424231", "2010032001404031"),
    ]
    for i, (sol, giv) in enumerate(s4_sols):
        rows_txt = "\n".join(" ".join(giv[r*4:(r+1)*4]) for r in range(4))
        add(
            f"sudoku_4x4_{i+1:02d}", "sudoku", "fresh_generated",
            f"Solve this 4x4 Sudoku (digits 1-4, 0=blank, 2x2 boxes). Output ONLY the 16 digits row-by-row at the end as a contiguous 16-digit string:\n{rows_txt}",
            {"size": 4, "givens": giv, "solution": sol}, sol,
        )
    # 9x9 puzzles from standard unique-solution family
    s9_puzzles = [
        ("534678912672195348198342567859761423426853791713924856961537284287419635345286179",
         "530070000600195000098000060800060003400803001700020006060000280000419005000080079", "public_benchmark_replication"),
        ("435269781682571493197834562826195347374682915951743628519326874248957136763418259",
         "000260701680070090190004500820100040004602900050003028009300074040050036703018000", "public_benchmark_replication"),
    ]
    for i, (sol, giv, src) in enumerate(s9_puzzles):
        rows_txt = "\n".join(" ".join(giv[r*9:(r+1)*9]) for r in range(9))
        add(
            f"sudoku_9x9_{i+1:02d}", "sudoku", src,
            f"Solve this 9x9 Sudoku (0=blank). Output the complete 81 digits row-by-row as a contiguous 81-digit string at the end:\n{rows_txt}",
            {"size": 9, "givens": giv, "solution": sol}, sol,
        )

    # 5. Pointer chasing (4 fresh tasks)
    for k in range(4):
        n_nodes = 12 if k < 2 else 16
        hops = 5 + k * 2
        succ = list(range(n_nodes))
        rng.shuffle(succ)
        start = rng.randrange(n_nodes)
        cur = start
        for _ in range(hops):
            cur = succ[cur]
        add(
            f"ptr_fresh_{k+1:02d}", "pointer_chasing", "fresh_generated",
            f"Given 0-indexed successor array S = {succ}, start at index {start} and follow S[x] for exactly {hops} steps. What is the final index? End with `\\boxed{{answer}}`.",
            {"answer": str(cur)}, str(cur),
        )

    # 6. Boolean constraint repair (4 fresh tasks)
    for k in range(4):
        n_vars = 5
        true_assign = [rng.randint(0, 1) for _ in range(n_vars)]
        clauses = []
        # Create 8 3-clauses satisfied by true_assign
        for _ in range(8):
            vs = rng.sample(range(n_vars), 3)
            cl = []
            for j, v in enumerate(vs):
                val = true_assign[v]
                if j == 0:
                    cl.append((v + 1) if val == 1 else -(v + 1))
                else:
                    s = rng.choice([1, -1])
                    cl.append(s * (v + 1))
            clauses.append(cl)
        broken = list(true_assign)
        flip_idx = rng.sample(range(n_vars), 1 if k < 2 else 2)
        for idx in flip_idx:
            broken[idx] ^= 1
        clauses_str = " AND ".join("(" + " OR ".join((f"x{abs(l)}" if l > 0 else f"NOT x{abs(l)}") for l in cl) + ")" for cl in clauses)
        add(
            f"bool_fresh_{k+1:02d}", "boolean_repair", "fresh_generated",
            f"Repair the Boolean assignment x1..x5 = {broken} by flipping at most {len(flip_idx)} bit(s) so that ALL clauses are satisfied:\n{clauses_str}\nOutput the repaired 5-bit string (e.g. 10110) on the final line.",
            {"n_vars": n_vars, "clauses": clauses, "broken": broken, "max_dist": len(flip_idx)},
            "".join(str(b) for b in true_assign),
        )

    # 7. BPD nullspace tasks (4 tasks, ISP-04 style)
    bpd_cases = [
        ("bpd_01", [[1, 0, 0]], [[0, 1, 0], [0, 0, 1]], [1, 1], "[0, 1, 1]"),
        ("bpd_02", [[1, 1, 0]], [[0, 1, 0], [0, 0, 1]], [2, -3], "[-2, 2, -3]"),
        ("bpd_03", [[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 2, 0], [0, 0, 0, 4]], [6, -8], "[0, 0, 3, -2]"),
        ("bpd_04", [[1, -1, 0, 0]], [[0, 1, 0, 0], [0, 0, 1, 2]], [3, 5], "[3, 3, 1, 2]"),
    ]
    for bid, x_old, x_new, r_vec, gold in bpd_cases:
        dim = len(x_old[0])
        add(
            bid, "bpd_nullspace", "fresh_generated",
            f"Find a {dim}-dimensional real vector v = [v0, ..., v{dim-1}] such that X_old @ v = 0 and X_new @ v = R, where X_old = {x_old}, X_new = {x_new}, R = {r_vec}. Output ONLY the JSON vector `[...]` on your final line.",
            {"x_old": x_old, "x_new": x_new, "r": r_vec}, gold,
        )

    # 8. Storyworld reasoning (Four-Seats epistemic logic)
    sw_cases = [
        ("sw_01", "Alice, Bob, Carol, and Dave sit around a table. A sealed envelope holds a card: Red or Blue. Only Alice and Bob peeked at the card, and both know it is Red. Carol privately guesses Blue; Dave has not looked. Then Alice publicly announces: 'My card matches Bob's favorite color, and Bob's favorite color is Red.' Now, who knows with certainty that the card is Red? Output `FINAL: <comma-separated sorted names>`.", "Alice, Bob, Carol, Dave"),
        ("sw_02", "Four seats North, East, South, West hold Alice, Bob, Carol, Dave respectively. They swap in two steps: first North swaps with South; second East swaps with West; third North swaps with East. Who is in the South seat at the end? Output `FINAL: <Name>`.", "Alice"),
        ("sw_03", "Alice holds key K1, Bob holds K2, Carol holds K3. Rule: a player opens Vault X iff they hold K1 AND at least one ally passes them K3. Alice passes K1 to Bob, and Carol passes K3 to Alice. Can anyone open Vault X right now? Output `FINAL: Yes` or `FINAL: No`.", "No"),
        ("sw_04", "Alice, Bob, Carol each hold a distinct token from {1, 2, 3}. Alice says 'Mine is not 1.' Bob says 'Alice's token + my token = 4.' Carol says nothing. What token does Carol hold? Output `FINAL: <number>`.", "2"),
    ]
    for sid, pr, ans in sw_cases:
        add(sid, "storyworld", "fresh_generated", pr, {"answer": ans}, ans)

    # 9. Contextual retrieval (2K-token needle-in-a-haystack)
    for k in range(4):
        n_records = 120
        target_a = f"K-{100+k*7}"
        target_b = f"K-{200+k*11}"
        val_a = rng.randint(10, 99)
        val_b = rng.randint(10, 99)
        lines = []
        pos_a, pos_b = 25 + k * 5, 90 - k * 4
        for idx in range(n_records):
            if idx == pos_a:
                lines.append(f"RECORD {idx:03d}: tag={target_a} code={val_a} status=ACTIVE")
            elif idx == pos_b:
                lines.append(f"RECORD {idx:03d}: tag={target_b} code={val_b} status=ACTIVE")
            else:
                lines.append(f"RECORD {idx:03d}: tag=K-{500+idx} code={rng.randint(10,99)} status=ARCHIVE")
        blob = "\n".join(lines)
        ans = str(val_a + val_b)
        add(
            f"ctx_ret_{k+1:02d}", "contextual_retrieval", "fresh_generated",
            f"Below is a log of 120 records. Find the integer `code` for tag `{target_a}` and the integer `code` for tag `{target_b}`, and return their sum.\n\n{blob}\n\nOutput `FINAL: <sum>` on your final line.",
            {"answer": ans}, ans,
        )

    # 10. Instruction following (IFEval-style deterministic checks)
    add(
        "if_01", "instruction_following", "fresh_generated",
        "Output ONLY a JSON object inside a ```json``` block with exact keys `city`, `population`, `coastal`. `population` must be an integer. Do not include the word `water` anywhere in your response.",
        {"checks": [{"kind": "json_keys", "keys": ["city", "population", "coastal"], "int_keys": ["population"]}, {"kind": "forbidden_words", "words": ["water"]}]},
        '{"city": "Osaka", "population": 2750000, "coastal": true}',
    )
    add(
        "if_02", "instruction_following", "fresh_generated",
        "List exactly 4 benefits of regular walking as markdown bullet points starting with `- `. Use fewer than 60 words total and never use the word `exercise`.",
        {"checks": [{"kind": "exact_bullets", "count": 4}, {"kind": "max_words", "max_words": 60}, {"kind": "forbidden_words", "words": ["exercise"]}]},
        "- ...",
    )
    add(
        "if_03", "instruction_following", "fresh_generated",
        "Write a 2-sentence explanation of why prime numbers matter in cryptography. Use ONLY lowercase letters (no uppercase characters anywhere) and include the exact substring `modular arithmetic`.",
        {"checks": [{"kind": "lowercase_only"}, {"kind": "required_substring", "sub": "modular arithmetic"}, {"kind": "max_words", "max_words": 80}]},
        "prime numbers ... modular arithmetic ...",
    )
    add(
        "if_04", "instruction_following", "fresh_generated",
        "Output ONLY a JSON object inside a ```json``` block with exact keys `sum`, `product`, `difference` for the numbers 17 and 5 (where `difference` is 17 - 5). All values must be integers.",
        {"checks": [{"kind": "json_keys", "keys": ["sum", "product", "difference"], "int_keys": ["sum", "product", "difference"]}]},
        '{"sum": 22, "product": 85, "difference": 12}',
    )
    return items


if __name__ == "__main__":
    r = build_roster()
    print(f"Built {len(r)} items across {len(set(x['domain'] for x in r))} domains, roster_sha256={_hash(r)[:16]}")
