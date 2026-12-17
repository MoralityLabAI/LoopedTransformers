"""Verify all Stage B verifiers work on gold answers and reject invalid answers."""

from stage_b_roster import VERIFIERS, build_roster


def test_roster_gold_and_negative():
    roster = build_roster()
    assert len(roster) == 40
    # Gold checks for domains with explicit gold_preview
    gold_overrides = {
        "py_pub_01": "```python\ndef has_close_elements(numbers, threshold):\n    for i in range(len(numbers)):\n        for j in range(i + 1, len(numbers)):\n            if abs(numbers[i] - numbers[j]) < threshold:\n                return True\n    return False\n```",
        "py_pub_02": "```python\ndef separate_paren_groups(paren_string):\n    res, cur, d = [], [], 0\n    for c in paren_string.replace(' ', ''):\n        cur.append(c)\n        d += 1 if c == '(' else -1\n        if d == 0:\n            res.append(''.join(cur)); cur = []\n    return res\n```",
        "py_fresh_01": "```python\ndef interval_union_length(intervals):\n    if not intervals: return 0\n    intervals = sorted(intervals)\n    tot, cur_s, cur_e = 0, intervals[0][0], intervals[0][1]\n    for s, e in intervals[1:]:\n        if s <= cur_e: cur_e = max(cur_e, e)\n        else: tot += cur_e - cur_s; cur_s, cur_e = s, e\n    return tot + cur_e - cur_s\n```",
        "py_fresh_02": "```python\ndef eval_rpn_strict(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+','-','*','//'):\n            if len(st) < 2: raise ValueError()\n            b, a = st.pop(), st.pop()\n            if t == '+': st.append(a+b)\n            elif t == '-': st.append(a-b)\n            elif t == '*': st.append(a*b)\n            else:\n                if b == 0: raise ValueError()\n                st.append(int(a/b))\n        else: st.append(int(t))\n    if len(st) != 1: raise ValueError()\n    return st[0]\n```",
        "lean_pub_01": "```lean\ntheorem lean_add_comm (a b : Nat) : a + b = b + a := by\n  omega\n```",
        "lean_pub_02": "```lean\ntheorem lean_and_comm (P Q : Prop) : P ∧ Q → Q ∧ P := by\n  intro h\n  exact ⟨h.2, h.1⟩\n```",
        "lean_fresh_01": "```lean\ntheorem lean_mul_two_add (n m : Nat) : 2 * (n + m) = n + n + (m + m) := by\n  omega\n```",
        "lean_fresh_02": "```lean\ntheorem lean_list_len_app (xs ys : List Nat) : (xs ++ ys).length = ys.length + xs.length := by\n  simp [List.length_append, Nat.add_comm]\n```",
        "if_01": "```json\n{\"city\": \"Osaka\", \"population\": 2750000, \"coastal\": true}\n```",
        "if_02": "- improves heart health\n- boosts daily mood\n- strengthens leg muscles\n- clears the mind",
        "if_03": "prime numbers anchor public key systems via modular arithmetic. factoring large products remains computationally hard.",
        "if_04": "```json\n{\"sum\": 22, \"product\": 85, \"difference\": 12}\n```",
    }
    for item in roster:
        fn = VERIFIERS[item["domain"]]
        gold = gold_overrides.get(item["id"], item["gold_preview"])
        ok, msg = fn(gold, item["spec"])
        assert ok, f"Gold failed on {item['id']}: {msg}"
        bad_ok, _ = fn("completely wrong output", item["spec"])
        assert not bad_ok, f"Negative check passed on {item['id']}"
    print("PASS: all 40 Stage B verifiers (including live Lean 4!) verified on gold and negative inputs")


if __name__ == "__main__":
    test_roster_gold_and_negative()
