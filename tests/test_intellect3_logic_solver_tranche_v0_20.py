from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_20 import solve_cipher


def test_cipher_compiles_affine_rule() -> None:
    question = '''Below are the rules for a specific cipher.
- Alphabet: XMJQUDONPRGTVBWFAKSHZCYEIL
- A: 3
- B: 5
- A_inv: 9
- Use the affine cipher method for encryption.
### Question:
Plaintext: "HELLO"
'''
    assert solve_cipher(question) == "```python\n[['GYJJE']]\n```"


def test_cipher_compiles_xor_hex_rule() -> None:
    question = '''Below are the rules for a specific cipher.
- Encryption Method: xor_hex
- XOR Key: pzWFOi8HGeN5JJZr
- Perform XOR and convert the resulting bytes to a hexadecimal string.
### Question:
Plaintext: "ABC"
'''
    assert solve_cipher(question) == "```python\n[['313814']]\n```"
