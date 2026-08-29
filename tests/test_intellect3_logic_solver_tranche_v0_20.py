from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_20 import (
    _solve_alternating_columnar,
    _solve_elements_deletion,
    _solve_matrix_substitution,
    _solve_permutation_xor_hex,
    solve_cipher,
)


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


def test_cipher_permutation_xor_uses_output_order() -> None:
    question = """
- permutation_order: [5, 8, 4, 10, 6, 0, 7, 9, 3, 1, 2]
- xor_key: 192
- shift_value: 1
- shift_condition: odd_length
"""
    expected = "828885828989878A9B8C8C"
    encrypted = _solve_permutation_xor_hex(question, "encrypt", "HKKZDAHFGIA")
    assert encrypted == expected
    assert _solve_permutation_xor_hex(question, "decrypt", encrypted) == "HKKZDAHFGIA"


def test_cipher_reconstructs_truncated_column_padding() -> None:
    question = "- max_chars_per_line: 5"
    ciphertext = _solve_alternating_columnar(question, "encrypt", "TVLYPFDMYMAUX").rstrip("#")
    assert ciphertext == "TMA#VYU#LMX#YD##PF"
    assert _solve_alternating_columnar(question, "decrypt", ciphertext) == "TVLYPFDMYMAUX"


def test_cipher_unwraps_context_tuple_matrix() -> None:
    question = '- Substitution Matrix: ACLEVQOHTURXJSMIWDGNBKFZPY\n"substitution_matrix": "ACLEVQOHTURXJSMIWDGNBKFZPY",'
    assert _solve_matrix_substitution(question, "encrypt", "ABC") == "ACL"


def test_cipher_deletes_and_reinserts_registered_elements() -> None:
    question = '- Deletion Indices: [0, 5, 7, 8]\n- Deleted Elements: ["N", "D", "V", "B"]'
    encrypted = _solve_elements_deletion(question, "encrypt", "NOUWIDZVBRNVI")
    assert encrypted == "OUWIZRNVI"
    assert _solve_elements_deletion(question, "decrypt", encrypted) == "NOUWIDZVBRNVI"


def test_cipher_prefers_coordinate_transpose_over_coordinate_encoding() -> None:
    question = """
- 5x5 grid:
  - [['K', 'A', 'V', 'H', 'J'], ['I', 'C', 'Q', 'O', 'X'], ['B', 'W', 'M', 'G', 'U'], ['P', 'D', 'T', 'R', 'E'], ['Y', 'F', 'N', 'Z', 'L']]
- Find the plaintext letter at position (column_index, row_index).
### Question:
Ciphertext: "DZA"
"""
    assert solve_cipher(question) == "```python\n[['OEI']]\n```"
