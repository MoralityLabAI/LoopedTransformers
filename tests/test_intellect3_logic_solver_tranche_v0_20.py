from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_20 import (
    _solve_alternating_columnar,
    _solve_elements_deletion,
    _solve_header_coordinates,
    _solve_matrix_reverse,
    _solve_matrix_substitution,
    _solve_modular_exponent,
    _solve_permutation_xor_hex,
    _solve_polybius_mapping,
    _solve_positional_ascii,
    _solve_random_ascii,
    _solve_reverse_insert,
    _solve_row_transposition,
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
    ciphertext = _solve_alternating_columnar(question, "encrypt", "TVLYPFDMYMAUX")
    assert ciphertext == "TMA#VYU#LMX#YD#PF"
    assert _solve_alternating_columnar(question, "decrypt", ciphertext) == "TVLYPFDMYMAUX"
    assert _solve_alternating_columnar(question, "decrypt", "TMA#VYU#LMX#YD##PF") == "TVLYPFDMYMAUX"


def test_cipher_compiles_repetition_and_index_swap_rules() -> None:
    repetition = """
- Repetition Factor: 3
- For each character in the plaintext, repeat it by the repetition factor.
### Question:
Plaintext: "ABC"
"""
    swap = """
- Given the ciphertext and indices.
- Swap the characters at the specified indices (index '7' and index '10', using 0-based indexing).
### Context:
method: swap
indices: ['7', '10']
### Question:
Ciphertext: "TFXTJFRJXAQ"
"""
    assert solve_cipher(repetition) == "```python\n[['AAABBBCCC']]\n```"
    assert solve_cipher(swap) == "```python\n[['TFXTJFRQXAJ']]\n```"


def test_cipher_compiles_ragged_alternating_columns_and_underscore_affine() -> None:
    columnar = """
- max_characters_per_line: 5
- For even-numbered lines (2nd, 4th, etc.), reverse the order of characters in that line.
- Read the characters column by column, separating each column with a '#'.
### Question:
Ciphertext: "BLFA#VVQ#MOJ#XRO#EEB"
"""
    affine = """
- affine_alphabet: "XMJQUDONPRGTVBWFAKSHZCYEIL"
- A: 3
- B: 5
- A_inv: 9
- Apply the affine transformation.
### Question:
Ciphertext: "NJVWXUHHMIT"
"""
    assert solve_cipher(columnar) == "```python\n[['BVMXEEROVLFQJOBA']]\n```"
    assert solve_cipher(affine) == "```python\n[['SLTQNKYYAFJ']]\n```"


def test_cipher_compiles_caesar_reverse_ascii_and_context_xor_key() -> None:
    ascii_rule = """
- Context: {"shift": 17, "delimiter": ","}
- Apply Caesar Shift, reverse the shifted text, convert each character to its ASCII value,
  and join ASCII values with delimiter ','.
### Question:
Ciphertext: "69,74,65,65,73,66,87,68,74,65,70,88,84"
"""
    xor_rule = """
- XOR Key: Provided in CONTEXT.
### Context:
encryption_method: xor_hex
xor_key: NbKYpckC8nyTHK4j
### Question:
Plaintext: "38NKjqqXYODMOTJOxXCYEkmF5tH2uX6pGHxJkn"
"""
    assert solve_cipher(ascii_rule) == "```python\n[['CGOJSMFKRJJSN']]\n```"
    assert solve_cipher(xor_rule) == "```python\n[['7d5a05121a121a1b61213d19071f7e25363a0800350806050d1a31663d13021a092a33131b0d']]\n```"


def test_cipher_dispatches_example2_columns_and_numerical_three_grid() -> None:
    columnar = """
- Odd lines are written left to right, even lines right to left.
- Read the grid column by column.
### Question:
Context: {"cipher_type": "example2", "max_line_length": 5}
Ciphertext: "RMGA#EYNP#XXVV#NFY#QEY"
"""
    three_grid = """
- grid1: [['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O'], ['P', 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K'], ['L', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', '#']]
- grid2: [['Q', 'W', 'E'], ['R', 'T', 'Y'], ['U', 'I', 'O'], ['P', 'A', 'S'], ['D', 'F', 'G'], ['H', 'J', 'K'], ['L', 'Z', 'X'], ['C', 'V', 'B'], ['N', 'M', '#']]
- grid3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
- Form a numerical triple using the grid indices.
### Question:
Plaintext: "CIPHER"
"""
    assert solve_cipher(columnar) == "```python\n[['REXNQEFXYMGNVYYVPA']]\n```"
    assert solve_cipher(three_grid) == "```python\n[['382045211']]\n```"


def test_cipher_accepts_construct_triple_and_plain_mapping_alias() -> None:
    three_grid = """
- grid1: [['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O'], ['P', 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K'], ['L', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', '#']]
- grid2: [['Q', 'W', 'E'], ['R', 'T', 'Y'], ['U', 'I', 'O'], ['P', 'A', 'S'], ['D', 'F', 'G'], ['H', 'J', 'K'], ['L', 'Z', 'X'], ['C', 'V', 'B'], ['N', 'M', '#']]
- grid3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
- Construct a triple from the three grid coordinates.
### Question:
Plaintext: "CIPHER"
"""
    mapping = """
- Mapping: {'A': 'D', 'E': 'Z', 'I': 'S', 'L': 'I', 'U': 'N', 'X': 'T', 'Y': 'Y', 'Z': 'C'}
- Replace each letter using the mapping table.
### Question:
Plaintext: "UEEZXYIL"
"""
    assert solve_cipher(three_grid) == "```python\n[['382045211']]\n```"
    assert solve_cipher(mapping) == "```python\n[['NZZCTYSI']]\n```"


def test_cipher_parses_comma_separated_grid_sequence() -> None:
    question = """
- grids:
[['A', 'B'], ['C', 'D']], [['C', 'D'], ['A', 'B']]
- Encryption Steps:
- For each 2-letter block, use grids in cyclical order.
- Replace each letter with the position shifted one step down and one step to the right.
### Question:
Plaintext: "ABCD"
"""
    assert solve_cipher(question) == "```python\n[['DCBA']]\n```"


def test_cipher_compiles_combined_index_shift_and_symmetric_segments() -> None:
    combined = """
- Calculate the shift from the sum of ASCII values in the key.
- Shift only the configured indices, optionally using ASCII, and reverse_output when enabled.
### Context:
cipher_type: CombinedCipher
key: XUA
use_ascii: False
reverse_output: False
index_operation: odd
### Question:
Plaintext: "DALEMFYFVDH"
"""
    segments = """
- Divide the input into segments of length `swap_interval` = 2.
- Within each segment, swap elements symmetrically around the center.
### Question:
Plaintext: "ROACS"
"""
    assert solve_cipher(combined) == "```python\n[['DELIMJYJVHH']]\n```"
    assert solve_cipher(segments) == "```python\n[['ORCAS']]\n```"


def test_cipher_accepts_equals_form_affine_parameters() -> None:
    question = """
- Affine Alphabet: XMJQUDONPRGTVBWFAKSHZCYEIL
- A = 3
- B = 5
- A_inv = 9
- Use the affine transformation.
### Question:
Plaintext: "RJCOSVR"
"""
    assert solve_cipher(question) == "```python\n[['OTAENFO']]\n```"


def test_cipher_compiles_swap_caesar_xor_method_pipeline() -> None:
    question = """
- methods: ['swap', 'caesar_shift', 'xor']
- caesar_shift_value: 2
- swap_indices: ['(0, 3)']
- xor_key: 63
### Question:
Ciphertext: "~mjrh}"
"""
    assert solve_cipher(question) == "```python\n[['KPSYUZ']]\n```"


def test_cipher_reverses_serialized_suffix_xor_pipeline() -> None:
    question = """
- Operations: [{'type': 'suffix_insert', 'suffix': '_POST'}, {'type': 'xor_cipher', 'key': 10}, {'type': 'conditional_reverse', 'condition': 'even'}, {'type': 'xor_cipher', 'key': 20}]
### Question:
Ciphertext: "JMQNAP]][PGTWO"
"""
    assert solve_cipher(question) == "```python\n[['QIJYNECCN']]\n```"


def test_cipher_prefers_concrete_key_string_context() -> None:
    question = """
- Key String: Determined by context.
- Cipher Alphabets: Determined by context.
### Context:
key_string: ETD
cipher_alphabets: {'CD': 'ZNOPQRSTUVWXYBCDEFGHIJKLMA', 'EF': 'YZNOPQRSTUVWXCDEFGHIJKLMAB', 'ST': 'RSTUVWXYZNOPQJKLMABCDEFGHI'}
### Question:
Ciphertext: "SALSVWGJVNOCCXHGLMLR"
"""
    assert solve_cipher(question) == "```python\n[['HRXHEKRNJCKONGTRPYWA']]\n```"


def test_cipher_compiles_reverse_shift_substitution_composition() -> None:
    question = """
- standard_alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
- reversed_alphabet: ZYXWVUTSRQPONMLKJIHGFEDCBA
- substitution_alphabet: RFDJUHABCEGIKLMNOPQSTVWXYZ
- Map through reversed_alphabet, shift forward 4 places, then map through substitution_alphabet.
### Question:
Ciphertext: "QBKLQXAHNFLPAIYMN"
"""
    assert solve_cipher(question) == "```python\n[['LWRQLGXYOCQMXSFPO']]\n```"
    assert solve_cipher(question.replace("shift forward 4 places", "shift forward by 4 positions").replace('Ciphertext: "QBKLQXAHNFLPAIYMN"', 'Plaintext: "CLDLCW"')) == "```python\n[['FQRQFB']]\n```"


def test_cipher_compiles_hex_count_prefix() -> None:
    question = """
- Count the key, convert to a hexadecimal count, then prepend it with a hyphen.
### Question:
Context: method: elements_counting, key: u
Plaintext: "FMDMce"
"""
    assert solve_cipher(question) == "```python\n[['0-FMDMce']]\n```"


def test_cipher_compiles_pipe_table_adfgvx_coordinates() -> None:
    question = """
- Matrix:
|    | A | D | F | G | V | X |
| A | R | U | A | 0 | Q | B |
| D | D | 2 | W | K | S | 1 |
| F | H | 4 | 5 | F | T | Z |
| G | Y | C | G | X | 7 | L |
| V | 9 | 8 | I | 3 | P | N |
| X | 6 | J | V | O | E | M |
- Encrypted chars: ADFGVX
### Question:
Plaintext: "KHOED"
"""
    assert solve_cipher(question) == "```python\n[['DGFAXGXVDA']]\n```"


def test_cipher_compiles_underscore_polybius_dictionary() -> None:
    question = """
- polybius_square: {'R': '11', 'T': '12', 'V': '24', 'H': '25', 'A': '33', 'B': '35', 'Q': '42', 'C': '22', 'D': '54'}
### Question:
Plaintext: "VBHDCAQTR"
"""
    assert solve_cipher(question) == "```python\n[['243525542233421211']]\n```"


def test_cipher_prefers_concrete_substitution_table_context() -> None:
    question = """
- substitution_table: PEYXMDHSJZNKACILBQTUWROGFV (provided in CONTEXT)
### Question:
Context:
cipher_type: substitution
substitution_table: PEYXMDHSJZNKACILBQTUWROGFV
Ciphertext: "EJVVQSVFORJQ"
"""
    assert solve_cipher(question) == "```python\n[['BIZZRHZYWVIR']]\n```"


def test_cipher_compiles_reel_then_caesar_shift_pipeline() -> None:
    question = """
{"cipher_type": "reel_shift", "reels": ['YJTIBGMKEHOUZLCWRNVFXQADSP', 'XYSPQORKMATJEGCZIDFULHBNWV', 'OIEWCLJRTSXGHQABKZFDYMVPNU', 'JLSNZIMFQBWGEDYAOXCKHUPRTV', 'XBAGDLZWMEUHRJPNTQIYKSOVFC', 'MIOCULYJTFEAQRWPDHGKBZNVSX'], "shift_key": 9}
- Reverse Caesar Shift Transposition, then Reverse Reel Substitution.
### Question:
Ciphertext: "JURBUPZKIVBOWUVRDUBF"
"""
    assert solve_cipher(question) == "```python\n[['QUOLDHXHKIKTRUYZEUDN']]\n```"


def test_cipher_parses_bulleted_grid_sequence() -> None:
    question = """
- grids:
  - [['A', 'B'], ['C', 'D']]
  - [['C', 'D'], ['A', 'B']]
- Encryption Steps:
- For each block of 2 characters, select the next grid.
- Replace with the character one row below and one column to the right.
### Question:
Plaintext: "ABCD"
"""
    assert solve_cipher(question) == "```python\n[['DCBA']]\n```"


def test_cipher_compiles_swap_then_raw_xor_pipeline() -> None:
    question = """
- Apply Swap Cipher at index pairs: (14, 17), (2, 10).
- Apply XOR Cipher with a bitwise XOR operation with the key 177.
### Question:
Plaintext: "GUJODCFZKRDDXPPQXV"
"""
    expected = "".join(chr(value) for value in (246, 228, 245, 254, 245, 242, 247, 235, 250, 227, 251, 245, 233, 225, 231, 224, 233, 225))
    assert solve_cipher(question).splitlines()[1] == repr([[expected]])


def test_cipher_compiles_letter_key_caesar_context() -> None:
    question = """
Context: {"cipher_type": "caesar_shift", "shift_key": "B"}
### Question:
Plaintext: "IXRBI"
"""
    assert solve_cipher(question) == "```python\n[['JYSCJ']]\n```"


def test_cipher_parses_equals_form_coordinate_headers() -> None:
    question = """
- GRID = [['M', 'Z', 'S', 'D', 'P'], ['K', 'N', 'F', 'L', 'Q'], ['G', 'A', 'O', 'X', 'U'], ['W', 'R', 'Y', 'V', 'C'], ['B', 'T', 'E', 'H', 'I']]
- ROW_HEADERS = MKGWB
- COLUMN_FOOTERS = BTEHI
### Question:
Plaintext: "IMXUNXNNZKD"
"""
    assert solve_cipher(question) == "```python\n[['BIMBGHGIKTGHKTKTMTKBMH']]\n```"


def test_cipher_dispatches_both_matrix_indices_shift() -> None:
    question = """
- matrix: [['Y', 'H', 'C', 'Z', 'E'], ['T', 'D', 'A', 'I', 'O'], ['Q', 'U', 'R', 'M', 'V'], ['G', 'N', 'X', 'P', 'B'], ['L', 'W', 'K', 'F', 'S']]
- shift: 2
- Shift both the row and column indices by the shift value.
### Question:
Plaintext: "ODLIOECS"
"""
    assert solve_cipher(question) == "```python\n[['NPAGNUVD']]\n```"


def test_cipher_parses_encrypted_data_and_reverses_element_moving() -> None:
    question = """
- Method: elements moving
- Direction: left
- Shift: 3
- Shift the elements to the left during encryption and right during decryption.
### Question:
Encrypted Data: "GICBEFE"
"""
    assert solve_cipher(question) == "```python\n[['EFEGICB']]\n```"


def test_cipher_compiles_shift_amount_caesar() -> None:
    question = """
- shift_amount: 17
- Shift letters left during decryption, wrapping around the alphabet.
### Question:
Ciphertext: "LVIPQCBML"
"""
    assert solve_cipher(question) == "```python\n[['UERYZLKVU']]\n```"


def test_cipher_parses_compact_string_three_grids() -> None:
    question = """
- grid1: QWERTYUIOPASDFGHJKLZXCVBNM# (3 rows, 9 columns)
- grid2: QWERTYUIOPASDFGHJKLZXCVBNM# (9 rows, 3 columns, row-wise)
- grid3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
- Ciphertext for pair: l1_col + grid3_digit + l2_row.
### Question:
Ciphertext: "043622174626046317363898898"
"""
    assert solve_cipher(question) == "```python\n[['PPUIZDUZPLRCDS']]\n```"


def test_cipher_restores_sorted_letters_from_original_indices() -> None:
    question = """
- Sort the letters alphabetically.
method_parameters: {'original_indices': ['6', '7', '4', '8', '9', '1', '11', '10', '12', '2', '0', '3', '5']}
### Question:
Ciphertext: "BBCEIJJMNPUZZ"
"""
    assert solve_cipher(question) == "```python\n[['UJPZCZBBEIMJN']]\n```"


def test_cipher_dispatches_rotating_sbox_wording() -> None:
    question = """
- S-box: {'0': '15', '1': '10', '2': '7', '3': '5', '4': '9', '5': '3', '6': '13', '7': '0', '8': '14', '9': '8', '10': '4', '11': '6', '12': '1', '13': '2', '14': '11', '15': '12'}
- Inverse S-box: {'15': '0', '10': '1', '7': '2', '5': '3', '9': '4', '3': '5', '13': '6', '0': '7', '14': '8', '8': '9', '4': '10', '6': '11', '1': '12', '2': '13', '11': '14', '12': '15'}
- Key: b'1234567890ABCDEF'
- Permute by rotating left by 1 bit.
### Question:
Plaintext: NARTELYWWCWXDXEUZZQTEGOCBB
"""
    assert solve_cipher(question) == "```python\n[['2938868B2B3E80818A2680972181399D9C8F9C8B2B222B343B2C9986938C9784']]\n```"


def test_cipher_parses_parenthesized_reversed_shift_alphabets() -> None:
    question = """
- Reverse mapping using reversed alphabet (ZYXWVUTSRQPONMLKJIHGFEDCBA).
- Shift forward 4 places in standard alphabet (ABCDEFGHIJKLMNOPQRSTUVWXYZ).
- Substitution mapping using substitution alphabet (RFDJUHABCEGIKLMNOPQSTVWXYZ).
### Question:
Plaintext: "NEJBDNCHTVKNRQS"
"""
    assert solve_cipher(question) == "```python\n[['OZTDROFWGCSOKLI']]\n```"


def test_cipher_reverses_salt_and_dual_mapping_pipeline() -> None:
    question = """
- Vowel Map: {'A': 'M', 'E': 'N', 'I': 'B', 'O': 'V', 'U': 'C'}
- Consonant Map: {'B': 'D', 'C': 'F', 'D': 'G', 'F': 'H', 'G': 'J', 'H': 'K', 'J': 'L', 'K': 'P', 'L': 'Q', 'M': 'R', 'N': 'S', 'P': 'T', 'Q': 'W', 'R': 'X', 'S': 'Y', 'T': 'Z', 'V': 'A', 'W': 'E', 'X': 'I', 'Y': 'O', 'Z': 'U'}
- Salt: KKN
- Reverse Flag: True
### Question:
Ciphertext: "KIYGNLHIRIRKLTSDLSPP"
"""
    assert solve_cipher(question) == "```python\n[['JBNPJHMXMXFJEDSXH']]\n```"


def test_cipher_accepts_transposed_sequence_alias() -> None:
    question = """
- Transposed_sequence: ['1', '4', '0', '6', '5', '2', '3']
- Block_size: 7
- Padding_char: $
### Question:
Ciphertext: "UYQJYVHXCQMOBOANC$$OH"
"""
    assert solve_cipher(question) == "```python\n[['QUVHYYJQXBOCOMCAOHN']]\n```"


def test_cipher_compiles_plain_mapping_dictionary() -> None:
    question = """
- Mapping: {'A': 'B', 'B': 'C', 'C': 'D', 'D': 'E', 'E': 'F', 'F': 'G', 'G': 'H', 'H': 'I', 'I': 'J', 'J': 'K', 'K': 'L', 'L': 'M', 'M': 'N', 'N': 'O', 'O': 'P', 'P': 'Q', 'Q': 'R', 'R': 'S', 'S': 'T', 'T': 'U', 'U': 'V', 'V': 'W', 'W': 'X', 'X': 'Y', 'Y': 'Z', 'Z': 'A'}
- Replace each letter using the mapping.
### Question:
Ciphertext: "OFDKCLCFNDRCNZUXNARJ"
"""
    assert solve_cipher(question) == "```python\n[['NECJBKBEMCQBMYTWMZQI']]\n```"


def test_cipher_compiles_mapping_then_index_swap() -> None:
    question = """
mapping: {'A': 'E', 'B': 'H', 'C': 'N', 'D': 'M', 'E': 'Z', 'F': 'F', 'G': 'L', 'H': 'B', 'I': 'A', 'J': 'X', 'K': 'P', 'L': 'J', 'M': 'W', 'N': 'S', 'O': 'T', 'P': 'K', 'Q': 'I', 'R': 'O', 'S': 'R', 'T': 'G', 'U': 'Q', 'V': 'U', 'W': 'C', 'X': 'D', 'Y': 'Y', 'Z': 'V'}
inverse_mapping: {'E': 'A', 'H': 'B', 'N': 'C', 'M': 'D', 'Z': 'E', 'F': 'F', 'L': 'G', 'B': 'H', 'A': 'I', 'X': 'J', 'P': 'K', 'J': 'L', 'W': 'M', 'S': 'N', 'T': 'O', 'K': 'P', 'I': 'Q', 'O': 'R', 'R': 'S', 'G': 'T', 'Q': 'U', 'U': 'V', 'C': 'W', 'D': 'X', 'Y': 'Y', 'V': 'Z'}
swap_indices: (5, 14)
### Question:
Plaintext: "LRPBSFLBSBKBFRSPC"
"""
    assert solve_cipher(question) == "```python\n[['JOKHRRJHRHPHFOFKN']]\n```"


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


def test_cipher_parses_bold_markdown_parameter() -> None:
    question = '**Shift Value:** 8\nCaesar Cipher\n### Question:\nCiphertext: "B"'
    assert solve_cipher(question) == "```python\n[['T']]\n```"


def test_cipher_accepts_caesar_rotation_amount() -> None:
    question = '**Cipher Type:** Caesar Cipher\n- Rotation Amount: 7\n### Question:\nCiphertext: "C"'
    assert solve_cipher(question) == "```python\n[['V']]\n```"


def test_cipher_applies_positional_ascii_changes() -> None:
    question = "- even_position_value: 10\n- odd_position_value: 5"
    encrypted = _solve_positional_ascii(question, "encrypt", "UAIUA")
    assert encrypted == "_<SPK"
    assert _solve_positional_ascii(question, "decrypt", encrypted) == "UAIUA"


def test_cipher_random_ascii_respects_inactive_threshold() -> None:
    question = """
- use_permutation: True
- permutation_key: ['3', '6', '4', '8', '9', '1', '0', '2', '7', '5']
- permutation_threshold: 12
- shift_value: 0
- use_ascii_adjustment: False
"""
    assert _solve_random_ascii(question, "encrypt", "BSCWFBTAOJ") == "BSCWFBTAOJ"


def test_cipher_decodes_header_coordinate_pairs() -> None:
    question = """
grid: ["['M', 'Z', 'S', 'D', 'P']", "['K', 'N', 'F', 'L', 'Q']", "['G', 'A', 'O', 'X', 'U']", "['W', 'R', 'Y', 'V', 'C']", "['B', 'T', 'E', 'H', 'I']"]
row_headers: ['M', 'K', 'G', 'W', 'B']
col_bottoms: ['P', 'Q', 'U', 'C', 'I']
"""
    assert _solve_header_coordinates(question, "decrypt", "BIMPGIKUGIMPKI") == "IMUFUMQ"


def test_cipher_applies_named_rotation_before_reverse() -> None:
    question = """
- Steps: ['elements_rotation', 'elements_reverse']
- Rotation Direction: right
- Rotation Amount: 4
### Question:
Non Encrypted Data: "sRflRPmu"
"""
    assert solve_cipher(question) == "```python\n[['lfRsumPR']]\n```"


def test_cipher_random_ascii_allows_none_inactive_permutation() -> None:
    question = """
- use_permutation: False
- permutation_key: None
- permutation_threshold: 6
- shift_value: -1
- use_ascii_adjustment: True
- ascii_adjustment_value: -9
"""
    assert _solve_random_ascii(question, "decrypt", "OOC") == "YYM"


def test_cipher_compiles_dictionary_polybius_square() -> None:
    question = "- Polybius Square:\n  - {'F': '14', 'K': '45', 'O': '66'}"
    assert _solve_polybius_mapping(question, "encrypt", "FKO") == "144566"
    assert _solve_polybius_mapping(question, "decrypt", "144566") == "FKO"


def test_cipher_transposes_rows_by_output_column_order() -> None:
    question = 'transposed_sequence_list: [1, 4, 0, 6, 5, 2, 3]'
    ciphertext = _solve_row_transposition(question, "encrypt", "FZOVWDNWEKXLITQTZNR")
    assert ciphertext == "ZWFNDOVELWTIKXTRQ$$ZN"
    assert _solve_row_transposition(question, "decrypt", ciphertext) == "FZOVWDNWEKXLITQTZNR"


def test_cipher_applies_modular_exponent_per_character() -> None:
    question = "Encryption exponent (e): 263\nModulus (n): 299"
    assert _solve_modular_exponent(question, "MIM") == "233,213,233"


def test_cipher_orders_reverse_before_insertion() -> None:
    question = "Insertion character: O\nInsertion position: 6"
    encrypted = _solve_reverse_insert(question, "encrypt", "BLZGHYIZPB")
    assert encrypted == "BPZIYHOGZLB"
    assert _solve_reverse_insert(question, "decrypt", encrypted) == "BLZGHYIZPB"


def test_cipher_decodes_byte_literal_sbox_key() -> None:
    from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_20 import _solve_sbox_block

    question = """
- Key: b'\\x124Vx\\x90\\xab\\xcd\\xef'
- S_BOX: {'0': '15', '1': '10', '2': '7', '3': '5', '4': '9', '5': '3', '6': '13', '7': '0', '8': '14', '9': '8', '10': '4', '11': '6', '12': '1', '13': '2', '14': '11', '15': '12'}
- INV_S_BOX: {'15': '0', '10': '1', '7': '2', '5': '3', '9': '4', '3': '5', '13': '6', '0': '7', '14': '8', '8': '9', '4': '10', '6': '11', '1': '12', '2': '13', '11': '14', '12': '15'}
"""
    encrypted = _solve_sbox_block(question, "encrypt", "ABCDEFGH")
    assert _solve_sbox_block(question, "decrypt", encrypted) == "ABCDEFGH"


def test_cipher_composes_signed_circular_shift_before_dictionary_substitution() -> None:
    rule = """
- Circular Shift (Pushpop): apply shift_value, positive right and negative left.
- Substitution: apply substitution_key after the shift.
shift_value: -2
substitution_key: {'A': 'D', 'B': 'E', 'C': 'F', 'D': 'A', 'E': 'B', 'F': 'C'}
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDEF"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "FABCDE"'
    assert solve_cipher(encrypt_question) == "```python\n[['FABCDE']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDEF']]\n```"


def test_cipher_reverses_before_uppercase_hex_encoding() -> None:
    rule = """
- Mapping Type: reverse
- Hex Encoding: True
- Reverse the plaintext, then convert it to uppercase hexadecimal.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "JBVGSE"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "45534756424A"'
    assert solve_cipher(encrypt_question) == "```python\n[['45534756424A']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['JBVGSE']]\n```"


def test_cipher_recognizes_nested_polybius_mapping_assignment() -> None:
    question = """
- polybius_square:
    - polybius_square = {'X': '13', 'I': '55', 'B': '35', 'Z': '31', 'M': '23'}
### Question:
Plaintext: "XIIBZMX"
"""
    assert solve_cipher(question) == "```python\n[['13555535312313']]\n```"


def test_cipher_accepts_spaced_permutation_xor_hex_parameters() -> None:
    rule = """
- Permutation Order: ['2', '0', '1']
- XOR Key: 1
- Shift Value: 3
- Shift Condition: None
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "424043"'
    assert solve_cipher(encrypt_question) == "```python\n[['424043']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_composes_payload_length_shift_with_mapping_table() -> None:
    rule = """
- Mapping Table: {'A': 'Z', 'B': 'Y', 'C': 'X', 'D': 'W', 'E': 'V', 'F': 'U'}
- Calculate the shift key by taking the length of the plaintext modulo 26.
- Shift forward, then substitute using the mapping table.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "WVU"'
    assert solve_cipher(encrypt_question) == "```python\n[['WVU']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_dispatches_reverse_chunks_without_method_label() -> None:
    rule = "- Chunk size: 2\n- Split pattern: reverse_chunks"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDEFG"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BADCFEG"'
    assert solve_cipher(encrypt_question) == "```python\n[['BADCFEG']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDEFG']]\n```"


def test_cipher_dispatches_reverse_even_lines_columnar_wording() -> None:
    rule = """
- Maximum characters per line: 3
- Reverse even lines.
- Read the grid column by column, separating columns with '#'.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDE"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "AE#BD#C"'
    assert solve_cipher(encrypt_question) == "```python\n[['AE#BD#C']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDE']]\n```"


def test_cipher_compiles_swap_caesar_scaled_ascii_pipeline() -> None:
    rule = """
- swap_enabled: True
- caesar_key: -1
- multiply_factor: 2
- Swap adjacent characters, apply Caesar, multiply ASCII, and join with commas.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCD"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "130,180,134,132"'
    assert solve_cipher(encrypt_question) == "```python\n[['130,180,134,132']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCD']]\n```"


def test_cipher_dispatches_inline_rotated_matrix_grids() -> None:
    rule = """
- 8 Rotated 5x5 Matrix Grids
  Grid 1: [['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'H', 'I', 'J'], ['K', 'L', 'M', 'N', 'O'], ['P', 'Q', 'R', 'S', 'T'], ['U', 'V', 'W', 'X', 'Y']]
- Replace with the position shifted one row down and one column to the right.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "A"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "G"'
    assert solve_cipher(encrypt_question) == "```python\n[['G']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['A']]\n```"


def test_cipher_compiles_hex_rotate_reverse_pipeline() -> None:
    rule = """
- hexadecimal_encoding: True
- rearrangement_type: reverse
- rotation_amount: 2
- rotation_direction: left
"""
    encrypt_question = rule + '\n### Question:\nNon Encrypted Data: "ab"'
    decrypt_question = rule + '\n### Question:\nEncrypted Data: "1626"'
    assert solve_cipher(encrypt_question) == "```python\n[['1626']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ab']]\n```"


def test_cipher_skips_disabled_hex_stage_in_rotate_reverse_pipeline() -> None:
    rule = """
{"hexadecimal_encoding": false, "rearrangement_type": "reverse",
 "rotation_amount": 1, "rotation_direction": "right"}
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "abcd"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "cbad"'
    assert solve_cipher(encrypt_question) == "```python\n[['cbad']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['abcd']]\n```"


def test_cipher_compiles_decimal_digit_matrix_addition() -> None:
    rule = """
- method: combined_cipher
- matrix_key: ['1', '2']
- decomposition_factor: 10
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "AB"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "7778"'
    assert solve_cipher(encrypt_question) == "```python\n[['7778']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AB']]\n```"


def test_cipher_decodes_explicit_hexadecimal_xor_key() -> None:
    rule = """
- Key: Hexadecimal string provided in the context.
- Convert the hexadecimal key to bytes.
method: XOR_HEX
key: 0f
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "A"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "4e"'
    assert solve_cipher(encrypt_question) == "```python\n[['4e']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['A']]\n```"


def test_cipher_uses_context_key_length_as_caesar_shift() -> None:
    rule = """
- Shift value is determined by the length of the key modulo the length of the alphabet.
key: TEST
alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "EFG"'
    assert solve_cipher(encrypt_question) == "```python\n[['EFG']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_dispatches_literal_caesar_cipher_type() -> None:
    rule = "- Rotation Amount: 7\n- Cipher Type: caesar"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "HIJ"'
    assert solve_cipher(encrypt_question) == "```python\n[['HIJ']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_dispatches_spaced_header_coordinate_labels() -> None:
    rule = """
Grid: [['A', 'B'], ['C', 'D']]
Row Headers: ['X', 'Y']
Column Bottoms: ['M', 'N']
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "AD"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "XMYN"'
    assert solve_cipher(encrypt_question) == "```python\n[['XMYN']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AD']]\n```"


def test_cipher_uses_last_concrete_keyword_value() -> None:
    rule = """
- keyword: Provided in context
- Shift by the corresponding letter in the repeated keyword.
keyword: B
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BCD"'
    assert solve_cipher(encrypt_question) == "```python\n[['BCD']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_reverses_partition_sized_blocks() -> None:
    rule = "partition_size: 3\nmodification_type: reverse"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDEFGH"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "CBAFEDHG"'
    assert solve_cipher(encrypt_question) == "```python\n[['CBAFEDHG']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDEFGH']]\n```"


def test_cipher_composes_repetition_with_alphabetical_key() -> None:
    rule = "method: repetition_alphabetical\nrepetition_factor: 2\nalphabetical_key: BC"
    encrypt_question = rule + '\n### Question:\nPlaintext: "AZ"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BCAB"'
    assert solve_cipher(encrypt_question) == "```python\n[['BCAB']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AZ']]\n```"


def test_cipher_extracts_heading_style_non_encrypted_payload() -> None:
    question = """
- Caesar Shift with shift: 1
- Reverse the characters.
- Convert to ASCII values using the delimiter.
delimiter: ,
### NON ENCRYPTED DATA:
ABC
"""
    assert solve_cipher(question) == "```python\n[['68,67,66']]\n```"


def test_cipher_parses_affine_parameters_from_prose() -> None:
    rule = "Use the affine cipher with the alphabet 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', A=5, and B=8. A_inv=21."
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "INS"'
    assert solve_cipher(encrypt_question) == "```python\n[['INS']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_decodes_zero_based_misspelled_grid_coordinates() -> None:
    rule = """
- 5x5 Gird:
  - A B C D E
  - F G H I K
  - L M N O P
  - Q R S T U
  - V W X Y Z
- row index and column index (starting from 0)
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "HI"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "1213"'
    assert solve_cipher(encrypt_question) == "```python\n[['1213']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['HI']]\n```"


def test_cipher_accepts_length_mapping_wording_without_article() -> None:
    rule = """
mapping_table: {'A': 'Z', 'B': 'Y', 'C': 'X', 'D': 'W'}
Calculate shift_key: length of plaintext modulo 26.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "A"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "Y"'
    assert solve_cipher(encrypt_question) == "```python\n[['Y']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['A']]\n```"


def test_cipher_dispatches_reverse_every_second_row() -> None:
    rule = """
max_line_length: 3
Reverse every second row, then read column by column separated by '#'.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDE"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "AE#BD#C"'
    assert solve_cipher(encrypt_question) == "```python\n[['AE#BD#C']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDE']]\n```"


def test_cipher_replaces_counted_element_token_reversibly() -> None:
    rule = "method: elements_counting\nelement_to_count: C\nReplace with COUNTED."
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "ABCOUNTEDCOUNTED"'
    assert solve_cipher(encrypt_question) == "```python\n[['ABCOUNTEDCOUNTED']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCC']]\n```"


def test_cipher_dispatches_cycling_key_caesar_wording() -> None:
    rule = """
- Key: B
- Determine the corresponding key character by cycling through the key.
- Shift by its alphabetical position (A=0).
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BCD"'
    assert solve_cipher(encrypt_question) == "```python\n[['BCD']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_dispatches_spaced_column_footers() -> None:
    rule = """
Grid: [['A', 'B'], ['C', 'D']]
Row Headers: "XY"
Column Footers: "MN"
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "AD"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "XMYN"'
    assert solve_cipher(encrypt_question) == "```python\n[['XMYN']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AD']]\n```"


def test_cipher_dispatches_even_numbered_lines_right_to_left() -> None:
    rule = """
max_chars_per_line: 3
Write even-numbered lines from right to left, then read column by column with '#'.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDE"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "AE#BD#C"'
    assert solve_cipher(encrypt_question) == "```python\n[['AE#BD#C']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDE']]\n```"


def test_cipher_reads_shift_from_modification_parameters() -> None:
    rule = "Modification Type: shift\nModification Parameters: {'shift_value': '5'}"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "FGH"'
    assert solve_cipher(encrypt_question) == "```python\n[['FGH']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_composes_rotation_mapping_and_binary_encoding() -> None:
    rule = """
Rotation Amount: 1
Mapping Rule: {'A': 'C', 'B': 'D', 'C': 'A', 'D': 'B'}
Binary Encoding Scheme: ASCII
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "AB"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "0100010001000011"'
    assert solve_cipher(encrypt_question) == "```python\n[['0100010001000011']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AB']]\n```"


def test_cipher_indexes_vigenere_result_in_custom_alphabet() -> None:
    rule = """
standard_alphabet: "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
custom_alphabet: "BCDEFGHIJKLMNOPQRSTUVWXYZA"
keyword: B
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "CDE"'
    assert solve_cipher(encrypt_question) == "```python\n[['CDE']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_shifts_ascii_with_optional_rearrangement() -> None:
    rule = "shift_value: -1\nrearrangement: reverse\nShift its ASCII value."
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BA@"'
    assert solve_cipher(encrypt_question) == "```python\n[['BA@']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_fractionates_grid_coordinates() -> None:
    rule = """
grid = [['A', 'B'], ['C', 'D']]
Collect all row indices and column indices separately.
Concatenate row indices and column indices.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "AC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BA"'
    assert solve_cipher(encrypt_question) == "```python\n[['BA']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AC']]\n```"


def test_cipher_multiplies_ascii_from_nested_context_key() -> None:
    rule = "Context: {'cipher_type': 'ascii_multiply', 'cipher_params': {'k_q_x': '2'}}\nMultiply ASCII values."
    encrypt_question = rule + '\n### Question:\nPlaintext: "AB"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "130,132"'
    assert solve_cipher(encrypt_question) == "```python\n[['130,132']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AB']]\n```"


def test_cipher_preserves_flat_ascii_multiply_key_form() -> None:
    rule = "matrix_key: 2\nMultiply ASCII values."
    encrypt_question = rule + '\n### Question:\nPlaintext: "AB"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "130,132"'
    assert solve_cipher(encrypt_question) == "```python\n[['130,132']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AB']]\n```"


def test_cipher_treats_lookup_table_string_as_substitution_alphabet() -> None:
    rule = "Lookup Table: BCDEFGHIJKLMNOPQRSTUVWXYZA"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BCD"'
    assert solve_cipher(encrypt_question) == "```python\n[['BCD']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_dispatches_vigenere_simple_type() -> None:
    rule = "Cipher Type: vigenere_simple\nKey: B"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BCD"'
    assert solve_cipher(encrypt_question) == "```python\n[['BCD']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_accepts_unquoted_substitution_matrix_string() -> None:
    rule = "Substitution Matrix: BCDEFGHIJKLMNOPQRSTUVWXYZA\nStandard Alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BCD"'
    assert solve_cipher(encrypt_question) == "```python\n[['BCD']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_uses_standard_morse_dictionary_when_not_serialized() -> None:
    rule = "Morse code dictionary: Mapping each letter and number to Morse code."
    encrypt_question = rule + '\n### Question:\nPlaintext: "AZ0"'
    decrypt_question = rule + '\n### Question:\nCiphertext: ".- --.. -----"'
    assert solve_cipher(encrypt_question) == "```python\n[['.- --.. -----']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AZ0']]\n```"


def test_cipher_applies_named_conditional_reverse() -> None:
    rule = """
Condition Type: even_length
Operation if Condition Met: none
Operation if Condition Not Met: reverse
"""
    odd_question = rule + '\n### Question:\nPlaintext: "ABC"'
    even_question = rule + '\n### Question:\nPlaintext: "ABCD"'
    assert solve_cipher(odd_question) == "```python\n[['CBA']]\n```"
    assert solve_cipher(even_question) == "```python\n[['ABCD']]\n```"


def test_cipher_executes_insertion_only_serialized_operations() -> None:
    rule = "operations: [{'type': 'insertion', 'char': 'X', 'index': 0}, {'type': 'insertion', 'char': 'Z', 'index': 2}]"
    encrypt_question = rule + '\n### Question:\nPlaintext: "AB"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "XAZB"'
    assert solve_cipher(encrypt_question) == "```python\n[['XAZB']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AB']]\n```"


def test_cipher_parses_symbol_mapping_with_apostrophe_value() -> None:
    rule = "Character Mapping: {'A': '^', 'E': ''', 'Z': '3'}\nReverse Character Mapping."
    encrypt_question = rule + '\n### Question:\nPlaintext: "AEZ"'
    decrypt_question = rule + '''\n### Question:\nCiphertext: "^'3"'''
    assert solve_cipher(encrypt_question) == "```python\n[[\"^'3\"]]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AEZ']]\n```"


def test_cipher_reads_composed_alphabet_shift_from_context() -> None:
    rule = """
standard_alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
reversed_alphabet: ZYXWVUTSRQPONMLKJIHGFEDCBA
substitution_alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
Shift this index forward by `shift`.
shift: 1
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "A"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "A"'
    assert solve_cipher(encrypt_question) == "```python\n[['A']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['A']]\n```"


def test_cipher_reads_composed_alphabet_shift_value_alias() -> None:
    rule = """
standard_alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
reversed_alphabet: ZYXWVUTSRQPONMLKJIHGFEDCBA
substitution_alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
shift_value: 1
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A"') == "```python\n[['A']]\n```"


def test_cipher_accepts_code_to_letter_polybius_dictionary() -> None:
    rule = "Polybius Square: {'11': 'A', '12': 'B', '13': 'C'}"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "111213"'
    assert solve_cipher(encrypt_question) == "```python\n[['111213']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_treats_zero_cells_as_grille_holes_when_stated() -> None:
    rule = """
Grid Template:
template: ['[0, 1]', '[1, 1]']
Rotate the template four times and fill where the template has '0'.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCD"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "ABDC"'
    assert solve_cipher(encrypt_question) == "```python\n[['ABDC']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCD']]\n```"


def test_cipher_treats_none_index_operation_as_unrestricted() -> None:
    rule = "Key: A\nuse_ascii: False\nreverse_output: False\nindex_operation: none"
    encrypt_question = rule + '\n### Question:\nPlaintext: "AB"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "NO"'
    assert solve_cipher(encrypt_question) == "```python\n[['NO']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AB']]\n```"


def test_cipher_accepts_encrypted_chars_coordinate_alias() -> None:
    rule = """
matrix: [['A', 'B'], ['C', 'D']]
encrypted_chars: XY
Concatenate all row characters and then all column characters.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "AD"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "XYXY"'
    assert solve_cipher(encrypt_question) == "```python\n[['XYXY']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['AD']]\n```"


def test_cipher_parses_numbered_text_three_grids() -> None:
    rule = """
- Grid 1:
  - ABC
  - DEF
- Grid 2:
  - AB
  - CD
  - EF
- Grid 3:
  - 12
  - 34
- The ciphertext for the pair uses column from Grid 1, digit from Grid 3, and row from Grid 2.
- Encryption Steps:
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ACACAC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "011011011"'
    assert solve_cipher(encrypt_question) == "```python\n[['011011011']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ACACAC']]\n```"


def test_cipher_reduces_reverse_string_steps_by_parity() -> None:
    even_rule = "steps: [{'method': 'reverse_string'}, {'method': 'reverse_string'}]"
    odd_rule = "steps: [{'method': 'reverse_string'}]"
    assert solve_cipher(even_rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['ABC']]\n```"
    assert solve_cipher(odd_rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['CBA']]\n```"


def test_cipher_does_not_treat_encryption_steps_heading_as_serialized_steps() -> None:
    question = """
- Encryption Steps:
  - Reverse the plaintext string.
Context: reverse_string
### Question:
Plaintext: "ABC"
"""
    assert solve_cipher(question) == "```python\n[['CBA']]\n```"


def test_cipher_dispatches_verbose_matrix_diagonal_shift() -> None:
    rule = """
Matrix: [['A', 'B'], ['C', 'D']]
Shift: 1
Shift the row index and column index of the character by the shift value.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "A"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "D"'
    assert solve_cipher(encrypt_question) == "```python\n[['D']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['A']]\n```"


def test_cipher_rotates_even_and_odd_indices_in_opposite_directions() -> None:
    rule = """
cipher_method: conditional_rotation_cipher
key: 1
If the index is even, rotate right; if the index is odd, rotate left.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDE"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BADCF"'
    assert solve_cipher(encrypt_question) == "```python\n[['BADCF']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDE']]\n```"


def test_cipher_dispatches_underscore_substitution_map() -> None:
    rule = "substitution_map = {'A': '!', 'B': '@', 'C': '#'}"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "!@#"'
    assert solve_cipher(encrypt_question) == "```python\n[['!@#']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_parses_prose_only_right_rotation_amount() -> None:
    rule = "Apply a right shift rearrangement. The shift amount for this encryption is 2."
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDE"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "DEABC"'
    assert solve_cipher(encrypt_question) == "```python\n[['DEABC']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDE']]\n```"


def test_cipher_uses_preinverted_permutation_key_when_stated() -> None:
    rule = "Permutation Key: [2, 0, 1]\nCalculate the inverse permutation key."
    decrypt_question = rule + '\n### Question:\nCiphertext: "ABC"'
    assert solve_cipher(decrypt_question) == "```python\n[['BCA']]\n```"


def test_cipher_reverses_after_inverse_alphabet_mapping() -> None:
    rule = "Alphabet Mapping: {'A': 'B', 'B': 'C', 'C': 'A'}\nReverse the plaintext string."
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "ACB"'
    assert solve_cipher(encrypt_question) == "```python\n[['ACB']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_reads_substitution_dictionary_from_context_key() -> None:
    rule = "cipher_type: substitution\nkey: {'A': 'C', 'B': 'A', 'C': 'B'}"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABC"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "CAB"'
    assert solve_cipher(encrypt_question) == "```python\n[['CAB']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABC']]\n```"


def test_cipher_dispatches_descriptive_three_grid_representation() -> None:
    rule = """
- grid1: [['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O'], ['P', 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K'], ['L', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', '#']]
- grid2: [['Q', 'W', 'E'], ['R', 'T', 'Y'], ['U', 'I', 'O'], ['P', 'A', 'S'], ['D', 'F', 'G'], ['H', 'J', 'K'], ['L', 'Z', 'X'], ['C', 'V', 'B'], ['N', 'M', '#']]
- grid3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
- The encrypted representation of the pair concatenates the three coordinates.
### Question:
Plaintext: "UAEYOXTPV"
"""
    assert solve_cipher(rule) == "```python\n[['623231836413498898']]\n```"


def test_cipher_composes_caesar_transposition_and_substitution() -> None:
    rule = """
- shift_value: -16
- transposition_sequence: ['8', '5', '9', '1', '7', '0', '6', '3', '4', '2']
- substitution_alphabet: FZWDQBHGJYAUKNLEOIPSTMXVRC
- column_width: 10
- Step 1: Caesar Shift
- Step 2: Transposition
- Step 3: Substitution
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "ZHSMIYUQYXQZBFHOPJEIVNRCNRNGEF"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "JJGIFYQXPWLRPYSFCEIULZEVOBVKVZ"'
    assert solve_cipher(encrypt_question) == "```python\n[['JJGIFYQXPWLRPYSFCEIULZEVOBVKVZ']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ZHSMIYUQYXQZBFHOPJEIVNRCNRNGEF']]\n```"


def test_cipher_random_ascii_accepts_spaced_parameter_names() -> None:
    rule = """
- Cipher Name: RandomCipher
- Use Permutation: True
- Permutation Key: ['0', '9', '3', '5', '7', '1', '8', '2', '4', '6', '10']
- Permutation Threshold: 13
- Shift Value: -2
- Use ASCII Adjustment: True
- ASCII Adjustment Value: 2
"""
    question = rule + '\n### Question:\nCiphertext: "GENHNHVJAME"'
    assert solve_cipher(question) == "```python\n[['GENHNHVJAME']]\n```"


def test_cipher_decodes_minimal_context_ascii_multiplication() -> None:
    question = 'Context: matrix_key: 10\nEncrypted Data: "750,850,820,770,800,670,720,720,710,710,650,780,800,850,800"'
    assert solve_cipher(question) == "```python\n[['KURMPCHHGGANPUP']]\n```"


def test_cipher_dispatches_three_grid_segment_wording() -> None:
    rule = """
- grid1: ['QWERTYUIO', 'PASDFGHJK', 'LZXCVBNM#']
- grid2: ['QWE', 'RTY', 'UIO', 'PAS', 'DFG', 'HJK', 'LZX', 'CVB', 'NM#']
- grid3: ['123', '456', '789']
- Construct a 3-digit ciphertext segment from the three grid coordinates.
### Question:
Plaintext: "UBJMWINCYRNO"
"""
    assert solve_cipher(rule) == "```python\n[['637758122677511692']]\n```"


def test_cipher_dispatches_parenthesized_coordinate_transpose() -> None:
    rule = """
- 5x5 Matrix: [['O', 'W', 'D', 'R', 'X'], ['F', 'K', 'C', 'U', 'I'], ['Y', 'J', 'N', 'Q', 'A'], ['L', 'S', 'Z', 'B', 'V'], ['T', 'G', 'E', 'H', 'M']]
- Replace it with the character at the transposed position (column, row).
### Question:
Ciphertext: "TVGIYCFKWZ"
"""
    assert solve_cipher(rule) == "```python\n[['XHIGDJWKFQ']]\n```"


def test_cipher_executes_reverse_only_serialized_operations() -> None:
    rule = "Operations: [{'type': 'reverse', 'start_index': 1, 'end_index': 3}]"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ABCDE"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "ADCBE"'
    assert solve_cipher(encrypt_question) == "```python\n[['ADCBE']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ABCDE']]\n```"


def test_cipher_dispatches_rsa_like_modular_exponent() -> None:
    rule = 'Context: {"cipher_type": "rsa_like", "e": 263, "n": 299}\ny = (x ^ e) mod n.'
    question = rule + '\n### Question:\nPlaintext: "IUTRIUTS"'
    assert solve_cipher(question) == "```python\n[['213,197,89,62,213,197,89,281']]\n```"


def test_cipher_accepts_underscore_named_conditional_reverse() -> None:
    rule = """
- condition_type: odd_length
- operation_if_condition_met: none
- operation_if_condition_not_met: reverse
"""
    odd_question = rule + '\n### Question:\nCiphertext: "YAKAFIFQCYAAWFO"'
    even_question = rule + '\n### Question:\nCiphertext: "ABCD"'
    assert solve_cipher(odd_question) == "```python\n[['YAKAFIFQCYAAWFO']]\n```"
    assert solve_cipher(even_question) == "```python\n[['DCBA']]\n```"


def test_cipher_composes_signed_rotation_then_index_swaps() -> None:
    rule = "method: rotation_swap_cipher\nrotation_amount: -5\nswap_indices: ['(5, 8)']"
    encrypt_question = rule + '\n### Question:\nPlaintext: "ZGFKTGYLFWI"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "GYLFWFZGIKT"'
    assert solve_cipher(encrypt_question) == "```python\n[['GYLFWFZGIKT']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ZGFKTGYLFWI']]\n```"


def test_cipher_executes_raw_xor_method_order() -> None:
    plaintext = "UWRLPSPBHELFH"
    rule = "method_order: ['xor']\nxor_key: 14"
    question = rule + f'\n### Question:\nPlaintext: "{plaintext}"'
    expected = "".join(chr(ord(char) ^ 14) for char in plaintext)
    assert solve_cipher(question) == f"```python\n[['{expected.replace(chr(92), chr(92) * 2)}']]\n```"


def test_cipher_dispatches_collect_rows_then_columns_fractionation() -> None:
    rule = """
- Cipher Grid: [['U', 'B', 'I', 'L', 'A'], ['N', 'T', 'C', 'D', 'E'], ['F', 'G', 'H', 'K', 'M'], ['O', 'P', 'Q', 'R', 'S'], ['V', 'W', 'X', 'Y', 'Z']]
- Collect all row indices and then all column indices.
- Concatenate row indices and column indices.
### Question:
Plaintext: "XGOFPZH"
"""
    assert solve_cipher(rule) == "```python\n[['XQSHNBX']]\n```"


def test_cipher_ignores_trailing_morse_separator() -> None:
    rule = "Morse code dictionary mapping uppercase letters to Morse code.\nSplit the ciphertext by '/'."
    question = rule + '\n### Question:\nCiphertext: "--./--./--../...-/--/.--/...-/-.-./"'
    assert solve_cipher(question) == "```python\n[['GGZVMWVC']]\n```"


def test_cipher_parses_unspaced_bulleted_three_grid_headers() -> None:
    rule = """
- Grid1:
    - QWERTYUIO
    - PASDFGHJK
    - LZXCVBNM#
- Grid2:
    - QWE
    - RTY
    - UIO
    - PAS
    - DFG
    - HJK
    - LZX
    - CVB
    - NM#
- Grid3:
    - 123
    - 456
    - 789
- Encryption Steps:
- The ciphertext for the pair concatenates the three grid coordinates.
### Question:
Ciphertext: "382045211"
"""
    assert solve_cipher(rule) == "```python\n[['CIPHER']]\n```"


def test_cipher_infers_hex_key_from_corresponding_byte_wording() -> None:
    rule = """
- cipher_method: xor
- key: 21773777cc6eba32ce700c19be1204d0
- Convert the ciphertext from hexadecimal to bytes.
- XOR each byte with the corresponding byte from the key.
"""
    question = rule + '\n### Question:\nCiphertext: "69327b3b834eed7d9c3c48"'
    assert solve_cipher(question) == "```python\n[['HELLO WORLD']]\n```"


def test_cipher_dispatches_spaced_modular_exponent_formula() -> None:
    rule = "Calculate y = (x ^ e) mod n.\nContext: e=263, n=299"
    encrypt_question = rule + '\n### Question:\nPlaintext: "PLKCXTWV"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "103,233,103,156,55,103,89,4,228,23,247,89,197,62,222"'
    assert solve_cipher(encrypt_question) == "```python\n[['228,240,4,241,17,89,55,226']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['ZMZNWZTKPEATURB']]\n```"


def test_cipher_reverses_ragged_hex_chunks() -> None:
    rule = """
- encoding_method: hexadecimal
- split_size: 4
- split_delimiter: _
- concatenation_order: reversed
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "vGsqs"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "73_7371_7647"'
    assert solve_cipher(encrypt_question) == "```python\n[['73_7371_7647']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['vGsqs']]\n```"


def test_cipher_infers_hex_key_from_corresponding_byte_of_key() -> None:
    rule = """
- cipher_method: xor
- key: 852c6bda6210b5b3153e32e2298b4436
- XOR each byte with the corresponding byte of the key.
- Convert the result to a hexadecimal string.
"""
    question = rule + '\n### Question:\nPlaintext: "HELLO WORLD"'
    assert solve_cipher(question) == "```python\n[['cd6927962d30e2fc477276']]\n```"


def test_cipher_recovers_consecutive_malformed_grid_list() -> None:
    rule = """
- grids: [[
    ['P', 'H', 'I', 'L', 'S'],
    ['A', 'B', 'C', 'D', 'E'],
    ['F', 'G', 'K', 'M', 'N'],
    ['O', 'Q', 'R', 'T', 'U'],
    ['V', 'W', 'X', 'Y', 'Z']
], [[
    ['V', 'W', 'X', 'Y', 'Z'],
    ['P', 'H', 'I', 'L', 'S'],
    ['A', 'B', 'C', 'D', 'E'],
    ['F', 'G', 'K', 'M', 'N'],
    ['O', 'Q', 'R', 'T', 'U']
]]
- alphabet: ABCDEFGHIKLMNOPQRSTUVWXYZ
- Replace it with the character at the position shifted one step down and one step right.
- Divide the ciphertext into blocks of 5 characters and shift one step up and one step left.
### Question:
Ciphertext: "CFEEW"
"""
    assert solve_cipher(rule) == "```python\n[['HELLO']]\n```"


def test_cipher_dispatches_named_index_coordinate_transpose() -> None:
    rule = """
- matrix: [['P', 'H', 'O', 'J', 'C'], ['R', 'E', 'D', 'Q', 'Z'], ['X', 'G', 'V', 'F', 'N'], ['L', 'K', 'I', 'B', 'S'], ['A', 'Y', 'M', 'W', 'U']]
- Replace each letter with the letter at row index c_idx and column index r_idx.
### Question:
Plaintext: "COEOAYXWIOQ"
"""
    assert solve_cipher(rule) == "```python\n[['AXEXCZOSFXK']]\n```"


def test_cipher_dispatches_ascii_8bit_binary_string_wording() -> None:
    rule = "Convert each character to an 8-bit binary string using ASCII."
    decrypt_question = rule + '\n### Question:\nEncrypted data: "010010000100001101001000010011010101001001001110"'
    encrypt_question = rule + '\n### Question:\nNon-encrypted data: "HCHMRN"'
    assert solve_cipher(decrypt_question) == "```python\n[['HCHMRN']]\n```"
    assert solve_cipher(encrypt_question) == "```python\n[['010010000100001101001000010011010101001001001110']]\n```"


def test_cipher_applies_permutation_to_partial_final_block() -> None:
    rule = "permutation: ['0', '2', '1', '3']\ninverse_permutation: ['0', '2', '1', '3']"
    encrypt_question = rule + '\n### Question:\nPlaintext: "QRFNSL"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "QFRNSL"'
    assert solve_cipher(encrypt_question) == "```python\n[['QFRNSL']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['QRFNSL']]\n```"


def test_cipher_composes_caesar_shift_with_morse_encoding() -> None:
    rule = """
- Encryption methods: ['mapping_update', 'morse_code_encoding']
- Mapping update type: caesar_shift
- Shift value: 18
- Morse code table: {'A': '.-', 'B': '-...', 'C': '-.-.', 'D': '-..', 'E': '.', 'F': '..-.', 'G': '--.', 'H': '....', 'I': '..', 'J': '.---', 'K': '-.-', 'L': '.-..', 'M': '--', 'N': '-.', 'O': '---', 'P': '.--.', 'Q': '--.-', 'R': '.-.', 'S': '...', 'T': '-', 'U': '..-', 'V': '...-', 'W': '.--', 'X': '-..-', 'Y': '-.--', 'Z': '--..'}
- Use '/' to separate morse code for each character.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "WMEQFKOGIQ"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "---/./.--/../-..-/-.-./--./-.--/.-/.."'
    assert solve_cipher(encrypt_question) == "```python\n[['---/./.--/../-..-/-.-./--./-.--/.-/..']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['WMEQFKOGIQ']]\n```"


def test_cipher_dispatches_ascii_value_modular_exponent_formula() -> None:
    rule = "ciphertext = (ASCII value)^e mod n.\ne: 263\nn: 299"
    question = rule + '\n### Question:\nPlaintext: "XQTYYS"'
    assert solve_cipher(question) == "```python\n[['17,48,89,84,84,281']]\n```"


def test_cipher_composes_key_insertion_and_keyed_modification() -> None:
    rule = "key: ZNEU\nmethod_sequence: ['insertion', 'modification']"
    encrypt_question = rule + '\n### Question:\nPlaintext: "PJYHHGP"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "OWCTGUKHO"'
    assert solve_cipher(encrypt_question) == "```python\n[['OWCTGUKHO']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['PJYHHGP']]\n```"


def test_cipher_dispatches_implicit_rotated_base_grid_sequence() -> None:
    rule = """
- grids: A list of 8 5x5 grids, initialized from a base grid and rotated.
- base_grid: [['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z']]
- For each block i, select grid grids[i % 8].
- Replace each character at (r, c) with the character at ((r+1)%5, (c+1)%5).
### Question:
Plaintext: "HAKWMKKIAGDW"
"""
    assert solve_cipher(rule) == "```python\n[['CGTIUTTDGRNI']]\n```"


def test_cipher_combined_numeric_matrix_supports_multiply_without_reversal() -> None:
    rule = "operation_type: multiply\nkey: 3\nreverse_lines: False\nmatrix_cols: 3\ncipher_type: combined_cipher"
    encrypt_question = rule + '\n### Question:\nPlaintext: "EXELXNZHQAZ"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "207,264,207,228,264,234,270,216,243,195,270"'
    assert solve_cipher(encrypt_question) == "```python\n[['207,264,207,228,264,234,270,216,243,195,270']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['EXELXNZHQAZ']]\n```"


def test_cipher_combined_numeric_matrix_preserves_quoted_reverse_flag() -> None:
    rule = '''"cipher_type": "combined_cipher",
"operation_type": "add",
"key": 2,
"reverse_lines": true,
"matrix_cols": 3'''
    question = rule + '\n### Question:\nPlaintext: "UOFSSJUYAJP"'
    assert solve_cipher(question) == "```python\n[['72,81,87,76,85,85,67,91,87,82,76']]\n```"


def test_cipher_dispatches_underscore_pattern_substitution_parameters() -> None:
    rule = "alphabet_order: NKQFCUVORHXALYIDZBJWTMEPGS\nshift_pattern: ['2', '0', '-1', '-6']\nuse_hex_encoding: False"
    question = rule + '\n### Question:\nCiphertext: "HYVYGXGQXLSFRGFAD"'
    assert solve_cipher(question) == "```python\n[['DNTWWKJTGMUMXYYYR']]\n```"


def test_cipher_decodes_quoted_json_sbox_byte_key() -> None:
    rule = r'''"KEY": "b'\x124Vx\x90\xab\xcd\xef'",
"S_BOX": {"0": "15", "1": "10", "2": "7", "3": "5", "4": "9", "5": "3", "6": "13", "7": "0", "8": "14", "9": "8", "10": "4", "11": "6", "12": "1", "13": "2", "14": "11", "15": "12"},
"INV_S_BOX": {"15": "0", "10": "1", "7": "2", "5": "3", "9": "4", "3": "5", "13": "6", "0": "7", "14": "8", "8": "9", "4": "10", "6": "11", "1": "12", "2": "13", "11": "14", "12": "15"}
Inverse permute each byte by rotating right and substitute nibble-wise using INV_S_BOX.'''
    question = rule + '\n### Question:\nCiphertext: "7A201FCAC866C4712D2819648F27E996"'
    assert solve_cipher(question) == "```python\n[['HELLO WORLD']]\n```"


def test_cipher_dispatches_generic_shift_amount_caesar_wording() -> None:
    rule = "Shift Amount: 8\nShift it forward by 8 positions in the alphabet."
    question = rule + '\n### Question:\nCiphertext: "MACHMPFCBGQBZLAN"'
    assert solve_cipher(question) == "```python\n[['ESUZEHXUTYITRDSF']]\n```"


def test_cipher_dispatches_zero_cell_grille_template_wording() -> None:
    rule = """
- Template: [[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1]]
- Rotate the template 4 times counter-clockwise.
- If the template cell is 0, extract the corresponding grid character.
### Question:
Ciphertext: "S#####VW##UGD###"
"""
    assert solve_cipher(rule) == "```python\n[['VWGDSU']]\n```"


def test_cipher_transposes_structured_matrix_payload() -> None:
    rule = "The encryption operation is matrix transposition by swapping rows and columns."
    question = rule + '\n### Question:\nNON ENCRYPTED DATA: [[74, 44], [61, 25]]'
    assert solve_cipher(question) == "```python\n[['[74, 61], [44, 25]']]\n```"


def test_cipher_dispatches_key_length_modulo_alphabet_wording() -> None:
    rule = 'The shift value is the length of the key modulo the length of the alphabet.\nkey: RVKVTC\nalphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    question = rule + '\n### Question:\nCiphertext: "EASYNIHNTQDOEEMMX"'
    assert solve_cipher(question) == "```python\n[['YUMSHCBHNKXIYYGGR']]\n```"


def test_cipher_executes_multiple_element_swaps_in_order() -> None:
    rule = "method: elements_swap\nswap_indices: ['(3, 8)', '(7, 9)', '(1, 5)', '(10, 6)', '(2, 0)']"
    encrypt_question = rule + '\n### Question:\nPlaintext: "OSZYQUYBXDY"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "ZUOXQSYDYBY"'
    assert solve_cipher(encrypt_question) == "```python\n[['ZUOXQSYDYBY']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['OSZYQUYBXDY']]\n```"


def test_cipher_parses_question_prefixed_payload_and_four_grids() -> None:
    rule = """
- grid1 and grid4 provide plaintext coordinates; grid2 and grid3 provide ciphertext coordinates.
- cipher_type: grid_cipher
- grids: ["[['K', 'L', 'M', 'N', 'O'], ['P', 'R', 'S', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'H', 'I', 'J']]", "[['E', 'C', 'H', 'O', 'A'], ['B', 'D', 'F', 'G', 'I'], ['J', 'K', 'L', 'M', 'N'], ['P', 'R', 'S', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z']]", "[['V', 'O', 'R', 'T', 'E'], ['X', 'A', 'B', 'C', 'D'], ['F', 'G', 'H', 'I', 'J'], ['K', 'L', 'M', 'N', 'P'], ['S', 'U', 'W', 'Y', 'Z']]", "[['K', 'L', 'M', 'N', 'O'], ['P', 'R', 'S', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'H', 'I', 'J']]"]
Question: Ciphertext: "PF"
"""
    assert solve_cipher(rule) == "```python\n[['AV']]\n```"


def test_cipher_reverses_lookup_dictionary_for_decryption() -> None:
    rule = "lookup_table: {'A': 'Y', 'B': 'T', 'C': 'Q', 'D': 'O', 'E': 'I', 'F': 'X', 'G': 'K', 'H': 'E', 'I': 'W', 'J': 'F', 'K': 'D', 'L': 'M', 'M': 'G', 'N': 'B', 'O': 'A', 'P': 'N', 'Q': 'J', 'R': 'C', 'S': 'P', 'T': 'L', 'U': 'R', 'V': 'U', 'W': 'Z', 'X': 'S', 'Y': 'H', 'Z': 'V'}"
    question = rule + '\n### Question:\nCiphertext: "MQEHFSKPFORV"'
    assert solve_cipher(question) == "```python\n[['LCHYJXGSJDUZ']]\n```"


def test_cipher_preserves_column_delimiters_for_every_even_line_wording() -> None:
    rule = """
- max_line_length: 5
- For every even line, reverse its characters.
- Read the grid column by column.
- Add a '#' after each column.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "BDRLMBWPQ"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BQ#DP#RW#LB#M#"'
    assert solve_cipher(encrypt_question) == "```python\n[['BQ#DP#RW#LB#M#']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['BDRLMBWPQ']]\n```"


def test_cipher_reads_key_from_bulleted_heading() -> None:
    rule = "Method: Concatenation\nKey:\n- FAODBWPQ\nAppend the Key to the end of the Plaintext."
    question = rule + '\n### Question:\nPlaintext: "YZJNKSXXYXOP"'
    assert solve_cipher(question) == "```python\n[['YZJNKSXXYXOPFAODBWPQ']]\n```"


def test_cipher_shifts_each_character_by_its_index() -> None:
    rule = "method: elements_counting\nShift this position forward by i positions."
    encrypt_question = rule + '\n### Question:\nPlaintext: "LIIGFZN"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "LJKJJET"'
    assert solve_cipher(encrypt_question) == "```python\n[['LJKJJET']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['LIIGFZN']]\n```"


def test_cipher_decodes_ascii_integer_list_payload() -> None:
    rule = "Ciphertext: A list of integers. Convert each integer based on ASCII encoding."
    question = rule + '\n### Question:\nCiphertext: [65, 84, 87, 70, 69, 79, 88, 81, 69, 89, 76, 78, 66, 89, 66]'
    assert solve_cipher(question) == "```python\n[['ATWFEOXQEYLNBYB']]\n```"


def test_cipher_parses_colonless_heading_payload_for_adjacent_swap() -> None:
    question = """
method: adjacent_swap
NON ENCRYPTED DATA
WDVQSYGNZTI
"""
    assert solve_cipher(question) == "```python\n[['DWQVYSNGTZI']]\n```"


def test_cipher_composes_adjacent_swap_and_caesar_in_directional_order() -> None:
    rule = """
Encryption Steps:
- Swap adjacent characters.
- Map each letter to another letter by shifting it forward by 3 positions in the alphabet.
Decryption Steps:
- Reverse map each letter by shifting it backward by 3 positions in the alphabet.
- Swap adjacent characters.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "SYGBOBNMSVHZKLAP"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "BVEJERPQYVCKONSD"'
    assert solve_cipher(encrypt_question) == "```python\n[['BVEJERPQYVCKONSD']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['SYGBOBNMSVHZKLAP']]\n```"


def test_cipher_separates_and_rejoins_plaintext_elements() -> None:
    rule = """
Preparation:
- Separator: '-'
Encryption Steps:
- Decompose elements of the plaintext string.
- Use '-' to separate each element.
Decryption Steps:
- Split the ciphertext string by '-'.
- Combine the elements to get the plaintext string.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "HMVPSG"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "H-M-V-P-S-G"'
    assert solve_cipher(encrypt_question) == "```python\n[['H-M-V-P-S-G']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['HMVPSG']]\n```"


def test_cipher_reverses_substitution_conditional_shift_pipeline() -> None:
    rule = """
Cipher Type: combined_cipher
Substitution Map:
- substitution_map: {'A': 'P', 'B': 'Z', 'C': 'E', 'D': 'M', 'E': 'K', 'F': 'W', 'G': 'D', 'H': 'B', 'I': 'R', 'J': 'G', 'K': 'T', 'L': 'Y', 'M': 'H', 'N': 'L', 'O': 'J', 'P': 'F', 'Q': 'N', 'R': 'I', 'S': 'Q', 'T': 'S', 'U': 'X', 'V': 'O', 'W': 'V', 'X': 'A', 'Y': 'C', 'Z': 'U'}
Inverse Substitution Map:
- inverse_substitution_map: {'P': 'A', 'Z': 'B', 'E': 'C', 'M': 'D', 'K': 'E', 'W': 'F', 'D': 'G', 'B': 'H', 'R': 'I', 'G': 'J', 'T': 'K', 'Y': 'L', 'H': 'M', 'L': 'N', 'J': 'O', 'F': 'P', 'N': 'Q', 'I': 'R', 'Q': 'S', 'S': 'T', 'X': 'U', 'O': 'V', 'V': 'W', 'A': 'X', 'C': 'Y', 'U': 'Z'}
Shift Values:
- shift_even: -5
- shift_odd: 5
Operation Sequence: ['matrix_substitution', 'conditional_shift', 'reverse']
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "NYEZOGTFLPXCX"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "VJVKTBNIEZFHG"'
    assert solve_cipher(encrypt_question) == "```python\n[['VJVKTBNIEZFHG']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['NYEZOGTFLPXCX']]\n```"


def test_cipher_maps_characters_to_zero_based_lookup_indices() -> None:
    rule = """
lookup_table: ABCDEFGHIJKLMNOPQRSTUVWXYZ
separator: ;
Output: Encrypted data is a string of indices separated by the separator.
Find the index of the character in the lookup_table.
Split the encrypted data string into indices using the separator.
"""
    encrypt_question = rule + "\n### Question:\nNon-encrypted data: PLLLH"
    decrypt_question = rule + "\n### Question:\nEncrypted data: 15;11;11;11;7"
    assert solve_cipher(encrypt_question) == "```python\n[['15;11;11;11;7']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['PLLLH']]\n```"


def test_cipher_strips_backticks_from_permutation_shift_condition() -> None:
    rule = """
Permutation Order: `permutation_order: ['2', '10', '5', '9', '0', '6', '7', '1', '4', '8', '3']`
XOR Key: `xor_key: 17`
Shift Value: `shift_value: 1`
Shift Condition: `shift_condition: odd_length`
Permute the plaintext, XOR each character, convert to hexadecimal, then shift each hexadecimal pair.
"""
    encrypt_question = rule + '\n### Question:\nPlaintext: "IEDVGHHSICN"'
    decrypt_question = rule + '\n### Question:\nCiphertext: "56605A53595A4355575948"'
    assert solve_cipher(encrypt_question) == "```python\n[['56605A53595A4355575948']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['IEDVGHHSICN']]\n```"


def test_cipher_recognizes_key_length_modulo_wording() -> None:
    rule = "Calculate the shift value by taking the length of the key modulo the length of the alphabet (26)."
    context = "\ncipher_type: substitution\nkey: ESGESK\nalphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    encrypt_question = rule + context + '\n### Question:\nPlaintext: "OHOQGYHTGDYCJOGY"\nKey: ESGESK'
    decrypt_question = rule + context + '\n### Question:\nCiphertext: "UNUWMENZMJEIPUME"\nKey: ESGESK'
    assert solve_cipher(encrypt_question) == "```python\n[['UNUWMENZMJEIPUME']]\n```"
    assert solve_cipher(decrypt_question) == "```python\n[['OHOQGYHTGDYCJOGY']]\n```"


def test_cipher_fractionates_adfgvx_rows_then_columns() -> None:
    rule = """
Matrix (6x6):
['R', 'U', 'A', '0', 'Q', 'B']
['D', '2', 'W', 'K', 'S', '1']
['H', '4', '5', 'F', 'T', 'Z']
['Y', 'C', 'G', 'X', '7', 'L']
['9', '8', 'I', '3', 'P', 'N']
['6', 'J', 'V', 'O', 'E', 'M']
Encrypted characters: ADFGVX
Concatenate all row encrypted characters and then all column encrypted characters.
"""
    ciphertext = "FXVDFFXAFGXAVFVGVGGAVAFV"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "TVPKTFORTYVQ"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == "```python\n[['TVPKTFORTYVQ']]\n```"


def test_cipher_search_pattern_replacement_is_directional() -> None:
    rule = 'Pattern: "ov"\nReplacement: "VO"\nReplace all occurrences of the Pattern with the Replacement.\nContext: method: search_pattern'
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "moveov"') == "```python\n[['mVOeVO']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "mVOeVO"') == "```python\n[['moveov']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "QguxEofmqh"') == "```python\n[['QguxEofmqh']]\n```"


def test_cipher_composes_substitution_xor_and_reverse() -> None:
    rule = """
Substitution Table: {'A': "'", 'D': '!', 'E': '_', 'G': ';', 'H': '#', 'I': '[', 'Q': '\\\\', 'T': '4', 'X': ',', 'Y': '-', 'Z': ')'}
XOR Key:
- 19
Substitute each character in the plaintext using the substitution table.
Perform a bitwise XOR operation on the ASCII value of each substituted character with the XOR Key.
Reverse the resulting XORed string.
"""
    ciphertext = "H?(L:0O''4L2>"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "YDEATTQHZEGXI"') == f"```python\n[[{ciphertext!r}]]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == "```python\n[['YDEATTQHZEGXI']]\n```"


def test_cipher_pushpop_reverses_in_both_directions() -> None:
    rule = "Method: Pushpop Cipher\nContext: method: pushpop\nSimply reverse the order of the characters in the input text."
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "Me6o9yjes7K5S8jSZ9I"') == "```python\n[['I9ZSj8S5K7sejy9o6eM']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "I9ZSj8S5K7sejy9o6eM"') == "```python\n[['Me6o9yjes7K5S8jSZ9I']]\n```"


def test_cipher_recovers_cp1252_xor_bytes() -> None:
    rule = "Cipher type: xor\nxor_key: 218\nConvert the resulting value back to a character."
    ciphertext = bytes([0x9F, 0x8B, 0x9B, 0x94, 0x91, 0x82, 0x93, 0x8A, 0x96]).decode("cp1252")
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == "```python\n[['EQANKXIPL']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "EQANKXIPL"') == "```python\n[[" + repr(ciphertext) + "]]\n```"


def test_cipher_applies_structured_matrix_operation_cyclically() -> None:
    rule = '''
For each element, perform the operation with the corresponding matrix element. Cycle through the matrix if the data is larger.
### Context:
{"method": "matrix_operation", "matrix": ["[3, 3]", "[4, 1]"], "operation": "add"}
'''
    assert solve_cipher(rule + '\n### Question:\nEncrypted data: [[12, 13]]') == "```python\n[['[9, 10]']]\n```"
    assert solve_cipher(rule + '\n### Question:\nNon-encrypted data: [[9, 10]]') == "```python\n[['[12, 13]']]\n```"


def test_cipher_gather_reverse_alias_is_involutive() -> None:
    rule = "method: gather\ntype: reverse\nReverse the order of the characters."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "jyrjr"') == "```python\n[['rjryj']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "rjryj"') == "```python\n[['jyrjr']]\n```"


def test_cipher_accumulates_cycling_keyword_shifts() -> None:
    rule = """
Keyword: HRKQYOZERL
Initial Shift: 5
Determine the shift value based on the current keyword character (cycling through the keyword).
Accumulate the shift value to the initial shift.
Spaces remain unchanged.
"""
    plaintext = "THOWPYX VQCRLALGL"
    ciphertext = "FKBZQNL NZWSDCDWP"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_reads_quoted_numeric_modification_parameter() -> None:
    rule = """
Method: modification
Modification_type: shift
Modification_params: {'shift_value': '3'}
Shift each letter backward or forward modulo 26.
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "SLNNJMMUNYVI"') == "```python\n[['PIKKGJJRKVSF']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "PIKKGJJRKVSF"') == "```python\n[['SLNNJMMUNYVI']]\n```"


def test_cipher_dispatches_context_serialized_four_grid_pairs() -> None:
    rule = """
4 Girds
Find the corresponding letter `C1` in `GRID2` and `C2` in `GRID3`.
Context: {'cipher_type': 'grid', 'grids': ["['KLMNO', 'PRSTU', 'VWXYZ', 'ABCDE', 'FGHIJ']", "['ECHOA', 'BDFGI', 'JKLMN', 'PRSTU', 'VWXYZ']", "['VORTE', 'XABCD', 'FGHIJ', 'KLMNP', 'SUWYZ']", "['KLMNO', 'PRSTU', 'VWXYZ', 'ABCDE', 'FGHIJ']"]}
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "HELLOZORLD"') == "```python\n[['XPCOAJAACN']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "XPCOAJAACN"') == "```python\n[['HELLOZORLD']]\n```"


def test_cipher_recognizes_zero_based_positional_shift_wording() -> None:
    rule = "Method: elements_counting\nShift by the index of the letter in the plaintext (starting from 0)."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AOXAPZQLAUP"') == "```python\n[['APZDTEWSIDZ']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "APZDTEWSIDZ"') == "```python\n[['AOXAPZQLAUP']]\n```"


def test_cipher_cancels_two_explicit_reverse_steps() -> None:
    rule = """
Step 1: Conditional Operation
If condition is met: reverse
If condition is not met: reverse
Step 2: Elements Reverse
Operation: reverse
Step 3: Elements Deletion
Operation: none
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "WFYXOMHILD"') == "```python\n[['WFYXOMHILD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "WFYXOMHILD"') == "```python\n[['WFYXOMHILD']]\n```"


def test_cipher_counts_quoted_key_character_as_hex_prefix() -> None:
    rule = "Key character: 'g'\nCount the occurrences of the key character.\nPrepend the hexadecimal count followed by a hyphen."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "btyPm"') == "```python\n[['0-btyPm']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "0-btyPm"') == "```python\n[['btyPm']]\n```"


def test_cipher_dispatches_formula_style_inverse_matrix_shift() -> None:
    rule = """
Matrix: [['T', 'D', 'I', 'H', 'V'], ['O', 'S', 'L', 'X', 'F'], ['Y', 'N', 'B', 'R', 'G'], ['A', 'P', 'W', 'U', 'M'], ['Z', 'Q', 'E', 'K', 'C']]
Shift: 4
original_r = (r - shift) % 5
original_c = (c - shift) % 5
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "TFWRGE"') == "```python\n[['SYKMAH']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "SYKMAH"') == "```python\n[['TFWRGE']]\n```"


def test_cipher_dispatches_plural_named_three_grids() -> None:
    rule = """
grids1: [['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O'], ['P', 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K'], ['L', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', '#']]
grids2: [['Q', 'W', 'E'], ['R', 'T', 'Y'], ['U', 'I', 'O'], ['P', 'A', 'S'], ['D', 'F', 'G'], ['H', 'J', 'K'], ['L', 'Z', 'X'], ['C', 'V', 'B'], ['N', 'M', '#']]
grids3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
For each pair, form a triple from the column index, grids3 digit, and row index.
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "660076838"') == "```python\n[['HELLO']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "HELLO"') == "```python\n[['660076838']]\n```"


def test_cipher_accepts_row_down_column_right_grid_wording() -> None:
    grids = [
        "[['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z']]",
        "[['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U']]",
        "[['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N']]",
        "[['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E']]",
        "[['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S']]",
    ]
    grids = grids + grids[:3]
    rule = f"Grids: {grids!r}\nShifted one row down and one column to the right."
    plaintext = "UAGZWLRRVDKIGBYQRQCLBLVI"
    ciphertext = "VGRPIEYYHNTDRKSXYXMEKEHD"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_shifts_ascii_by_keyword_then_reverses() -> None:
    rule = """
Keyword: KNLEMF
Shift by the ASCII value of the keyword character minus the ASCII value of 'A'.
Reverse the order of the shifted ASCII values.
"""
    plaintext = "YSDHDLICNNRDPTHIR"
    ciphertext = "^MSaZI^RYPSQPLO`c"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[[{ciphertext!r}]]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_prefers_concrete_context_keyword_over_placeholder() -> None:
    rule = """
keyword: User-defined keyword.
shift: User-defined shift number.
Keyword Permutation: list unique keyword letters, then remaining alphabet letters.
Shift Cipher: apply a Caesar shift.
### Context:
keyword: FOJJMQKCG
shift: 2
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "PPGLLKFRJDO"') == "```python\n[['PPLCCNKQMJD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "PPLCCNKQMJD"') == "```python\n[['PPGLLKFRJDO']]\n```"


def test_cipher_partitions_and_rejoins_by_delimiter() -> None:
    rule = "Method: elements_partition\nPartition Size: 4\nDelimiter: -\nDivide the plaintext into segments and join them with the delimiter."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDEFGHIJKL"') == "```python\n[['ABCD-EFGH-IJKL']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ABCD-EFGH-IJKL"') == "```python\n[['ABCDEFGHIJKL']]\n```"


def test_cipher_dispatches_odd_even_row_columnar_wording() -> None:
    rule = """
Fixed columns: 5
Maximum characters per line: 5
For odd rows, fill from left to right. For even rows, fill from right to left.
Read the matrix column by column. Separate each column in the ciphertext with a '#'.
"""
    plaintext = "IFKJJCRVLFOQZFBLZLFVSWXYROYCF"
    ciphertext = "IFOVSF#FLQFWC#KVZLXY#JRFZYO#JCBLR#"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"


def test_cipher_recognizes_unique_characters_of_keyword_wording() -> None:
    rule = """
Keyword: IJIURTZ
Alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
Generate a substitution key by first including the unique characters of the keyword, followed by remaining alphabet characters.
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "JCCRXJLHXTTHQS"') == "```python\n[['BIIDYBPNYEENUV']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "BIIDYBPNYEENUV"') == "```python\n[['JCCRXJLHXTTHQS']]\n```"


def test_cipher_reads_cipher_alphabets_rule_alias() -> None:
    rule = """
cipher_alphabets_rule = {'AB': 'NOPQRSTUVWXYZABCDEFGHIJKLM', 'CD': 'ZNOPQRSTUVWXYBCDEFGHIJKLMA', 'EF': 'YZNOPQRSTUVWXCDEFGHIJKLMAB', 'GH': 'XYZNOPQRSTUVWDEFGHIJKLMABC', 'IJ': 'WXYZNOPQRSTUVEFGHIJKLMABCD', 'KL': 'VWXYZNOPQRSTUFGHIJKLMABCDE', 'MN': 'UVWXYZNOPQRSTGHIJKLMABCDEF', 'OP': 'TUVWXYZNOPQRSHIJKLMABCDEFG', 'QR': 'STUVWXYZNOPQRIJKLMABCDEFGH', 'ST': 'RSTUVWXYZNOPQJKLMABCDEFGHI', 'UV': 'QRSTUVWXYZNOPKLMABCDEFGHIJ', 'WX': 'PQRSTUVWXYZNOLMABCDEFGHIJK', 'YZ': 'OPQRSTUVWXYZNMABCDEFGHIJKL'}
standard_alphabet = ABCDEFGHIJKLMNOPQRSTUVWXYZ
key = KEY
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "WORLD"') == "```python\n[['BDDTO']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BDDTO"') == "```python\n[['WORLD']]\n```"


def test_cipher_xors_hex_with_single_integer_byte_key() -> None:
    rule = "Key: An integer key for XOR operation.\nConvert the XOR value to a 2-digit hexadecimal string.\nContext:\nkey: 133"
    plaintext = "20eEa){yUZ;x 4>!"
    ciphertext = "B7B5E0C0E4ACFEFCD0DFBEFDA5B1BBA4"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[[{plaintext!r}]]\n```"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"


def test_cipher_normalizes_rendered_sim_symbol_for_reverse_mapping() -> None:
    rule = """
Output: A symbols string.
Encryption Table: {'D': '$', 'E': '%', 'L': '+', 'N': '~', 'Q': '0'}
Find the corresponding letter from the reversed Encryption Table.
"""
    ciphertext = "0+%$" + r"\sim"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == "```python\n[['QLEDN']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "QLEDN"') == "```python\n[['0+%$~']]\n```"


def test_cipher_composes_insertion_then_swap_in_directional_order() -> None:
    rule = "Insertion Index: 6\nInsertion Value: U\nSwap Indices: (2, 4)"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "FSIUHNUCAC"') == "```python\n[['FSHUINCAC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "FSHUINCAC"') == "```python\n[['FSIUHNUCAC']]\n```"


def test_cipher_rotates_letters_and_digits_before_morse() -> None:
    rule = "cipher_methods: ['rotation', 'morse_code']\nRotation shift: 22"
    plaintext = "0QQQU311U0Z2O0O"
    ciphertext = "..--- -- -- -- --.- ..... ...-- ...-- --.- ..--- ...- ....- -.- ..--- -.-"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_prefers_concrete_permutation_shift_condition() -> None:
    rule = """
shift_condition: A condition ('even_length' or 'odd_length').
permutation_order: ['0', '10', '7', '2', '3', '8', '9', '5', '6', '11', '1', '4']
xor_key: 54
shift_value: 1
shift_condition: even_length
"""
    plaintext = "DBZJVDAYVGYC"
    ciphertext = "7370706D7D61727378767561"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"


def test_cipher_dispatches_pushpop_as_named_caesar_shift() -> None:
    rule = "Method: pushpop\nShift Value: 11\nConvert to numerical representation (A=0, B=1, ..., Z=25)."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "TXFOUKCZTM"') == "```python\n[['EIQZFVNKEX']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "EIQZFVNKEX"') == "```python\n[['TXFOUKCZTM']]\n```"


def test_cipher_dispatches_xyz_three_grid_decryption_wording() -> None:
    rule = """
grid1: ['QWERTYUIO', 'PASDFGHJK', 'LZXCVBNM#']
grid2: ['QWE', 'RTY', 'UIO', 'PAS', 'DFG', 'HJK', 'LZX', 'CVB', 'NM#']
grid3: ['123', '456', '789']
For each of the three numbers xyz, interpret x as a grid1 column, y in grid3, and z as a grid2 row.
"""
    plaintext = "SCHWRCLWHTJN"
    ciphertext = "247650317080651748"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"


def test_cipher_serializes_zero_based_matrix_indices() -> None:
    rule = """
Substitution Matrix: [['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'H', 'I', 'K'], ['L', 'M', 'N', 'O', 'P'], ['Q', 'R', 'S', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z']]
encryption steps: [{'method': 'matrix_indices_lookup'}, {'method': 'elements_concatenation'}]
decryption steps: [{'method': 'matrix_value_lookup'}, {'method': 'elements_concatenation'}]
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "1204202023"') == "```python\n[['HELLO']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "HELLO"') == "```python\n[['1204202023']]\n```"


def test_cipher_dispatches_create_triple_three_grid_wording() -> None:
    rule = """
grids1: [['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O'], ['P', 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K'], ['L', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', '#']]
grids2: [['Q', 'W', 'E'], ['R', 'T', 'Y'], ['U', 'I', 'O'], ['P', 'A', 'S'], ['D', 'F', 'G'], ['H', 'J', 'K'], ['L', 'Z', 'X'], ['C', 'V', 'B'], ['N', 'M', '#']]
grids3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
Create a triple consisting of the first column index, grids3 digit, and second row index.
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "660076838"') == "```python\n[['HELLO']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "HELLO"') == "```python\n[['660076838']]\n```"


def test_cipher_reads_spaced_dictionary_substitution_key() -> None:
    rule = """
Substitution Key:
{'A': 'D', 'B': 'E', 'C': 'F', 'D': 'G', 'E': 'H', 'F': 'I', 'G': 'J', 'H': 'K', 'I': 'L', 'J': 'M', 'K': 'N', 'L': 'O', 'M': 'P', 'N': 'Q', 'O': 'R', 'P': 'S', 'Q': 'T', 'R': 'U', 'S': 'V', 'T': 'W', 'U': 'X', 'V': 'Y', 'W': 'Z', 'X': 'A', 'Y': 'B', 'Z': 'C', '0': '3', '1': '4', '2': '5', '3': '6', '4': '7', '5': '8', '6': '9', '7': '0', '8': '1', '9': '2'}
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "KHOOR ZRUOG 456"') == "```python\n[['HELLO WORLD 123']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "HELLO WORLD 123"') == "```python\n[['KHOOR ZRUOG 456']]\n```"


def test_cipher_shifts_index_before_keyword_substitution() -> None:
    rule = """
alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
key: TGFTTP
shift: 8
Create a substitution alphabet from the unique keyword letters and remaining alphabet.
Calculate the new index by adding the shift to the original index.
Replace with the letter at the new index in the substitution alphabet.
"""
    plaintext = "DLWIABXEZFWECPAXLWJRV"
    ciphertext = "JSAOEHBKDLAKIXEBSAQZP"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_transposes_cipher_matrix_alias() -> None:
    rule = """
Cipher Matrix:
cipher_matrix: [['E', 'P', 'M', 'I', 'T'], ['L', 'W', 'N', 'Z', 'S'], ['H', 'V', 'Q', 'C', 'K'], ['R', 'J', 'B', 'A', 'O'], ['G', 'D', 'X', 'F', 'Y']]
Encoding Type: matrix_substitution_v2
Use the transposed position (column, row) in the cipher matrix.
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "GXBFTTKCND"') == "```python\n[['TKCOGGXBVS']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "TKCOGGXBVS"') == "```python\n[['GXBFTTKCND']]\n```"


def test_cipher_swaps_endpoints_of_complete_intervals_only() -> None:
    rule = "Method: elements_swap\nSwap Interval: 3\nSwap the first character with the third character in each complete chunk."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "HHVMM"') == "```python\n[['VHHMM']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "VHHMM"') == "```python\n[['HHVMM']]\n```"


def test_cipher_dispatches_construct_three_digit_three_grid_wording() -> None:
    rule = """
grid1: ['QWERTYUIO', 'PASDFGHJK', 'LZXCVBNM#']
grid2: ['QWE', 'RTY', 'UIO', 'PAS', 'DFG', 'HJK', 'LZX', 'CVB', 'NM#']
grid3: ['123', '456', '789']
Construct a 3 digit ciphertext from the first column, grids3 digit, and second row.
"""
    plaintext = "FNSXLPTFKNQ"
    ciphertext = "448266073424848038"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_pushpop_circular_shift_then_substitution() -> None:
    rule = """
Pushpop (Circular Shift): positive shift moves right.
substitution_key: {'A': 'E', 'B': 'S', 'C': 'J', 'D': 'A', 'E': 'O', 'F': 'Z', 'G': 'X', 'H': 'I', 'I': 'B', 'J': 'F', 'K': 'Q', 'L': 'U', 'M': 'G', 'N': 'V', 'O': 'Y', 'P': 'H', 'Q': 'L', 'R': 'K', 'S': 'D', 'T': 'M', 'U': 'T', 'V': 'R', 'W': 'P', 'X': 'C', 'Y': 'W', 'Z': 'N'}
shift_value: 1
"""
    plaintext = "VDEYAUEKFTA"
    ciphertext = "ERAOWETOQZM"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_underscored_insert_swap_context() -> None:
    rule = "insertion_index: 6\ninsertion_value: C\nswap_indices: (2, 8)"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "FUKHEJALGGIQ"') == "```python\n[['FULHEJCAKGGIQ']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "FULHEJCAKGGIQ"') == "```python\n[['FUKHEJALGGIQ']]\n```"


def test_cipher_maps_then_rotates_in_directional_order() -> None:
    rule = """
Mapping Table: {'A': 'B', 'B': 'C', 'C': 'D', 'D': 'E', 'E': 'F', 'F': 'G', 'G': 'H', 'H': 'I', 'I': 'J', 'J': 'K', 'K': 'L', 'L': 'M', 'M': 'N', 'N': 'O', 'O': 'P', 'P': 'Q', 'Q': 'R', 'R': 'S', 'S': 'T', 'T': 'U', 'U': 'V', 'V': 'W', 'W': 'X', 'X': 'Y', 'Y': 'Z', 'Z': 'A'}
Rotation Amount: 5
Rotation Direction: right
Apply the mapping table, then rotate the resulting string.
"""
    plaintext = "QDYYGOMUY"
    ciphertext = "HPNVZREZZ"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"


def test_cipher_reads_line_length_for_alternating_columnar_layout() -> None:
    rule = "Line Length: 5\nIf it's an even line, reverse it.\nRead the grid column by column, separating columns with '#'."
    plaintext = "OQONZNYIYVYYJZ"
    ciphertext = "OVY#QYY#OIJ#NYZ#ZN"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"


def test_cipher_parses_inline_labeled_eight_grid_sequence() -> None:
    grids = [
        [['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z']],
        [['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U']],
        [['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N']],
        [['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S'], ['A', 'B', 'C', 'D', 'E']],
        [['A', 'B', 'C', 'D', 'E'], ['F', 'G', 'K', 'M', 'N'], ['O', 'Q', 'R', 'T', 'U'], ['V', 'W', 'X', 'Y', 'Z'], ['P', 'H', 'I', 'L', 'S']],
    ]
    grids = grids + grids[:3]
    rule = "\n".join(f"- Grid {index + 1}: {grid!r}" for index, grid in enumerate(grids))
    rule += "\nShifted one step down and one step to the right. Grid 1 through Grid 8."
    plaintext = "SNAIHTRRDPCED"
    ciphertext = "AOGDCZYYNBMFN"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_parses_bulleted_cipher_alphabets() -> None:
    rule = """
Key String: ZYSQ
Cipher Alphabets:
- AB: NOPQRSTUVWXYZABCDEFGHIJKLM
- CD: ZNOPQRSTUVWXYBCDEFGHIJKLMA
- EF: YZNOPQRSTUVWXCDEFGHIJKLMAB
- GH: XYZNOPQRSTUVWDEFGHIJKLMABC
- IJ: WXYZNOPQRSTUVEFGHIJKLMABCD
- KL: VWXYZNOPQRSTUFGHIJKLMABCDE
- MN: UVWXYZNOPQRSTGHIJKLMABCDEF
- OP: TUVWXYZNOPQRSHIJKLMABCDEFG
- QR: STUVWXYZNOPQRIJKLMABCDEFGH
- ST: RSTUVWXYZNOPQJKLMABCDEFGHI
- UV: QRSTUVWXYZNOPKLMABCDEFGHIJ
- WX: PQRSTUVWXYZNOLMABCDEFGHIJK
- YZ: OPQRSTUVWXYZNMABCDEFGHIJKL
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "YOAVEUNNP"') == "```python\n[['KARDSGJIB']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "KARDSGJIB"') == "```python\n[['YOAVEUNNP']]\n```"


def test_cipher_dispatches_spaced_elements_reverse_method() -> None:
    rule = "Context: method: elements reverse\nReverse the order of all elements."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "YMANDGSZJK"') == "```python\n[['KJZSGDNAMY']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "KJZSGDNAMY"') == "```python\n[['YMANDGSZJK']]\n```"


def test_cipher_dispatches_ascii_multiplication_from_division_prose() -> None:
    rule = "Key: k_q_x = 12\nDivide the integer by the key and convert it to the corresponding ASCII letter."
    ciphertext = "924,828,888,1068,1008,876"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == "```python\n[['MEJYTI']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "MEJYTI"') == f"```python\n[['{ciphertext}']]\n```"


def test_cipher_dispatches_unquoted_letter_shift_key() -> None:
    rule = "shift_key: 'E'\ncipher_type: 'caesar_shift'"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "KXFITRDZTQPYI"') == "```python\n[['OBJMXVHDXUTCM']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "OBJMXVHDXUTCM"') == "```python\n[['KXFITRDZTQPYI']]\n```"


def test_cipher_parses_quoted_grid_elements_with_shifted_by_wording() -> None:
    grids = [
        "[['A', 'B'], ['C', 'D']]",
        "[['C', 'D'], ['A', 'B']]",
    ]
    rule = f"grids: {grids!r}\nblock_size: 2\nShifted by one row down and one column to the right."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCD"') == "```python\n[['DCBA']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "DCBA"') == "```python\n[['ABCD']]\n```"


def test_cipher_parses_unquoted_numbered_reels() -> None:
    rule = """
Reel1: ABCEIGDJFVUYMHTQKZOLRXSPWN,
Reel2: "ACDEHFIJKTLMOUVYGZNPQXRWSB",
Reel3: ADKOMJUBGEPHSCZINXFYQRTVWL,
Reel4: "AEDCBIFGJHLKMRUOQVPTNWYXZS",
Reel5: AFNQUKDOPITJBRHCYSLWEMZVXG
Use reels in sequential order and replace each letter with the next character in the reel.
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "GBIFW"') == "```python\n[['DANGE']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "DANGE"') == "```python\n[['GBIFW']]\n```"


def test_cipher_composes_reel_substitution_with_signed_caesar_shift() -> None:
    rule = """
reels: ['KMXHDCNYBJEGTALWSUIPFORVQZ', 'ZXGPIYVOKRDSWLQAHCEFNUTJBM', 'WEQBISOMAKJVHNTDFUYRZGPLCX', 'QLUXWHABRTKVJDSOYFCZGEINMP']
shift_key: -1
Substitute each letter with the next letter in the current reel, then apply a Caesar shift.
"""
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "DKZNQUOGQYIY"') == "```python\n[['JWMSOYGWOMKC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "JWMSOYGWOMKC"') == "```python\n[['DKZNQUOGQYIY']]\n```"


def test_cipher_executes_conditional_reverse_segment_operation() -> None:
    rule = """
Context: operations: ["{'method': 'conditional', 'condition_type': 'uppercase', 'operation_type': 'reverse_segment', 'segment_indices': (0, 4)}"]
"""
    plaintext = "S0beafnE8aEZ"
    ciphertext = "aeb0SfnE8aEZ"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_parses_prose_declared_reel_list() -> None:
    reels = [
        'ABCEIGDJFVUYMHTQKZOLRXSPWN', 'ACDEHFIJKTLMOUVYGZNPQXRWSB',
        'ADKOMJUBGEPHSCZINXFYQRTVWL', 'AEDCBIFGJHLKMRUOQVPTNWYXZS',
        'AFNQUKDOPITJBRHCYSLWEMZVXG', 'AGPOCIXLURNDYZHWBJSQFKVMET',
        'AHXJEZBNIKPVROGSYDULCFMQTW', 'AIHPJOBWKCVFZLQERYNSUMGTDX',
        'AJDSKQOIVTZEFHGYUNLPMBXWCR', 'AKELBDFJGHONMTPRQSVZUXYWIC',
        'ALTMSXVQPNOHUWDIZYCGKRFBEJ', 'AMNFLHQGCUJTBYPZKXISRDVEWO',
        'ANCJILDHBMKGXUZTSWQYVORPFE',
    ]
    rule = f"Reels: A list of strings. In this case, the reels are: {reels!r}\nCycle through the reels and use the next character."
    plaintext = "HZNSCOIHRPXFL"
    ciphertext = "TNXAYCKPARVLD"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_implicit_one_step_uppercase_caesar() -> None:
    rule = "Replace an uppercase letter with the next uppercase letter in the alphabet. For decryption, use the previous uppercase letter in the alphabet."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AQDAZW"') == "```python\n[['BREBAX']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BREBAX"') == "```python\n[['AQDAZW']]\n```"


def test_cipher_prefers_concrete_header_coordinate_context_values() -> None:
    rule = """
row_headers: A string of 5 uppercase letters representing row headers.
col_footers: A string of 6 uppercase letters representing column footers.
grid: ["['M', 'Z', 'S', 'D', 'P']", "['K', 'N', 'F', 'L', 'Q']", "['G', 'A', 'O', 'X', 'U']", "['W', 'R', 'Y', 'V', 'C']", "['B', 'T', 'E', 'H', 'I']"]
row_headers: MKGWB
col_footers: PQLUCI
"""
    plaintext = "FXUKIO"
    ciphertext = "KLGUGCKPBCGL"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_uses_key_sha256_as_hexadecimal_xor_bytes() -> None:
    rule = "Key Derivation: key_sha256: 73ef2a4edd7a7fbf07fd5f6faf99674dc0c25a025fd74c221f4c35849e5c0fb3\nConvert key_sha256 to bytes, XOR ASCII bytes cyclically, and convert to hexadecimal."
    plaintext = "BKLVBLONJG"
    ciphertext = "31a466189f3630f14dba"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_transposes_square_matrix_inside_copy_markers() -> None:
    rule = """
cipher_type: combined_cipher
padding_char: #
copy_char: $
rotation_shift: 3
operation_type: matrix
"""
    plaintext = "FFOSJUEZBTGCDJNP"
    ciphertext = "$FJBDFUTJOEGNSZCP$"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_underscored_reverse_alphabet_mapping() -> None:
    rule = "alphabet_mapping: {'A': 'D', 'B': 'C', 'C': 'M'}\nReverse the plaintext, then substitute uppercase letters."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A!BC"') == "```python\n[['MC!D']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "MC!D"') == "```python\n[['A!BC']]\n```"


def test_cipher_dispatches_spaced_transposition_sequence() -> None:
    rule = "Transposition Sequence: ['1', '4', '0', '6', '5', '2', '3']\nRearrange the columns and pad the grid with '$'."
    plaintext = "XPZSQVADQEEPMDGWYYEPOC"
    ciphertext = "PQXAVZSQPDDMEEWEGOPYY$$C$$$$"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_encrypted_character_set_coordinates() -> None:
    rule = """
6x6 Matrix:
[['R', 'U', 'A', '0', 'Q', 'B'], ['D', '2', 'W', 'K', 'S', '1'], ['H', '4', '5', 'F', 'T', 'Z'], ['Y', 'C', 'G', 'X', '7', 'L'], ['9', '8', 'I', '3', 'P', 'N'], ['6', 'J', 'V', 'O', 'E', 'M']]
Encrypted Character Set: ADFGVX
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "EN"') == "```python\n[['XVVX']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "XVVX"') == "```python\n[['EN']]\n```"


def test_cipher_repeats_then_substitutes_with_mapping() -> None:
    rule = "repetition_factor: 3\nmapping: {'A': 'X', 'B': 'Y'}\ninverse_mapping: {'X': 'A', 'Y': 'B'}\nRepeat each letter, then substitute it using the mapping."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['XXXYYY']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "XXXYYY"') == "```python\n[['AB']]\n```"


def test_cipher_parses_caesar_shift_value_of_prose() -> None:
    rule = "Reverse the order of the letters in the plaintext, then apply a Caesar shift with a shift value of 3."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "XXSBQ"') == "```python\n[['TEVAA']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "TEVAA"') == "```python\n[['XXSBQ']]\n```"


def test_cipher_adds_matrix_values_then_reverses_fixed_segments() -> None:
    rule = '''
Context: {"method": "matrix_reverse", "matrix": ['[1, 9, 6]', '[7, 3, 8]', '[4, 4, 7]'], "reverse_segment_length": 5}
'''
    plaintext = "ERWZICLTJO"
    ciphertext = "[76, 97, 93, 91, 70, 80, 81, 88, 80, 75]"
    assert _solve_matrix_reverse(rule, "encrypt", plaintext) == ciphertext
    assert _solve_matrix_reverse(rule, "decrypt", ciphertext) == plaintext
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: {ciphertext}') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_reverses_inside_prefix_suffix_frame() -> None:
    rule = "method_name: compose\nprefix: RUI\nsuffix: HLZ\nReverse the plaintext string, add the prefix, and add the suffix."
    plaintext = "BDIMLLMHVAXJJLDOIHVO"
    ciphertext = "RUIOVHIODLJJXAVHMLLMIDBHLZ"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_parses_reels_from_context_object() -> None:
    rule = """
Preparation: 3 Reels, each reel is a string of 26 uppercase letters.
Context: {"reels": ['ABCEIGDJFVUYMHTQKZOLRXSPWN', 'ACDEHFIJKTLMOUVYGZNPQXRWSB', 'ADKOMJUBGEPHSCZINXFYQRTVWL']}
Cycle through the reels and replace with the next character.
"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "IEQ"') == "```python\n[['GHR']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "GHR"') == "```python\n[['IEQ']]\n```"


def test_cipher_fractionates_first_then_second_coordinate_characters() -> None:
    rule = """
matrix_6x6: [['R', 'U', 'A', '0', 'Q', 'B'], ['D', '2', 'W', 'K', 'S', '1'], ['H', '4', '5', 'F', 'T', 'Z'], ['Y', 'C', 'G', 'X', '7', 'L'], ['9', '8', 'I', '3', 'P', 'N'], ['6', 'J', 'V', 'O', 'E', 'M']]
encrypted_charset: ADFGVX
Concatenate all the first characters of the pairs, and then concatenate all the second characters. Split the ciphertext into two equal halves for decryption.
"""
    plaintext = "QDJREH"
    ciphertext = "ADXAXFVADAVA"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_keyed_modulo_256_ascii_shift() -> None:
    rule = "Key: 1\nConvert each character to its ASCII value, add the key, take modulo 256, and convert the resulting ASCII value back to a character."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['BCD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BCD"') == "```python\n[['ABC']]\n```"


def test_cipher_moves_characters_to_target_transposition_positions() -> None:
    rule = """
Transposition Sequence: ['1', '4', '0', '6', '5', '2', '3']
Context: cipher_type: transposition, transposition_sequence: ['1', '4', '0', '6', '5', '2', '3']
The character at position 0 moves to position 1, position 1 moves to position 4, and so on.
"""
    plaintext = "FSGSGHRTUIUNXXZAJ"
    ciphertext = "GFHRSGSITXXUNUJZ$$A$$"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_fractionates_indented_unbulleted_gird_rows() -> None:
    rule = """
5x5 Grid
    - Gird:
        - X  Y  Z  K  Q
        I  P  T  C  A
        V  U  M  G  O
        L  F  N  E  H
        D  S  W  R  B
Collect all the row coordinates and column coordinates. Concatenate row coordinates and column coordinates.
"""
    plaintext = "QSGELCURA"
    ciphertext = "QGFOACLFH"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_composes_caesar_rotation_chunk_reversal_and_swaps() -> None:
    rule = """
Shift Key: 10
Rotation Amount: 4
Chunk Size: 2
Swap Indices: ['(2, 8)', '(7, 9)']
Apply Caesar, rotate right, reverse each chunk, then swap the specified indices.
"""
    plaintext = "EOSLVYXTSWGTA"
    ciphertext = "QGIDYOVFKCDHC"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_plain_columnar_transposition_context() -> None:
    rule = """
Context: {"cipher_type": "columnar_transposition", "max_line_length": 5}
Write characters left to right for odd lines, and right to left for even lines. Read characters column by column and connect them with '#'.
"""
    plaintext = "LIDAHELLOWORLD"
    ciphertext = "LWO#IOR#DLL#ALD#HE"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_dispatches_target_transposition_from_prose_alone() -> None:
    rule = "Transposition sequence: ['1', '4', '0', '6', '5', '2', '3']\nThe character at position 0 moves to position 1, the character at position 1 moves to position 4, and so on."
    plaintext = "GMMCADAHJVVVBQHCM"
    ciphertext = "MGDAMACVHBQJVVMH$$C$$"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_substitutes_and_reverses_list_of_strings() -> None:
    rule = """
substitution_key: {'A': 'D', 'B': 'E', 'C': 'F', 'D': 'G', 'E': 'H', 'F': 'I', 'G': 'J', 'H': 'K', 'I': 'L', 'J': 'M', 'K': 'N', 'L': 'O', 'M': 'P', 'N': 'Q', 'O': 'R', 'P': 'S', 'Q': 'T', 'R': 'U', 'S': 'V', 'T': 'W', 'U': 'X', 'V': 'Y', 'W': 'Z', 'X': 'A', 'Y': 'B', 'Z': 'C', ' ': ' '}
sorting_type: reverse_order
data_type: list_of_strings
"""
    plaintext = "['CIPHER EXAMPLE', 'TEST CASE', 'DATA LIST']"
    ciphertext = "['GDWD OLVW', 'WHVW FDVH', 'FLSKHU HADPSOH']"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: {plaintext}') == "```python\n" + repr([[ciphertext[1:-1]]]) + "\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: {ciphertext}') == "```python\n" + repr([[plaintext[1:-1]]]) + "\n```"


def test_cipher_dispatches_numeric_matrix_multiply_without_cipher_type() -> None:
    rule = "operation_type: multiply\nkey: 5\nreverse_lines: False\nmatrix_cols: 3"
    plaintext = "UIXRWLSI"
    ciphertext = "425,365,440,410,435,380,415,365"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_recovers_consecutive_keys_in_malformed_symbol_table() -> None:
    rule = "Encryption Table:\n- {'X': '3', 'Y': 'Z': '5'}\n\n- Encryption Steps:\nReplace each character from the encryption table."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "XYZ"') == "```python\n[['345']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "345"') == "```python\n[['XYZ']]\n```"


def test_cipher_dispatches_swapped_row_and_column_index_wording() -> None:
    rule = "matrix: [\"['L', 'V', 'K', 'Y', 'T']\", \"['M', 'S', 'B', 'E', 'Q']\", \"['A', 'C', 'W', 'U', 'X']\", \"['J', 'R', 'O', 'G', 'F']\", \"['N', 'P', 'H', 'I', 'Z']\"]\nSubstitute with the character at the swapped row and column index."
    plaintext = "ZQJIBXQBJU"
    ciphertext = "ZPYFCHPCYO"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: "{plaintext}"') == f"```python\n[['{ciphertext}']]\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == f"```python\n[['{plaintext}']]\n```"


def test_cipher_reads_list_metadata_from_json_context() -> None:
    rule = '''Context: {"substitution_key": {"A": "D", "B": "E", "C": "F", "D": "G", "E": "H", "F": "I"}, "sorting_type": "reverse_order", "data_type": "list_of_strings"}'''
    plaintext = "['AB', 'CD']"
    ciphertext = "['FG', 'DE']"
    assert solve_cipher(rule + f'\n### Question:\nPlaintext: {plaintext}') == "```python\n" + repr([[ciphertext[1:-1]]]) + "\n```"
    assert solve_cipher(rule + f'\n### Question:\nEncrypted data: {ciphertext}') == "```python\n" + repr([[plaintext[1:-1]]]) + "\n```"


def test_cipher_parses_spaced_numbered_reel_definitions() -> None:
    rule = "Reels:\n- Reel 1: ABC EIGDJFVUYMHTQKZOLRXSPWN\n- Reel 2: ACD EHFIJKTLMOUVYGZNPQXRWSB\nUse reels in cyclical order."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AA"') == "```python\n[['BC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BC"') == "```python\n[['AA']]\n```"


def test_cipher_parses_consecutive_inline_grid_literals() -> None:
    rule = "grids: [['A', 'B'], ['C', 'D']], [['C', 'D'], ['A', 'B']]\nblock_size: 2\nReplace with (row+1) and (column+1)."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCD"') == "```python\n[['DCBA']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "DCBA"') == "```python\n[['ABCD']]\n```"


def test_cipher_accepts_full_length_rotation_concatenation() -> None:
    rule = "cipher_method: rotation_concatenation\nrotation_amount: 7\nRotate left for encryption and right for decryption."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: JJRDWAD') == "```python\n[['JJRDWAD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: JJRDWAD') == "```python\n[['JJRDWAD']]\n```"


def test_cipher_routes_odd_even_line_columnar_wording() -> None:
    rule = """line_length: 3
For odd lines, keep the characters in normal order.
For even lines, reverse the order of characters in that line.
Read the grid column by column, and add '#' between columns."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDEFGH"') == "```python\n[['AFG#BEH#CD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "AFG#BEH#CD"') == "```python\n[['ABCDEFGH']]\n```"


def test_cipher_recognizes_unique_letters_of_keyword_wording() -> None:
    rule = """keyword: CAB
shifted_alphabet: constructed by taking the unique letters of the keyword first, followed by the remaining letters of the alphabet in order."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "Abc XyZ"') == "```python\n[['Cab XyZ']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "Cab XyZ"') == "```python\n[['Abc XyZ']]\n```"


def test_cipher_orders_adjacent_swap_and_caesar_by_direction() -> None:
    rule = """Swap every adjacent pair of characters.
For each letter, shift it forward by 3 positions for encryption.
For decryption, shift it backward by 3 positions, then swap every adjacent pair."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDE"') == "```python\n[['EDGFH']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "EDGFH"') == "```python\n[['ABCDE']]\n```"


def test_cipher_reads_bulleted_substitution_key_mapping() -> None:
    rule = """- cipher_type: substitution
- key: {'A': 'B', 'B': 'A', 'C': 'C'}
Look up each character in the key; decrypt with the reverse key."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['BAC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BAC"') == "```python\n[['ABC']]\n```"


def test_cipher_reads_same_line_context_vigenere_key() -> None:
    rule = """For each letter, determine the corresponding key character by cycling through the key.
Shift by the alphabetical position of the key character (A=0).
Context: key: B"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AZ"') == "```python\n[['BA']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BA"') == "```python\n[['AZ']]\n```"


def test_cipher_routes_element_replacement_mapping_literal() -> None:
    rule = """Mapping:
    - {'A': 'C', 'B': 'A', 'C': 'B'}
Element Replacement: replace each character with its corresponding character from the mapping.
For decryption, use the Reverse Mapping."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['CAB']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "CAB"') == "```python\n[['ABC']]\n```"


def test_cipher_recognizes_copied_directly_identity_wording() -> None:
    rule = "The plaintext is copied directly as the ciphertext. The ciphertext is copied directly as the plaintext."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "IDENTITY"') == "```python\n[['IDENTITY']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "IDENTITY"') == "```python\n[['IDENTITY']]\n```"


def test_cipher_reverses_inclusive_substring_indices() -> None:
    rule = "Operations: Reverse substring from index 2 to 4 (inclusive, 0-indexed)."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDEFG"') == "```python\n[['ABEDCFG']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ABEDCFG"') == "```python\n[['ABCDEFG']]\n```"


def test_cipher_reads_combined_three_grid_literal() -> None:
    rule = """grids: [
        [['A', 'B', 'C'], ['D', 'E', 'F'], ['G', 'H', 'I']],
        [['A', 'B', 'C'], ['D', 'E', 'F'], ['G', 'H', 'I']],
        [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
    ]
The encrypted triplet is: column of l1, digit from grid3, row of l2."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDEF"') == "```python\n[['020211161']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "020211161"') == "```python\n[['ABCDEF']]\n```"


def test_cipher_routes_simple_v2_ascii_shift_without_rearrangement() -> None:
    rule = "Cipher Type: simple_cipher_v2\nRearrangement: none\nShift Value: 4"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AZ["') == "```python\n[['E^_']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "E^_"') == "```python\n[['AZ[']]\n```"


def test_cipher_recognizes_unique_characters_of_keyword_without_article() -> None:
    rule = """Generate substitution_key by placing unique characters of keyword first, followed by remaining alphabet letters.
keyword: CAB
alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCXYZ"') == "```python\n[['CABXYZ']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "CABXYZ"') == "```python\n[['ABCXYZ']]\n```"


def test_cipher_compiles_permutation_caesar_binary_pipeline() -> None:
    rule = """Permutation Table: (2, 1, 0)
Inverse Permutation Table: (2, 1, 0)
Substitution Key: 1
Insertion Bits Count: 0
Apply the permutation, Caesar substitution, Binary Encoding to an 8-bit binary representation, and insertion."""
    ciphertext = "0100010001000011010000100100010101000110"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDE"') == "```python\n" + repr([[ciphertext]]) + "\n```"
    assert solve_cipher(rule + f'\n### Question:\nCiphertext: "{ciphertext}"') == "```python\n[['ABCDE']]\n```"


def test_cipher_compiles_json_cp1252_xor_swap_pipeline() -> None:
    rule = '''Context:
{"cipher_methods": [{"name": "xor", "key": 128}, {"name": "swap", "pattern": [(0, 2)]}]}
Decryption reverses the methods and uses the same XOR key and swap pattern.'''
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['ÃÂÁ']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ÃÂÁ"') == "```python\n[['ABC']]\n```"


def test_cipher_recognizes_plaintext_length_mod_mapping_wording() -> None:
    rule = """mapping_table: {'A': 'Z', 'B': 'Y', 'C': 'X', 'D': 'W', 'E': 'V', 'F': 'U'}
Calculate shift key by plaintext length mod 26, shift forward, then substitute using the mapping_table."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['WVU']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "WVU"') == "```python\n[['ABC']]\n```"


def test_cipher_compiles_composed_repetition_factors() -> None:
    rule = """Method: compose
Method1: elements_repeatition, repeat_factor: 3
Method2: elements_repeatition, repeat_factor: 2"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['AAAAAABBBBBB']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "AAAAAABBBBBB"') == "```python\n[['AB']]\n```"


def test_cipher_reads_named_vowel_and_consonant_tables() -> None:
    rule = """Conditional Substitution based on Vowel and Consonant Tables.
Vowel Table: {'A': '!', 'E': '@'}
Consonant Table: {'B': '1', 'C': '2'}"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCEZ"') == "```python\n[['!12@Z']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "!12@Z"') == "```python\n[['ABCEZ']]\n```"


def test_cipher_uses_final_quote_for_malformed_quoted_payload() -> None:
    rule = "Shift value = 2\nIf `p` is an uppercase letter, shift it by 2. Otherwise, keep `p` as it is."
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "C\"d\\\\E"') == "```python\n" + repr([['A"d\\C']]) + "\n```"


def test_cipher_rotates_uppercase_letters_and_digits_separately() -> None:
    rule = "cipher_methods: ['rotation']\nrotation_shift: 1\nIf the character is a digit, wrap from 9 to 0; uppercase letters wrap from Z to A."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AZ09x"') == "```python\n[['BA10x']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BA10x"') == "```python\n[['AZ09x']]\n```"


def test_cipher_recognizes_x_times_matrix_key_wording() -> None:
    rule = "matrix_key: 3\nGet the ascii code x and calculate x * matrix_key."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['195,198']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "195,198"') == "```python\n[['AB']]\n```"


def test_cipher_routes_form_ciphertext_triple_wording() -> None:
    rule = """grid1: [['A', 'B', 'C'], ['D', 'E', 'F'], ['G', 'H', 'I']]
grid2: [['A', 'B', 'C'], ['D', 'E', 'F'], ['G', 'H', 'I']]
grid3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]
Form ciphertext triple: (l1_col, num3, l2_row)."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDEF"') == "```python\n[['020211161']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "020211161"') == "```python\n[['ABCDEF']]\n```"


def test_cipher_routes_shift_index_into_substitution_alphabet_wording() -> None:
    rule = """alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
key: CAB
shift: 1
Shift this index by the value of 'shift' modulo 26 and use the character at the new index in the substitution alphabet."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['ABD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ABD"') == "```python\n[['ABC']]\n```"


def test_cipher_reverses_with_named_substitution_alphabet_mapping() -> None:
    rule = """Substitution alphabet mapping: {'A': 'X', 'B': 'Y'}
Reverse the input plaintext, then substitute uppercase letters. Decrypt with the reverse alphabet mapping, then reverse."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A!B"') == "```python\n[['Y!X']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "Y!X"') == "```python\n[['A!B']]\n```"


def test_cipher_cycles_key_pattern_to_declared_length() -> None:
    rule = """cipher_type: substitution_pattern
key: BCD
pattern_length: 2
operation_type: add
partition_size: 2"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCD"') == "```python\n[['BDDF']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BDDF"') == "```python\n[['ABCD']]\n```"


def test_cipher_strips_backticks_from_header_coordinate_labels() -> None:
    rule = """GRID = [['A', 'B'], ['C', 'D']]
Row Headers: `XY`
Column Footers: `MN`"""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AC"') == "```python\n[['XMYM']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "XMYM"') == "```python\n[['AC']]\n```"


def test_cipher_routes_space_label_reverse_shift_substitution_pipeline() -> None:
    rule = """Standard Alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
Reversed Alphabet: ZYXWVUTSRQPONMLKJIHGFEDCBA
Substitution Alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ
Shift: 1
Reverse alphabet substitution, shift forward, then use the substitution alphabet."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['AZ']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "AZ"') == "```python\n[['AB']]\n```"


def test_cipher_routes_quoted_json_randomcipher_context() -> None:
    rule = '''{"cipher_name": "RandomCipher", "use_permutation": false, "permutation_key": null, "permutation_threshold": 5, "shift_value": -2, "use_ascii_adjustment": true, "ascii_adjustment_value": -1}'''
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "DEF"') == "```python\n[['ABC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ABC"') == "```python\n[['DEF']]\n```"


def test_cipher_recovers_underscored_malformed_symbol_table() -> None:
    rule = """encryption_table: {'X': 'Y': '4', 'Z': '5'}
- Encryption Steps:
Substitute each letter from the encryption table."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "XYZ"') == "```python\n[['345']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "345"') == "```python\n[['XYZ']]\n```"


def test_cipher_parses_ascii_art_polybius_square() -> None:
    rule = """Polybius_square:
| 1 | A | B |
| 2 | C | D |
Replace letters with row and column. If CrCc=66, replace with O."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ADO"') == "```python\n[['112266']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "112266"') == "```python\n[['ADO']]\n```"


def test_cipher_uses_concrete_ascii_separator() -> None:
    rule = "method: ascii_encoding\nseparator: ;\nJoin ASCII codes with the specified separator."
    assert solve_cipher(rule + '\n### Question:\nNon-encrypted data: AB') == "```python\n[['65;66']]\n```"
    assert solve_cipher(rule + '\n### Question:\nEncrypted data: 65;66') == "```python\n[['AB']]\n```"


def test_cipher_compiles_context_reverse_swap_pushpop_pipeline() -> None:
    rule = """conditional_operation: {'operation_type': 'reverse'}
elements_swap: {'swap_pairs': [(0, 1)]}
pushpop: {'steps': '1'}"""
    assert solve_cipher(rule + '\n### Question:\nNon Encrypted Data: "ABCD"') == "```python\n[['ACDB']]\n```"
    assert solve_cipher(rule + '\n### Question:\nEncrypted Data: "ACDB"') == "```python\n[['ABCD']]\n```"


def test_cipher_routes_quoted_combined_matrix_context() -> None:
    rule = '''{"cipher_type": "combined_cipher", "padding_char": "#", "copy_char": "$", "rotation_shift": 1, "operation_type": "matrix", "original_length_parity": "even"}'''
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCD"') == "```python\n[['$ACBD$']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "$ACBD$"') == "```python\n[['ABCD']]\n```"


def test_cipher_parses_quoted_binary_xor_permutations() -> None:
    rule = """fixed_key='00000000'
permutation_table='(2, 0, 3, 1, 4, 6, 5, 7)'
inverse_permutation_table='(1, 3, 0, 2, 4, 6, 5, 7)'
Use 8-bit binary XOR and permutation."""
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A"') == "```python\n[['00010001']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "00010001"') == "```python\n[['A']]\n```"


def test_cipher_routes_every_even_numbered_line_wording() -> None:
    rule = "max_line_length: 3\nReverse the characters in every even-numbered line, then read the matrix column by column, adding '#' after each column. Remove the trailing '#' at the end."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDEF"') == "```python\n[['AF#BE#CD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "AF#BE#CD"') == "```python\n[['ABCDEF']]\n```"


def test_cipher_compiles_swap_map_configuration() -> None:
    rule = "This cipher is a SwapMapCipher.\nswap_enabled: True\nmap_enabled: True\nshift_value: 3"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "JZZAGCHKMWD"') == "```python\n[['CMDCFJNKZPG']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "CMDCFJNKZPG"') == "```python\n[['JZZAGCHKMWD']]\n```"


def test_cipher_routes_rotation_amount_prose_as_letter_shift() -> None:
    rule = "Rotation Amount: 13\nFor each uppercase letter in the plaintext, shift it forward by 13 positions in the alphabet. During decryption, shift it backward by 13 positions."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "DPNRLRDSGSYC"') == "```python\n[['QCAEYEQFTFLP']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "QCAEYEQFTFLP"') == "```python\n[['DPNRLRDSGSYC']]\n```"


def test_cipher_routes_alphanumeric_rotation_with_symbol_variable() -> None:
    rule = "cipher_methods: ['rotation']\nrotation_shift: 9\nIf p is an uppercase letter, shift it in the alphabet. If p is a digit, shift it in digits 0-9."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "G1IPY5DG"') == "```python\n[['P0RYH4MP']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "P0RYH4MP"') == "```python\n[['G1IPY5DG']]\n```"


def test_cipher_routes_named_vowel_and_consonant_tables() -> None:
    rule = "substitution_table_vowels = {'A': '!', 'E': '@'}\nsubstitution_table_consonants = {'D': '3', 'K': '8', 'M': '0'}"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "EKDAM"') == "```python\n[['@83!0']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "@83!0"') == "```python\n[['EKDAM']]\n```"


def test_cipher_routes_new_coords_fractionation_wording() -> None:
    rule = "grid = [['A', 'B'], ['C', 'D']]\nCollect all `r_idx` in order, and all `c_idx` in order. Concatenate all `r_idx` followed by all `c_idx` to form `new_coords`."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCD"') == "```python\n[['ADBB']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ADBB"') == "```python\n[['ABCD']]\n```"


def test_cipher_routes_repeating_key_character_wording() -> None:
    rule = "Key: IILHZVOFK\nDetermine the corresponding key character, repeating the key if necessary. Calculate its shift value (A=0, B=1, ... Z=25)."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "YTJWXQ"') == "```python\n[['GBUDWL']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "GBUDWL"') == "```python\n[['YTJWXQ']]\n```"


def test_cipher_routes_half_split_adfgvx_wording() -> None:
    rule = "Matrix: [['A', 'B'], ['C', 'D']]\nEncrypted Characters: AB\nDivide the ciphertext into two equal halves: row indicators and column indicators."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCD"') == "```python\n[['AABBABAB']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "AABBABAB"') == "```python\n[['ABCD']]\n```"


def test_cipher_routes_spaced_binary_substitution_key() -> None:
    rule = "Substitution Key: {'0': 'X', '1': 'Y'}\nBinary Padding: True\nConvert each character to its 8-bit binary representation."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A"') == "```python\n[['XYXXXXXY']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "XYXXXXXY"') == "```python\n[['A']]\n```"


def test_cipher_treats_transposition_index_list_as_target_positions() -> None:
    rule = "transposed_sequence_list: ['1', '2', '0']\nThe character at index 0 moves to index 1, the character at index 1 moves to index 2, and so on. Pad with '$'."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDE"') == "```python\n[['CAB$DE']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "CAB$DE"') == "```python\n[['ABCDE']]\n```"


def test_cipher_compiles_compose_reverse_xor_sequence() -> None:
    rule = "Encryption methods sequence: ['compose', 'elements_rearrangement', 'xor']\ncompose_key: 3\nelements_rearrangement_enabled: True\nxor_key: 1"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['GDE']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "GDE"') == "```python\n[['ABC']]\n```"


def test_cipher_preserves_structured_list_repetition_output() -> None:
    rule = "cipher_type: elements_repetition\nrepeat_count: 3\nRepeat each element in the plaintext list."
    assert solve_cipher(rule + "\n### Question:\nPlaintext: ['a', 'b']") == "```python\n[[\"'a', 'a', 'a', 'b', 'b', 'b'\"]]\n```"
    assert solve_cipher(rule + "\n### Question:\nCiphertext: ['a', 'a', 'a', 'b', 'b', 'b']") == "```python\n[[\"'a', 'b'\"]]\n```"


def test_cipher_rotates_each_matrix_row_by_signed_key() -> None:
    rule = "matrix_rows: 2\nmatrix_cols: 3\nrotation_key: ['1', '-1']\nFor each row, rotate the row to the right by the shift value."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCDEF"') == "```python\n[['CABEFD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "CABEFD"') == "```python\n[['ABCDEF']]\n```"


def test_cipher_preserves_original_hex_chunk_order() -> None:
    rule = "Encoding Method: hexadecimal\nSplit Size: 4\nSplit Delimiter: _\nConcatenation Order: original"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['4142_43']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "4142_43"') == "```python\n[['ABC']]\n```"


def test_cipher_parses_unquoted_binary_xor_key() -> None:
    rule = "fixed_key: 00000000\npermutation_table: (2, 0, 3, 1, 4, 6, 5, 7)\ninverse_permutation_table: (1, 3, 0, 2, 4, 6, 5, 7)\nUse 8-bit binary XOR and permutation."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A"') == "```python\n[['00010001']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "00010001"') == "```python\n[['A']]\n```"


def test_cipher_reverses_morse_by_keyword_index_parity() -> None:
    rule = "Keyword: AB\nIf the alphabetical index (A=0, B=1, ...) of the keyword character is odd, reverse the Morse code."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['.- ...-']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: ".- ...-"') == "```python\n[['AB']]\n```"


def test_cipher_compiles_prefix_insert_operation_list() -> None:
    rule = "Operation list: [{'type': 'prefix_insert', 'prefix': 'BEGIN_'}]"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['BEGIN_ABC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BEGIN_ABC"') == "```python\n[['ABC']]\n```"


def test_cipher_parses_quoted_cipher_alphabet_pairs() -> None:
    rule = "Cipher alphabets:\n- 'AB': 'BCDEFGHIJKLMNOPQRSTUVWXYZA'\n- 'CD': 'CDEFGHIJKLMNOPQRSTUVWXYZAB'\nKey: AC"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AA"') == "```python\n[['BC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BC"') == "```python\n[['AA']]\n```"


def test_cipher_polybius_literal_matrix_preserves_o_as_66() -> None:
    rule = "Polybius Square: [['A', 'B'], ['C', 'D']]\nUse 1-indexed row and column numbers. If the character is 'O', replace it with '66'."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABO"') == "```python\n[['111266']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "111266"') == "```python\n[['ABO']]\n```"


def test_cipher_applies_diagonal_matrix_ascii_by_partition() -> None:
    rule = "partition_size: 2\nkey_matrix: ['[2, 9]', '[8, 1]']\nUse key_matrix[j % partition_size][j % partition_size], add its value modulo 256."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABCD"') == "```python\n[['CCEE']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "CCEE"') == "```python\n[['ABCD']]\n```"


def test_cipher_parses_prose_conditional_shift_labels() -> None:
    rule = "Substitution Map: {'A': 'B', 'B': 'A'}\nInverse Substitution Map: {'A': 'B', 'B': 'A'}\nShift for even indexed letters: -1\nShift for odd indexed letters: 1\nOperation Sequence: ['matrix_substitution', 'conditional_shift', 'reverse']"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['BA']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BA"') == "```python\n[['AB']]\n```"


def test_cipher_routes_inline_grids_with_block_index_wording() -> None:
    grid = "[['A', 'B'], ['C', 'D']]"
    rule = f"grids: [{grid}]\nSelect a grid based on the block index (modulo 8). Shift position: new_row = (row + 1) % 5, new_col = (col + 1) % 5."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['DC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "DC"') == "```python\n[['AB']]\n```"


def test_cipher_parses_equals_sign_alphabet_key() -> None:
    rule = "cipher_alphabets = {'AB': 'BCDEFGHIJKLMNOPQRSTUVWXYZA'}\nstandard_alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'\nKEY = A"
    assert solve_cipher(rule + '\n### Question:\nPlaintext: ABC') == "```python\n[['BCD']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: BCD') == "```python\n[['ABC']]\n```"


def test_cipher_parses_shift_key_caesar_alias() -> None:
    rule = "Cipher Type: Caesar Cipher\nShift Key: 12\nShift each uppercase letter forward by the Shift Key."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AZ"') == "```python\n[['ML']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ML"') == "```python\n[['AZ']]\n```"


def test_cipher_reverses_vowels_in_place() -> None:
    rule = "method: reverse_vowels\nIdentify all vowels and reverse the order of these vowels in the same positions."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "Abecid"') == "```python\n[['ibecAd']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ibecAd"') == "```python\n[['Abecid']]\n```"


def test_cipher_treats_integer_xor_key_as_single_byte() -> None:
    rule = "Key: An integer key.\nKey: 139\nCalculate XOR of each ASCII value with the key and convert it to a two-digit hexadecimal string."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A"') == "```python\n[['ca']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "ca"') == "```python\n[['A']]\n```"


def test_cipher_prioritizes_explicit_reel_context() -> None:
    rule = 'Reels: A list of cipher alphabets. Select a reel from the provided list sequentially.\n{"cipher_type": "reel", "reels": ["ABC", "BCA"]}'
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['BC']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BC"') == "```python\n[['AB']]\n```"


def test_cipher_parses_three_gird_typo() -> None:
    rule = "Gird1: [['Q', 'W', 'E'], ['R', 'T', 'Y'], ['U', 'I', '#']]\nGird2: [['Q', 'W', 'E'], ['R', 'T', 'Y'], ['U', 'I', '#']]\nGird3: [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']]\nUse the column index, marker, and row index as a triple of ciphertext."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "QW"') == "```python\n[['020292292']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "020292292"') == "```python\n[['QW']]\n```"


def test_cipher_routes_concatenation_separator() -> None:
    rule = "Cipher methods: ['concatenation']\nConcatenation separator: $\nConcatenate each character with the separator."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['A$B$C']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "A$B$C"') == "```python\n[['ABC']]\n```"


def test_cipher_replaces_multi_character_patterns() -> None:
    rule = "patterns: {'PATTERN_A': 'CODE_A', 'PATTERN_B': 'CODE_B'}\nReplace every matching pattern with its code."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "PATTERN_A and PATTERN_B"') == "```python\n[['CODE_A and CODE_B']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "CODE_A and CODE_B"') == "```python\n[['PATTERN_A and PATTERN_B']]\n```"


def test_cipher_compiles_raw_integer_xor() -> None:
    rule = "cipher_type: xor\nxor_key: 9\nPerform XOR and convert the result back to a character."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AZ"') == "```python\n[['HS']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "HS"') == "```python\n[['AZ']]\n```"


def test_cipher_parses_pair_substitution_matrix() -> None:
    rule = "Substitution Matrix: [('A', 'X'), ('B', 'S'), ('C', 'A')]\nSubstitute every letter."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "ABC"') == "```python\n[['XSA']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "XSA"') == "```python\n[['ABC']]\n```"


def test_cipher_routes_adjacent_character_wording() -> None:
    rule = "For encryption and decryption, iterate through the text, swapping each character with its adjacent character to the right."
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "BADCFE"') == "```python\n[['ABCDEF']]\n```"


def test_cipher_routes_unique_keyword_alphabet_formula() -> None:
    rule = "keyword: YKKEYHR\nalphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'\nshifted_alphabet = unique_keyword + remaining letters of the alphabet"
    assert solve_cipher(rule + '\n### Question:\nNon Encrypted Data: "ABC"') == "```python\n[['YKE']]\n```"
    assert solve_cipher(rule + '\n### Question:\nEncrypted Data: "YKE"') == "```python\n[['ABC']]\n```"


def test_cipher_routes_quoted_rsa_context() -> None:
    rule = 'Public Key: e = 3, n = 299\n{"cipher_type": "rsa", "e": 3, "n": 299}\nplaintext_number ^ e mod n'
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A"') == "```python\n[['143']]\n```"


def test_cipher_parses_three_grid_string_rows() -> None:
    rule = '''{"cipher_type": "grid", "grid1": ["['Q', 'W', 'E']", "['R', 'T', 'Y']", "['U', 'I', '#']"], "grid2": ["['Q', 'W', 'E']", "['R', 'T', 'Y']", "['U', 'I', '#']"], "grid3": ["['1', '2', '3']", "['4', '5', '6']", "['7', '8', '9']"]}\nForm a triple for every pair.'''
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "QW"') == "```python\n[['020292292']]\n```"
    assert solve_cipher(rule + '\n### Question:\nCiphertext: "020292292"') == "```python\n[['QW']]\n```"


def test_cipher_prioritizes_keyword_morse_over_plain_table() -> None:
    rule = "Morse_code_dict: {'A':'.-', 'B':'-...'}\nKeyword: AB\nIf the alphabetical index (A=0, B=1) is odd, reverse the Morse code."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "AB"') == "```python\n[['.- ...-']]\n```"


def test_cipher_routes_sbox_cyclic_shift_wording() -> None:
    identity = {str(index): str(index) for index in range(16)}
    rule = f"KEY: b'\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00'\nS_BOX: {identity!r}\nINV_S_BOX: {identity!r}\nPermute bytes by cyclic left shift by 1 bit."
    assert solve_cipher(rule + '\n### Question:\nPlaintext: "A"') == "```python\n[['8200000000000000']]\n```"
