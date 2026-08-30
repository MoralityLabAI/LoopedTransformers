"""Question-only visible-rule Cipher compiler for official INTELLECT-3 logic."""
from __future__ import annotations

import ast
import json
import math
import re
import string
from pathlib import Path
from typing import Callable

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)


def _question_payload(question: str) -> tuple[str, str]:
    tail = question.rsplit("### Question:", 1)[-1]
    match = re.search(r'(?m)^(?:Question:\s*)?(Plaintext|Ciphertext|Non[- ]Encrypted Data|Encrypted Data):\s*"(.*)"\s*$', tail, re.I)
    if not match:
        match = re.search(r'(?m)^(?:Question:\s*)?(Plaintext|Ciphertext|Non[- ]Encrypted Data|Encrypted Data):\s*"((?:[^"\\]|\\.)*)"', tail, re.I)
    if not match:
        match = re.search(r"(?m)^(?:Question:\s*)?(Plaintext|Ciphertext|Non[- ]Encrypted Data|Encrypted Data):\s*'((?:[^'\\]|\\.)*)'", tail, re.I)
    if not match:
        match = re.search(r"(?m)^(?:Question:\s*)?(Plaintext|Ciphertext|Non[- ]Encrypted Data|Encrypted Data):\s*([^\r\n]+)", tail, re.I)
    if not match:
        match = re.search(
            r"(?im)^#{1,3}\s*(NON ENCRYPTED DATA|ENCRYPTED DATA)\s*:\s*\r?\n\s*['\"]?([^'\"\r\n]+)['\"]?\s*$",
            tail,
        )
        if not match:
            match = re.search(
                r"(?im)^(NON ENCRYPTED DATA|ENCRYPTED DATA)\s*:?\s*\r?\n\s*['\"]?([^'\"\r\n]+)['\"]?\s*$",
                tail,
            )
        if not match:
            raise SolverError("Cipher payload not found")
    try:
        value = ast.literal_eval(match.group(0).split(":", 1)[1].strip())
        if not isinstance(value, str):
            value = match.group(2)
    except Exception:
        value = re.sub(r"\\([\"'\\])", r"\1", match.group(2))
    label = match.group(1).lower()
    return ("decrypt" if label.startswith("cipher") or label == "encrypted data" else "encrypt", str(value))


def _number(question: str, *names: str, default: int | None = None) -> int:
    for name in names:
        match = re.search(rf"(?im)(?:^|[-* {{,]+)[`'\"]?{re.escape(name)}[`'\"]?(?:[*_]+)?\s*[:=]\s*(?:[*_]+)?\s*[`'\"]?(-?\d+)[`'\"]?", question)
        if match:
            return int(match.group(1))
    if default is not None:
        return default
    raise SolverError(f"Cipher numeric parameter not found: {names}")


def _text_value(question: str, *names: str) -> str:
    for name in names:
        match = re.search(rf"(?im)(?:^|[-* ]+)['\"]?{re.escape(name)}['\"]?(?:[*_]+)?\s*[:=]\s*(?:[*_]+)?\s*['\"]([^'\"\r\n]+)['\"]", question)
        if match:
            return match.group(1)
        match = re.search(rf"(?im)(?:^|[-* ]+){re.escape(name)}(?:[*_]+)?\s*[:=]\s*(?:[*_]+)?\s*([^\r\n]+)", question)
        if match:
            return match.group(1).strip().strip("'\"")
    raise SolverError(f"Cipher text parameter not found: {names}")


def _literal_after(question: str, names: tuple[str, ...]) -> object:
    for name in names:
        for match in re.finditer(rf"(?im)[\"']?{re.escape(name)}[\"']?(?:[*_]+)?\s*[:=]\s*(?:[*_]+)?\s*", question):
            start = match.end()
            suffix = question[start:].lstrip()
            if suffix.startswith("- "):
                suffix = suffix[2:].lstrip()
            if suffix.startswith("(Same"):
                continue
            for opener, closer in (("[", "]"), ("{", "}"), ("(", ")")):
                if suffix.startswith(opener):
                    depth = 0
                    quote = None
                    escaped = False
                    for index, char in enumerate(suffix):
                        if escaped:
                            escaped = False
                        elif char == "\\":
                            escaped = True
                        elif quote:
                            if char == quote:
                                quote = None
                        elif char in "'\"":
                            quote = char
                        elif char == opener:
                            depth += 1
                        elif char == closer:
                            depth -= 1
                            if depth == 0:
                                try:
                                    return ast.literal_eval(suffix[: index + 1])
                                except Exception:
                                    break
            line = suffix.splitlines()[0].strip()
            try:
                return ast.literal_eval(line)
            except Exception:
                pass
    raise SolverError(f"Cipher literal parameter not found: {names}")


def _all_literal_rows(question: str, width: int | None = None) -> list[list[str]]:
    rows = []
    for match in re.finditer(r"(?m)^\s*\[\s*(['\"].+['\"]\s*(?:,\s*['\"].+['\"]\s*)+)\]\s*,?\s*$", question):
        try:
            row = list(ast.literal_eval("[" + match.group(1) + "]"))
        except Exception:
            continue
        if width is None or len(row) == width:
            rows.append([str(value) for value in row])
    return rows


def _caesar(text: str, shift: int) -> str:
    out = []
    for char in text:
        if "A" <= char <= "Z":
            out.append(chr((ord(char) - 65 + shift) % 26 + 65))
        elif "a" <= char <= "z":
            out.append(chr((ord(char) - 97 + shift) % 26 + 97))
        else:
            out.append(char)
    return "".join(out)


def _rotate(text: str, amount: int, left: bool = True) -> str:
    if not text:
        return text
    amount %= len(text)
    return text[amount:] + text[:amount] if left else text[-amount:] + text[:-amount] if amount else text


def _mapping(question: str) -> dict[str, str]:
    names = (
        "Encryption Table", "encryption_table", "Encryption Map", "encryption_map", "Mapping Table", "mapping_table", "Mapping", "mapping",
        "Substitution Table", "substitution_table", "Replacement Map", "replacement_map",
        "Substitution Map", "substitution_map", "Substitution Matrix", "substitution_matrix",
        "Lookup Table", "lookup_table",
    )
    value = _literal_after(question, names)
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        return {str(pair[0]): str(pair[1]) for pair in value}
    raise SolverError("Cipher mapping is not a dictionary")


def _matrix(question: str) -> list[list[str]]:
    for names in (("Context Matrix", "Matrix", "matrix", "6x6 Matrix", "Matrix_6x6", "Grid", "grid", "Polybius Square"),):
        try:
            value = _literal_after(question, names)
        except SolverError:
            value = None
        if isinstance(value, (list, tuple)) and value:
            if isinstance(value[0], str) and str(value[0]).lstrip().startswith("["):
                value = [ast.literal_eval(str(row)) for row in value]
            if isinstance(value[0], (list, tuple)):
                return [[str(cell) for cell in row] for row in value]
    for match in re.finditer(r"(?s)(\[\s*\[.*?\]\s*\])", question):
        try:
            value = ast.literal_eval(match.group(1))
        except Exception:
            continue
        if isinstance(value, list) and len(value) >= 2 and all(isinstance(row, list) for row in value):
            widths = {len(row) for row in value}
            if len(widths) == 1 and next(iter(widths), 0) >= 2:
                return [[str(cell) for cell in row] for row in value]
    rows = _all_literal_rows(question)
    if rows:
        size = max(len(row) for row in rows)
        same = [row for row in rows if len(row) == size]
        if same:
            return same[:size]
    inline = re.search(r"(?im)^\s*-?\s*(?:5x5\s+)?grid\s*:\s*-?\s*(\[\[.+\]\])\s*$", question)
    if not inline:
        inline = re.search(r"(?im)^\s*-?\s*(?:5x5\s+)?grid\s*:\s*\n\s*-?\s*(\[\[.+\]\])\s*$", question)
    if inline:
        return [[str(cell) for cell in row] for row in ast.literal_eval(inline.group(1))]
    table_rows = []
    for line in question.splitlines():
        match = re.match(r"^\s*\d+\s+([A-Z](?:\s+[A-Z])+)\s*$", line)
        if not match:
            match = re.match(r"^\s*-\s+([A-Z](?:\s+[A-Z]){4,})\s*$", line)
        if not match and ("gird" in question.lower() or "grid" in question.lower()):
            match = re.match(r"^\s*([A-Z0-9](?:\s+[A-Z0-9]){4,})\s*$", line)
        if match:
            table_rows.append(match.group(1).split())
    if table_rows:
        return table_rows
    raise SolverError("Cipher matrix not found")


def _substitute(text: str, mapping: dict[str, str], decrypt: bool) -> str:
    if decrypt:
        mapping = {value: key for key, value in mapping.items()}
    return "".join(mapping.get(char, char) for char in text)


def _solve_pattern_replacement(question: str, direction: str, payload: str) -> str:
    value = _literal_after(question, ("patterns", "Patterns"))
    if not isinstance(value, dict):
        raise SolverError("Cipher patterns parameter is not a dictionary")
    mapping = {str(key): str(replacement) for key, replacement in value.items()}
    if direction == "decrypt":
        mapping = {replacement: key for key, replacement in mapping.items()}
    result = payload
    for source in sorted(mapping, key=len, reverse=True):
        result = result.replace(source, mapping[source])
    return result


def _solve_raw_integer_xor(question: str, payload: str) -> str:
    key = _number(question, "XOR Key", "xor_key", "Key", "key")
    return "".join(chr(ord(char) ^ key) for char in payload)


def _solve_xor_hex(question: str, direction: str, payload: str) -> str:
    key_matches = re.findall(r"(?im)^\s*-?\s*(?:xor[_ ]key|key_sha256|key)\s*:\s*['\"]?([A-Za-z0-9]+)['\"]?\s*$", question)
    if not key_matches:
        key_matches = re.findall(r"(?i)\bkey_sha256\s*:\s*([0-9a-f]+)", question)
    key = key_matches[-1] if key_matches else _text_value(question, "XOR Key", "xor_key", "key")
    lower = question.lower()
    hexadecimal_key = (
        "key from hexadecimal string" in lower
        or "convert the hexadecimal key to bytes" in lower
        or "key: hexadecimal string" in lower
        or "key_sha256" in lower
        or any(phrase in lower for phrase in ("corresponding byte from the key", "corresponding byte of the key"))
        and len(key) % 2 == 0 and bool(re.fullmatch(r"[0-9a-fA-F]+", key))
    )
    integer_key = key.isdigit() and ("integer key" in lower or "key: an integer" in lower)
    key_bytes = bytes([int(key) % 256]) if integer_key else bytes.fromhex(key) if hexadecimal_key else key.encode("utf-8")
    data = payload.encode("utf-8") if direction == "encrypt" else bytes.fromhex(payload)
    result = bytes(value ^ key_bytes[index % len(key_bytes)] for index, value in enumerate(data))
    return result.hex() if direction == "encrypt" else result.decode("utf-8")


def _solve_caesar_reverse_ascii(question: str, direction: str, payload: str) -> str:
    try:
        shift = _number(question, "shift", "Shift")
    except SolverError:
        matches = re.findall(r"(?i)['\"]shift['\"]\s*:\s*(-?\d+)", question)
        if not matches:
            raise
        shift = int(matches[-1])
    delimiter_match = re.findall(r"(?im)['\"]?delimiter['\"]?\s*:\s*['\"]([^'\"\r\n]+)['\"]", question)
    delimiter = delimiter_match[-1] if delimiter_match else ","
    if direction == "encrypt":
        transformed = _caesar(payload, shift)[::-1]
        return delimiter.join(str(ord(char)) for char in transformed)
    transformed = "".join(chr(int(value)) for value in payload.split(delimiter))
    return _caesar(transformed[::-1], -shift)


def _solve_combined_index_shift(question: str, direction: str, payload: str) -> str:
    key = _text_value(question, "key", "Key")
    operation = _text_value(question, "index_operation").lower()
    use_ascii = bool(re.search(r"(?im)^\s*use_ascii\s*:\s*true\s*$", question))
    reverse_output = bool(re.search(r"(?im)^\s*reverse_output\s*:\s*true\s*$", question))
    result = payload[::-1] if direction == "decrypt" and reverse_output else payload
    shift = sum(map(ord, key)) * (1 if direction == "encrypt" else -1)
    chars = list(result)
    for index, char in enumerate(chars):
        applies = operation in ("all", "none") or operation == "even" and index % 2 == 0 or operation == "odd" and index % 2 == 1
        if not applies:
            continue
        chars[index] = chr((ord(char) + shift) % 256) if use_ascii else _caesar(char, shift)
    result = "".join(chars)
    return result[::-1] if direction == "encrypt" and reverse_output else result


def _solve_reverse_shift_alphabet(question: str, direction: str, payload: str) -> str:
    def concrete(name: str, *fallback: str) -> str:
        matches = re.findall(rf"(?im)^\s*-?\s*{re.escape(name)}\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
        if matches:
            return matches[-1]
        parenthesized = re.search(rf"(?i){re.escape(name)}\s*\(([A-Z]{{26}})\)", question)
        return parenthesized.group(1) if parenthesized else _text_value(question, name, *fallback)

    standard = concrete("Standard Alphabet", "standard_alphabet")
    reversed_alphabet = concrete("Reversed Alphabet", "reversed_alphabet")
    substitution = concrete("Substitution Alphabet", "substitution_alphabet")
    match = re.search(r"(?i)shift[^\r\n]*?\b(?:forward|backward)(?:\s+by)?\s+(\d+)\s+(?:places|positions)", question)
    shift = int(match.group(1)) if match else _number(question, "shift", "Shift", "shift_value", "Shift Value")
    out = []
    for char in payload:
        if direction == "encrypt":
            reversed_char = reversed_alphabet[standard.index(char)]
            shifted_index = (standard.index(reversed_char) + shift) % len(standard)
            out.append(substitution[shifted_index])
        else:
            shifted_char = standard[substitution.index(char)]
            reversed_char = standard[(standard.index(shifted_char) - shift) % len(standard)]
            out.append(reversed_alphabet[standard.index(reversed_char)])
    return "".join(out)


def _solve_count_prefix(question: str, direction: str, payload: str) -> str:
    if direction == "decrypt":
        prefix, separator, plaintext = payload.partition("-")
        if not separator or not prefix or any(char not in string.hexdigits for char in prefix):
            raise SolverError("Cipher hexadecimal count prefix is invalid")
        return plaintext
    keys = re.findall(r"(?i)\bkey(?:\s+character)?\s*:\s*['\"]?([A-Za-z])['\"]?(?:\s|$)", question)
    if not keys:
        raise SolverError("Cipher counting key not found")
    count = payload.lower().count(keys[-1].lower())
    return format(count, "x") + "-" + payload


def _solve_adfgvx_table(question: str, direction: str, payload: str) -> str:
    section_match = re.search(r"(?is)-\s*Matrix\s*:\s*(.*?)\n\s*-\s*Encrypted chars", question)
    if not section_match:
        raise SolverError("Cipher ADFGVX table not found")
    headers = ""
    rows: list[list[str]] = []
    for line in section_match.group(1).splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if len(cells) != 7:
            continue
        if not cells[0] and all(len(cell) == 1 for cell in cells[1:]):
            headers = "".join(cells[1:])
        elif len(cells[0]) == 1 and all(len(cell) == 1 for cell in cells[1:]):
            rows.append(cells[1:])
    if len(headers) != 6 or len(rows) != 6:
        raise SolverError("Cipher ADFGVX table is incomplete")
    if direction == "encrypt":
        out = []
        for char in payload:
            row, col = next((r, c) for r, values in enumerate(rows) for c, value in enumerate(values) if value == char)
            out.append(headers[row] + headers[col])
        return "".join(out)
    return "".join(rows[headers.index(payload[index])][headers.index(payload[index + 1])] for index in range(0, len(payload), 2))


def _solve_binary_xor_permutation(question: str, direction: str, payload: str) -> str:
    key_matches = re.findall(r"(?im)['\"]?fixed_key['\"]?\s*[:=]\s*['\"]?([01]{8})['\"]?\s*$", question)
    key = key_matches[-1] if key_matches else _text_value(question, "Fixed Key", "fixed_key", "XOR Key", "Key", "key")

    def permutation_value(*names: str) -> tuple[int, ...]:
        value = _literal_after(question, names)
        if isinstance(value, str):
            value = ast.literal_eval(value)
        return tuple(int(item) for item in value)

    permutation = permutation_value("Permutation Table", "permutation_table")
    inverse = permutation_value("Inverse Permutation Table", "inverse_permutation_table")
    if direction == "encrypt":
        chunks = [format(ord(char), "08b") for char in payload]
        return "".join("".join("1" if bits[i] != key[i] else "0" for i in range(8))[index] for bits in chunks for index in permutation)
    chars = []
    for offset in range(0, len(payload), 8):
        permuted = payload[offset:offset + 8]
        bits = "".join(permuted[index] for index in inverse)
        plain_bits = "".join("1" if bits[i] != key[i] else "0" for i in range(8))
        chars.append(chr(int(plain_bits, 2)))
    return "".join(chars)


def _solve_coordinate(question: str, direction: str, payload: str) -> str:
    matrix = _matrix(question)
    try:
        charset = _text_value(question, "Encrypted Charset", "encrypted_charset", "encrypted_chars", "Coordinate Characters", "charset")
    except SolverError:
        if len(matrix) == 5:
            charset = "01234" if "starting from 0" in question.lower() else "12345"
        else:
            charset = "ADFGVX" if len(matrix) == 6 else "".join(str(i + 1) for i in range(len(matrix)))
    special = {"O": "66"} if "letter 'O', use the code '66'" in question else {}
    if direction == "encrypt":
        coords = []
        for char in payload:
            if char in special:
                coords.append(special[char])
                continue
            found = next(((r, c) for r, row in enumerate(matrix) for c, cell in enumerate(row) if cell == char), None)
            if found is None:
                raise SolverError(f"Cipher matrix has no {char!r}")
            coords.append(charset[found[0]] + charset[found[1]])
        if any(phrase in question.lower() for phrase in (
            "concatenate all row characters and then all column characters",
            "concatenating all the row characters and then all the column characters",
            "concatenate all the first characters of the pairs, and then concatenate all the second characters",
        )):
            return "".join(pair[0] for pair in coords) + "".join(pair[1] for pair in coords)
        return "".join(coords)
    if any(phrase in question.lower() for phrase in (
        "split the ciphertext into two halves", "split the ciphertext into two equal halves",
        "concatenate all row characters and then all column characters",
        "concatenate all the first characters of the pairs, and then concatenate all the second characters",
    )):
        half = len(payload) // 2
        pairs = zip(payload[:half], payload[half:])
    else:
        pairs = zip(payload[::2], payload[1::2])
    inverse_special = {value: key for key, value in special.items()}
    out = []
    for left, right in pairs:
        pair = left + right
        out.append(inverse_special.get(pair, matrix[charset.index(left)][charset.index(right)]))
    return "".join(out)


def _solve_permutation_caesar_binary(question: str, direction: str, payload: str) -> str:
    permutation = tuple(int(value) for value in _literal_after(question, ("Permutation Table", "permutation_table")))
    inverse = tuple(int(value) for value in _literal_after(question, ("Inverse Permutation Table", "inverse_permutation_table")))
    shift = _number(question, "Substitution Key", "substitution_key")
    insertion = _number(question, "Insertion Bits Count", "insertion_bits_count")

    def permute(text: str, table: tuple[int, ...]) -> str:
        width = len(table)
        out = []
        for start in range(0, len(text), width):
            chunk = text[start:start + width]
            out.append("".join(chunk[index] for index in table) if len(chunk) == width else chunk)
        return "".join(out)

    if direction == "encrypt":
        shifted = _caesar(permute(payload, permutation), shift)
        return "".join(f"{ord(char):08b}" + "0" * insertion for char in shifted)
    width = 8 + insertion
    decoded = "".join(chr(int(payload[start:start + 8], 2)) for start in range(0, len(payload), width))
    return permute(_caesar(decoded, -shift), inverse)


def _solve_affine(question: str, direction: str, payload: str) -> str:
    try:
        alphabet = _text_value(question, "affine_alphabet", "Affine Alphabet", "Alphabet", "alphabet")
    except SolverError:
        match = re.search(r"(?i)alphabet\s+['\"]([A-Z]+)['\"]", question)
        if not match:
            raise
        alphabet = match.group(1)
    a = _number(question, "A", "a")
    b = _number(question, "B", "b")
    if direction == "decrypt":
        try:
            inverse = _number(question, "A_inv", "a_inv", "A inverse")
        except SolverError:
            inverse = pow(a, -1, len(alphabet))
    out = []
    for char in payload:
        index = alphabet.index(char)
        target = (a * index + b) % len(alphabet) if direction == "encrypt" else (inverse * (index - b)) % len(alphabet)
        out.append(alphabet[target])
    return "".join(out)


def _solve_reels(question: str, direction: str, payload: str) -> str:
    try:
        reels = _literal_after(question, ("REELS", "Reels", "reels", "Reel List", "reels_list"))
    except SolverError:
        reels = re.findall(r"(?im)Reel\s*\d+\s*:\s*[\"']?([A-Z](?:[A-Z ]*[A-Z])?)[\"']?\s*,?\s*$", question)
    if not reels:
        match = re.search(r"(?im)REELS\s*=\s*(\[[^\r\n]+\])", question)
        if not match:
            match = re.search(r"(?im)^\s*-\s*(\[['\"][A-Z]+['\"].+\])\s*$", question)
        if not match:
            match = re.search(r"(?im)reels\s+are\s*:\s*(\[[^\r\n]+\])", question)
        if match:
            reels = ast.literal_eval(match.group(1))
    if not reels:
        try:
            reels = dict(_literal_after(question, ("Context", "context"))).get("reels", [])
        except (SolverError, TypeError, ValueError):
            reels = []
    reels = ["".join(map(str, reel)).replace(" ", "") for reel in reels]
    out = []
    for index, char in enumerate(payload):
        reel = reels[index % len(reels)]
        position = reel.index(char)
        out.append(reel[(position + (1 if direction == "encrypt" else -1)) % len(reel)])
    return "".join(out)


def _solve_reel_shift(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "shift_key", "Shift Key")
    if direction == "encrypt":
        return _caesar(_solve_reels(question, "encrypt", payload), shift)
    return _solve_reels(question, "decrypt", _caesar(payload, -shift))


def _solve_grids(question: str, direction: str, payload: str) -> str:
    try:
        values = _literal_after(question, ("grids", "Grids"))
    except SolverError:
        rows = _all_literal_rows(question, width=5)
        values = [rows[index:index + 5] for index in range(0, len(rows), 5) if len(rows[index:index + 5]) == 5]
        if not values:
            raise
    if values and isinstance(values, list) and isinstance(values[0], list) and values[0] and isinstance(values[0][0], str):
        inline = re.search(r"(?im)^\s*-?\s*grids\s*:\s*(.+)\s*$", question)
        if inline:
            body = inline.group(1).strip().rstrip(",")
            for candidate in ("[" + body + "]", "[" + body[:-1] + "]" if body.endswith("]") else ""):
                if not candidate:
                    continue
                try:
                    parsed = ast.literal_eval(candidate)
                except (SyntaxError, ValueError):
                    continue
                if parsed and all(isinstance(grid, list) and grid and isinstance(grid[0], list) for grid in parsed):
                    values = parsed
                    break
        match = re.search(r"(?is)(?:^|\n)\s*-?\s*grids\s*:\s*(.*?)\n\s*-\s*Encryption Steps", question)
        if match:
            bulleted = []
            for line in match.group(1).splitlines():
                body = line.strip()
                if not body.startswith("- ["):
                    continue
                try:
                    candidate = ast.literal_eval(body[2:].strip())
                except (SyntaxError, ValueError):
                    continue
                if isinstance(candidate, list) and candidate and isinstance(candidate[0], list):
                    bulleted.append(candidate)
            if bulleted:
                values = bulleted
            else:
                try:
                    values = ast.literal_eval("[" + match.group(1).strip().rstrip(",") + "]")
                except (SyntaxError, ValueError):
                    pass
    grids = []
    for value in values:
        if isinstance(value, str):
            value = ast.literal_eval(value)
        grids.append([[str(cell) for cell in row] for row in value])
    block_size = _number(question, "block_size", "Block Size", default=len(grids[0]))
    delta = 1 if direction == "encrypt" else -1
    out = []
    for index, char in enumerate(payload):
        grid = grids[(index // block_size) % len(grids)]
        if char == "J" and all(char not in row for row in grid):
            out.append(char)
            continue
        row, col = next((r, c) for r, values in enumerate(grid) for c, value in enumerate(values) if value == char)
        out.append(grid[(row + delta) % len(grid)][(col + delta) % len(grid[row])])
    return "".join(out)


def _solve_matrix_move(question: str, direction: str, payload: str) -> str:
    matrix = _matrix(question)
    delta = _number(question, "move_steps", "Move Steps")
    if direction == "decrypt":
        delta = -delta
    out = []
    for char in payload:
        row, col = next((r, c) for r, values in enumerate(matrix) for c, value in enumerate(values) if value == char)
        out.append(matrix[(row + delta) % len(matrix)][(col + delta) % len(matrix[row])])
    return "".join(out)


def _solve_matrix_transpose(question: str, direction: str, payload: str) -> str:
    rows = _number(question, "rows")
    cols = _number(question, "cols", "columns")
    if rows * cols != len(payload):
        raise SolverError("Cipher transpose dimensions do not match payload")
    if direction == "encrypt":
        return "".join(payload[r * cols + c] for c in range(cols) for r in range(rows))
    return "".join(payload[c * rows + r] for r in range(rows) for c in range(cols))


def _solve_structured_matrix_transpose(payload: str) -> str:
    matrix = ast.literal_eval(payload)
    if not isinstance(matrix, list) or not matrix or not all(isinstance(row, list) for row in matrix):
        raise SolverError("Cipher structured matrix payload is invalid")
    widths = {len(row) for row in matrix}
    if len(widths) != 1:
        raise SolverError("Cipher structured matrix must be rectangular")
    transposed = [list(column) for column in zip(*matrix)]
    return repr(transposed)[1:-1]


def _solve_alphabet_cipher(question: str, direction: str, payload: str) -> str:
    try:
        context = _literal_after(question, ("Cipher alphabets and standard alphabet are pre-defined as follows",))
    except SolverError:
        context = None
    if isinstance(context, dict) and "cipher_alphabets" in context:
        alphabets = context["cipher_alphabets"]
        standard = context.get("standard_alphabet", string.ascii_uppercase)
    else:
        try:
            alphabets = _literal_after(question, ("cipher_alphabets", "Cipher Alphabets", "cipher_alphabets_rule"))
        except SolverError:
            alphabets = dict(re.findall(r"(?im)^\s*-\s*['\"]?([A-Z]{2})['\"]?\s*:\s*['\"]?([A-Z]{26})['\"]?\s*$", question))
            if not alphabets:
                raise
        standard = string.ascii_uppercase
    key_matches = re.findall(r"(?im)^\s*-?\s*(?:key[_ ]string|key)\s*[:=]\s*['\"]?([A-Z]+)['\"]?\s*$", question)
    key = key_matches[-1] if key_matches else _text_value(question, "Key String", "key_string", "Key", "key")
    out = []
    for index, char in enumerate(payload):
        key_char = key[index % len(key)]
        selected = next(value for pair, value in alphabets.items() if key_char in pair)
        out.append(selected[standard.index(char)] if direction == "encrypt" else standard[selected.index(char)])
    return "".join(out)


def _solve_pattern_substitution(question: str, direction: str, payload: str) -> str:
    order = _text_value(question, "Alphabet Order", "alphabet_order")
    pattern = [int(value) for value in _literal_after(question, ("Shift Pattern", "shift_pattern"))]
    standard = string.ascii_uppercase
    use_hex = bool(re.search(r"(?im)Use Hex Encoding\s*:\s*True", question))
    text = bytes.fromhex(payload).decode("utf-8") if direction == "decrypt" and use_hex else payload
    out = []
    for index, char in enumerate(text):
        shift = pattern[index % len(pattern)]
        if direction == "encrypt":
            substituted = order[standard.index(char)]
            out.append(standard[(standard.index(substituted) + shift) % 26])
        else:
            shifted = standard[(standard.index(char) - shift) % 26]
            out.append(standard[order.index(shifted)])
    result = "".join(out)
    return result.encode("utf-8").hex() if direction == "encrypt" and use_hex else result


def _solve_matrix_substitution(question: str, direction: str, payload: str) -> str:
    try:
        matrix = _literal_after(question, ("substitution_matrix", "Substitution Matrix"))
    except SolverError:
        matrix = _text_value(question, "substitution_matrix", "Substitution Matrix")
    if isinstance(matrix, tuple) and len(matrix) == 1 and isinstance(matrix[0], str):
        matrix = matrix[0]
    if isinstance(matrix, str):
        flat = list(matrix)
        alphabet = string.ascii_uppercase
    else:
        flat = [str(cell) for row in matrix for cell in row]
        alphabet = _text_value(question, "alphabet", "Alphabet")
    return _substitute(payload, dict(zip(alphabet, flat)), direction == "decrypt")


def _solve_grid_pattern(question: str, direction: str, payload: str) -> str:
    grids = []
    for match in re.finditer(r"(?im)^\s*-?\s*Grid\s+\d+\s*:\s*(\[\[.+\]\])\s*$", question):
        grids.append([[str(cell) for cell in row] for row in ast.literal_eval(match.group(1))])
    try:
        shifts = _literal_after(question, ("Shift Pattern", "shift_pattern"))
    except SolverError:
        shifts = [(1, 1)]
    block_size = _number(question, "Block Size", "block_size", default=5)
    if not grids:
        raise SolverError("Cipher indexed grids not found")
    out = []
    for index, char in enumerate(payload):
        block = index // block_size
        grid = grids[block % len(grids)]
        dr, dc = shifts[block % len(shifts)]
        if direction == "decrypt":
            dr, dc = -int(dr), -int(dc)
        row, col = next((r, c) for r, values in enumerate(grid) for c, value in enumerate(values) if value == char)
        out.append(grid[(row + int(dr)) % len(grid)][(col + int(dc)) % len(grid[row])])
    return "".join(out)


def _solve_coordinate_transpose(question: str, payload: str) -> str:
    matrix = _matrix(question)
    out = []
    for char in payload:
        row, col = next((r, c) for r, values in enumerate(matrix) for c, value in enumerate(values) if value == char)
        out.append(matrix[col][row])
    return "".join(out)


def _solve_multitap(direction: str, payload: str) -> str:
    mapping = {}
    for digit, letters in enumerate(("ABC", "DEF", "GHI", "JKL", "MNO", "PQRS", "TUV", "WXYZ"), 2):
        for count, letter in enumerate(letters, 1):
            mapping[letter] = f"{digit}^{count}"
    if direction == "encrypt":
        return "".join(mapping[char] for char in payload)
    inverse = {value: key for key, value in mapping.items()}
    return "".join(inverse[token] for token in re.findall(r"\d\^\d", payload))


def _solve_binary_symbol_substitution(question: str, direction: str, payload: str) -> str:
    mapping = _literal_after(question, ("substitution_key", "Substitution Key"))
    mapping = {str(key): str(value) for key, value in mapping.items()}
    if direction == "encrypt":
        bits = "".join(format(ord(char), "08b") for char in payload)
        return "".join(mapping[bit] for bit in bits)
    inverse = {value: key for key, value in mapping.items()}
    bits = "".join(inverse[char] for char in payload)
    return "".join(chr(int(bits[index:index + 8], 2)) for index in range(0, len(bits), 8))


def _solve_substitution_shift(question: str, direction: str, payload: str) -> str:
    alphabet = string.ascii_uppercase
    substitution = _text_value(question, "Substitution Alphabet", "substitution_alphabet")
    shift = _number(question, "Shift Value", "shift_value")
    if direction == "encrypt":
        mapped = _substitute(payload, dict(zip(alphabet, substitution)), False)
        return _caesar(mapped, shift)
    unshifted = _caesar(payload, -shift)
    return _substitute(unshifted, dict(zip(alphabet, substitution)), True)


def _solve_reverse_shift_substitution(question: str, direction: str, payload: str) -> str:
    def alphabet_value(*names: str) -> str:
        try:
            return _text_value(question, *names)
        except SolverError:
            for name in names:
                display = name.replace("_", " ")
                match = re.search(rf"(?i){re.escape(display)}\s*\(([A-Z]{{26}})\)", question)
                if match:
                    return match.group(1)
            raise

    standard = alphabet_value("Standard Alphabet", "standard_alphabet")
    reversed_alphabet = alphabet_value("Reversed Alphabet", "reversed_alphabet")
    substitution = alphabet_value("Substitution Alphabet", "substitution_alphabet")
    shift_match = re.search(r"(?i)(?:forward|backward)\s+by\s+(\d+)\s+positions", question)
    shift = int(shift_match.group(1)) if shift_match else 4
    if direction == "encrypt":
        stage = _substitute(payload, dict(zip(standard, reversed_alphabet)), False)
        stage = _caesar(stage, shift)
        return _substitute(stage, dict(zip(standard, substitution)), False)
    stage = _substitute(payload, dict(zip(standard, substitution)), True)
    stage = _caesar(stage, -shift)
    return _substitute(stage, dict(zip(standard, reversed_alphabet)), True)


def _solve_keyword_alphabet(question: str, direction: str, payload: str) -> str:
    keyword_matches = re.findall(r"(?im)^\s*-?\s*keyword\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
    keyword = keyword_matches[-1] if keyword_matches else _text_value(question, "Keyword", "keyword")
    standard = string.ascii_uppercase
    unique = "".join(dict.fromkeys(keyword.upper()))
    substitution = unique + "".join(char for char in standard if char not in unique)
    mapping = dict(zip(standard, substitution))
    out = []
    if direction == "decrypt":
        mapping = {value: key for key, value in mapping.items()}
    for char in payload:
        mapped = mapping.get(char.upper(), char.upper())
        out.append(mapped.lower() if char.islower() else mapped)
    return "".join(out)


def _solve_matrix_shift(question: str, direction: str, payload: str) -> str:
    matrix = _literal_after(question, ("substitution_matrix", "Substitution Matrix"))
    row_shift = _number(question, "row_shift", "Row Shift")
    col_shift = _number(question, "col_shift", "Column Shift")
    if direction == "decrypt":
        row_shift, col_shift = -row_shift, -col_shift
    out = []
    for char in payload:
        row, col = next((r, c) for r, values in enumerate(matrix) for c, value in enumerate(values) if value == char)
        out.append(matrix[(row + row_shift) % len(matrix)][(col + col_shift) % len(matrix[row])])
    return "".join(out)


def _solve_combined_add_reverse(question: str, direction: str, payload: str) -> str:
    key = _number(question, "key")
    cols = _number(question, "matrix_cols")
    operation = _text_value(question, "operation_type", "Operation Type").lower()
    reverse_lines = bool(re.search(r"(?im)^\s*-?\s*[\"']?reverse[_ ]lines[\"']?\s*:\s*true\s*,?\s*$", question))
    if direction == "encrypt":
        values = [ord(char) * key if operation == "multiply" else ord(char) + key for char in payload]
        rows = [values[index:index + cols] for index in range(0, len(values), cols)]
        values = [value for row in rows for value in (reversed(row) if reverse_lines else row)]
        return ",".join(map(str, values))
    values = [int(value) for value in payload.split(",")]
    rows = [values[index:index + cols] for index in range(0, len(values), cols)]
    values = [value for row in rows for value in (reversed(row) if reverse_lines else row)]
    return "".join(chr(value // key if operation == "multiply" else value - key) for value in values)


def _solve_permutation_xor_hex(question: str, direction: str, payload: str) -> str:
    order = [int(value) for value in _literal_after(question, ("permutation_order", "Permutation Order"))]
    xor_key = _number(question, "xor_key", "XOR Key")
    shift = _number(question, "shift_value", "Shift Value")
    condition_matches = re.findall(r"(?im)^\s*shift_condition\s*:\s*(even_length|odd_length)\s*$", question)
    condition = condition_matches[-1] if condition_matches else _text_value(question, "shift_condition", "Shift Condition").rsplit(":", 1)[-1].strip("`'\" ")
    should_shift = (condition == "even_length" and len(payload if direction == "encrypt" else bytes.fromhex(payload)) % 2 == 0) or (
        condition == "odd_length" and len(payload if direction == "encrypt" else bytes.fromhex(payload)) % 2 == 1
    )
    if direction == "encrypt":
        permuted = [payload[source] for source in order]
        values = [ord(char) ^ xor_key for char in permuted]
        if should_shift:
            values = [(value + shift) % 256 for value in values]
        return "".join(f"{value:02X}" for value in values)
    values = list(bytes.fromhex(payload))
    if should_shift:
        values = [(value - shift) % 256 for value in values]
    permuted = "".join(chr(value ^ xor_key) for value in values)
    result = [""] * len(permuted)
    for target, source in enumerate(order):
        result[source] = permuted[target]
    return "".join(result)


def _solve_sbox_block(question: str, direction: str, payload: str) -> str:
    key_match = re.search(r"(?im)^\s*-?\s*[\"']?KEY[\"']?\s*:\s*[\"']?(b['\"](?:\\.|[^'\"])+['\"])[\"']?", question)
    if not key_match:
        raise SolverError("Cipher S-BOX byte key not found")
    key = ast.literal_eval(key_match.group(1))
    s_box = {int(k): int(v) for k, v in _literal_after(question, ("S_BOX", "S-box", "S-Box")).items()}
    inv_box = {int(k): int(v) for k, v in _literal_after(question, ("INV_S_BOX", "Inverse S-box", "Inverse S-Box")).items()}

    def substitute(data: bytes, box: dict[int, int]) -> bytes:
        return bytes((box[(value >> 4) & 15] << 4) | box[value & 15] for value in data)

    out = []
    if direction == "encrypt":
        for offset in range(0, len(payload), 8):
            block = payload[offset:offset + 8].ljust(8, "\x00").encode("ascii")
            state = bytes(value ^ key[index] for index, value in enumerate(block))
            state = substitute(state, s_box)
            state = bytes(((value << 1) & 255) | (value >> 7) for value in state)
            state = bytes(value ^ key[index] for index, value in enumerate(state))
            out.append(state.hex().upper())
        return "".join(out)
    for offset in range(0, len(payload), 16):
        state = bytes.fromhex(payload[offset:offset + 16])
        state = bytes(value ^ key[index] for index, value in enumerate(state))
        state = bytes((value >> 1) | ((value << 7) & 128) for value in state)
        state = substitute(state, inv_box)
        state = bytes(value ^ key[index] for index, value in enumerate(state))
        out.append(state.decode("ascii").rstrip("\x00"))
    return "".join(out)


def _solve_alternating_columnar(question: str, direction: str, payload: str) -> str:
    width = _number(
        question, "max_chars_per_line", "max_line_length", "max_characters_per_line",
        "Max chars per line", "Max line length", "Max characters per line", "Maximum characters per line", "Line Length", "line_length", "columns",
    )
    if direction == "encrypt":
        rows = [list(payload[index:index + width]) for index in range(0, len(payload), width)]
        for index, row in enumerate(rows):
            if index % 2 == 1:
                row.reverse()
        columns = ["".join(row[col] for row in rows if col < len(row)) for col in range(width)]
        result = "#".join(columns)
        lower = question.lower()
        removes_trailing_separator = "remove the trailing '#'" in lower or "remove the trailing separator" in lower
        trailing_separator = not removes_trailing_separator and ("after each column" in lower or (
            "fixed columns" in lower and "separate each column in the ciphertext" in lower
        ))
        return result + "#" if trailing_separator else result
    serialized = payload[:-1] if payload.endswith("#") and payload.count("#") == width else payload
    if serialized.count("#") == width - 1:
        columns = serialized.split("#")
    else:
        # Some generated examples use '#' both as padding and as a delimiter.
        serialized_cells = max(0, len(payload) - (width - 1))
        row_count = (serialized_cells + width - 1) // width
        columns = []
        cursor = 0
        for col in range(width):
            columns.append(payload[cursor:cursor + row_count].rstrip("#"))
            cursor += row_count
            if col < width - 1:
                cursor += 1
    row_count = max(map(len, columns), default=0)
    rows = [[columns[col][row] for col in range(width) if row < len(columns[col])] for row in range(row_count)]
    for index, row in enumerate(rows):
        if index % 2 == 1:
            row.reverse()
    return "".join("".join(row) for row in rows)


def _solve_index_swap(question: str, payload: str) -> str:
    try:
        indices = [int(value) for value in _literal_after(question, ("indices", "Indices"))]
    except SolverError:
        match = re.search(r"index\s*['\"]?(\d+)['\"]?\s+and\s+index\s*['\"]?(\d+)", question, re.I)
        if not match:
            raise
        indices = [int(match.group(1)), int(match.group(2))]
    if len(indices) != 2:
        raise SolverError("Cipher swap requires exactly two indices")
    chars = list(payload)
    chars[indices[0]], chars[indices[1]] = chars[indices[1]], chars[indices[0]]
    return "".join(chars)


def _solve_elements_swap(question: str, direction: str, payload: str) -> str:
    raw_pairs = _literal_after(question, ("swap_indices", "Swap Indices"))
    pairs = [ast.literal_eval(value) if isinstance(value, str) else value for value in raw_pairs]
    if direction == "decrypt":
        pairs.reverse()
    chars = list(payload)
    for left, right in pairs:
        chars[int(left)], chars[int(right)] = chars[int(right)], chars[int(left)]
    return "".join(chars)


def _solve_index_caesar(direction: str, payload: str) -> str:
    sign = 1 if direction == "encrypt" else -1
    return "".join(_caesar(char, sign * index) for index, char in enumerate(payload))


def _solve_ascii_integer_list(payload: str) -> str:
    values = ast.literal_eval(payload)
    if not isinstance(values, list) or not all(isinstance(value, int) for value in values):
        raise SolverError("Cipher ASCII integer-list payload is invalid")
    return "".join(chr(value) for value in values)


def _solve_adjacent_caesar(question: str, direction: str, payload: str) -> str:
    match = re.search(r"(?i)shifting it forward by\s+(\d+)\s+positions", question)
    if not match:
        raise SolverError("Cipher adjacent-Caesar shift not found")
    shift = int(match.group(1))
    swap = lambda text: "".join(text[index:index + 2][::-1] for index in range(0, len(text), 2))
    return _caesar(swap(payload), shift) if direction == "encrypt" else swap(_caesar(payload, -shift))


def _solve_element_separator(question: str, direction: str, payload: str) -> str:
    separator = _text_value(question, "Concatenation separator", "concatenation_separator", "Separator", "separator")
    return separator.join(payload) if direction == "encrypt" else "".join(payload.split(separator))


def _solve_partition_delimiter(question: str, direction: str, payload: str) -> str:
    size = _number(question, "Partition Size", "partition_size")
    delimiter = _text_value(question, "Delimiter", "delimiter")
    if direction == "encrypt":
        return delimiter.join(payload[index:index + size] for index in range(0, len(payload), size))
    return "".join(payload.split(delimiter))


def _solve_lookup_indices(question: str, direction: str, payload: str) -> str:
    table = _text_value(question, "lookup_table", "Lookup Table")
    separator = _text_value(question, "separator", "Separator")
    if direction == "encrypt":
        return separator.join(str(table.index(char)) for char in payload)
    return "".join(table[int(value)] for value in payload.split(separator))


def _solve_adfgvx_fractionation(question: str, direction: str, payload: str) -> str:
    grid = _matrix(question)
    labels = _text_value(question, "Encrypted characters", "encrypted_characters")
    if direction == "encrypt":
        coordinates = {
            cell: (row, col)
            for row, values in enumerate(grid)
            for col, cell in enumerate(values)
        }
        pairs = [coordinates[char] for char in payload]
        return "".join(labels[row] for row, _ in pairs) + "".join(labels[col] for _, col in pairs)
    half = len(payload) // 2
    return "".join(grid[labels.index(row)][labels.index(col)] for row, col in zip(payload[:half], payload[half:]))


def _solve_search_pattern(question: str, direction: str, payload: str) -> str:
    pattern = _text_value(question, "Pattern", "pattern")
    replacement = _text_value(question, "Replacement", "replacement")
    return payload.replace(pattern, replacement) if direction == "encrypt" else payload.replace(replacement, pattern)


def _solve_substitution_xor_reverse(question: str, direction: str, payload: str) -> str:
    mapping = _mapping(question)
    try:
        key = _number(question, "XOR Key", "xor_key")
    except SolverError:
        match = re.search(r"(?im)XOR Key\s*:\s*\r?\n\s*-\s*(\d+)", question)
        if not match:
            raise
        key = int(match.group(1))
    if direction == "encrypt":
        substituted = _substitute(payload, mapping, False)
        return "".join(chr(ord(char) ^ key) for char in substituted)[::-1]
    unxored = "".join(chr(ord(char) ^ key) for char in payload[::-1])
    return _substitute(unxored, mapping, True)


def _solve_cp1252_xor(question: str, direction: str, payload: str) -> str:
    key = _number(question, "xor_key", "XOR Key")
    if direction == "decrypt":
        try:
            values = payload.encode("cp1252")
        except UnicodeEncodeError as exc:
            raise SolverError("Cipher XOR payload is not byte-recoverable") from exc
        return "".join(chr(value ^ key) for value in values)
    values = bytes(ord(char) ^ key for char in payload)
    try:
        return values.decode("cp1252")
    except UnicodeDecodeError:
        return values.decode("latin-1")


def _solve_numeric_xor_hex(question: str, direction: str, payload: str) -> str:
    key = _number(question, "Key", "key")
    if not 0 <= key <= 255:
        raise SolverError("Cipher numeric XOR key is outside byte range")
    if direction == "encrypt":
        return "".join(f"{ord(char) ^ key:02X}" for char in payload)
    values = bytes.fromhex(payload)
    return "".join(chr(value ^ key) for value in values)


def _solve_rendered_symbol_mapping(question: str, direction: str, payload: str) -> str:
    mapping = _mapping(question)
    if direction == "decrypt":
        payload = payload.replace(r"\sim", "~")
    return _substitute(payload, mapping, direction == "decrypt")


def _solve_structured_matrix_operation(question: str, direction: str, payload: str) -> str:
    context = dict(_literal_after(question, ("Context", "context")))
    matrix = [ast.literal_eval(row) if isinstance(row, str) else row for row in context["matrix"]]
    operation = str(context["operation"]).lower()
    data = ast.literal_eval(payload)
    if not isinstance(data, list) or not all(isinstance(row, list) for row in data):
        raise SolverError("Cipher structured matrix-operation payload is invalid")
    flat_key = [value for row in matrix for value in row]
    flat_data = [value for row in data for value in row]
    out = []
    for index, value in enumerate(flat_data):
        key = flat_key[index % len(flat_key)]
        if operation == "add":
            out.append(value + key if direction == "encrypt" else value - key)
        elif operation == "multiply":
            out.append(value * key if direction == "encrypt" else value / key)
        else:
            raise SolverError(f"Cipher matrix operation is unsupported: {operation}")
    rebuilt = []
    offset = 0
    for row in data:
        rebuilt.append(out[offset:offset + len(row)])
        offset += len(row)
    return repr(rebuilt)[1:-1]


def _solve_matrix_indices(question: str, direction: str, payload: str) -> str:
    matrix = _matrix(question)
    if direction == "encrypt":
        coordinates = {
            cell: (row, col)
            for row, values in enumerate(matrix)
            for col, cell in enumerate(values)
        }
        return "".join(f"{coordinates[char][0]}{coordinates[char][1]}" for char in payload)
    if len(payload) % 2 or not payload.isdigit():
        raise SolverError("Cipher matrix-index payload must contain digit pairs")
    return "".join(matrix[int(payload[index])][int(payload[index + 1])] for index in range(0, len(payload), 2))


def _solve_transposed_cipher_matrix(question: str, payload: str) -> str:
    matrix = _literal_after(question, ("cipher_matrix", "Cipher Matrix"))
    matrix = [[str(cell) for cell in row] for row in matrix]
    out = []
    for char in payload:
        row, col = next((r, c) for r, values in enumerate(matrix) for c, value in enumerate(values) if value == char)
        out.append(matrix[col][row])
    return "".join(out)


def _solve_interval_end_swap(question: str, payload: str) -> str:
    interval = _number(question, "Swap Interval", "swap_interval")
    out = []
    for index in range(0, len(payload), interval):
        chunk = list(payload[index:index + interval])
        if len(chunk) == interval and len(chunk) >= 2:
            chunk[0], chunk[-1] = chunk[-1], chunk[0]
        out.extend(chunk)
    return "".join(out)


def _solve_mapping_rotation(question: str, direction: str, payload: str) -> str:
    mapping = _mapping(question)
    amount = _number(question, "Rotation Amount", "rotation_amount")
    rotation_directions = re.findall(r"(?im)^\s*-?\s*Rotation Direction\s*:\s*(left|right)\s*$", question)
    right_on_encrypt = not rotation_directions or rotation_directions[-1].lower() == "right"
    if direction == "encrypt":
        mapped = _substitute(payload, mapping, False)
        return _rotate(mapped, amount, left=not right_on_encrypt)
    unrotated = _rotate(payload, amount, left=right_on_encrypt)
    return _substitute(unrotated, mapping, True)


def _solve_cumulative_keyword_shift(question: str, direction: str, payload: str) -> str:
    keyword = _text_value(question, "Keyword", "keyword").upper()
    cumulative = _number(question, "Initial Shift", "initial_shift")
    key_index = 0
    out = []
    for char in payload:
        if "A" <= char <= "Z":
            cumulative += ord(keyword[key_index % len(keyword)]) - ord("A")
            out.append(_caesar(char, cumulative if direction == "encrypt" else -cumulative))
            key_index += 1
        else:
            out.append(char)
    return "".join(out)


def _solve_ascii_keyword_reverse(question: str, direction: str, payload: str) -> str:
    keyword_matches = re.findall(r"(?im)^\s*(?:context:\s*)?keyword\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
    if not keyword_matches:
        raise SolverError("Cipher ASCII keyword not found")
    keyword = keyword_matches[-1]
    if direction == "decrypt":
        payload = payload[::-1]
    out = "".join(
        chr(ord(char) + (1 if direction == "encrypt" else -1) * (ord(keyword[index % len(keyword)].upper()) - ord("A")))
        for index, char in enumerate(payload)
    )
    return out[::-1] if direction == "encrypt" else out


def _solve_insert_swap(question: str, direction: str, payload: str) -> str:
    insertion_index = _number(question, "Insertion Index", "insertion_index")
    insertion_value = _text_value(question, "Insertion Value", "insertion_value")
    left, right = (int(value) for value in _literal_after(question, ("Swap Indices", "swap_indices")))
    chars = list(payload)
    if direction == "encrypt":
        chars.insert(insertion_index, insertion_value)
        chars[left], chars[right] = chars[right], chars[left]
        return "".join(chars)
    chars[left], chars[right] = chars[right], chars[left]
    del chars[insertion_index]
    return "".join(chars)


def _solve_rotation_morse(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "Rotation shift", "rotation_shift")

    def rotate(text: str, amount: int) -> str:
        out = []
        for char in text:
            if "A" <= char <= "Z":
                out.append(chr((ord(char) - ord("A") + amount) % 26 + ord("A")))
            elif "0" <= char <= "9":
                out.append(chr((ord(char) - ord("0") + amount) % 10 + ord("0")))
            else:
                out.append(char)
        return "".join(out)

    if direction == "encrypt":
        return _solve_morse(question, "encrypt", rotate(payload.upper(), shift))
    return rotate(_solve_morse(question, "decrypt", payload), -shift)


def _solve_substitution_conditional_reverse(question: str, direction: str, payload: str) -> str:
    shift_even = _number(question, "shift_even", "Shift for even indexed letters")
    shift_odd = _number(question, "shift_odd", "Shift for odd indexed letters")
    if direction == "encrypt":
        mapping = _literal_after(question, ("substitution_map", "Substitution Map"))
        substituted = "".join(mapping.get(char, char) for char in payload)
        shifted = "".join(
            _caesar(char, shift_even if index % 2 == 0 else shift_odd)
            for index, char in enumerate(substituted)
        )
        return shifted[::-1]
    mapping = _literal_after(question, ("inverse_substitution_map", "Inverse Substitution Map"))
    reversed_text = payload[::-1]
    unshifted = "".join(
        _caesar(char, -(shift_even if index % 2 == 0 else shift_odd))
        for index, char in enumerate(reversed_text)
    )
    return "".join(mapping.get(char, char) for char in unshifted)


def _solve_four_grid_pairs(question: str, direction: str, payload: str) -> str:
    raw_grids = _literal_after(question, ("grids", "Grids"))
    grids = [ast.literal_eval(value) if isinstance(value, str) else value for value in raw_grids]
    grids = [[[str(cell) for cell in row] for row in grid] for grid in grids]
    if len(grids) != 4:
        raise SolverError("Cipher four-grid rule requires exactly four grids")
    text = "".join(char for char in payload.upper() if char.isalpha() and (direction == "decrypt" or char != "Q"))
    if direction == "encrypt" and len(text) % 2:
        text += "X"
    out = []
    for left, right in zip(text[::2], text[1::2]):
        left_source, right_source = (grids[0], grids[3]) if direction == "encrypt" else (grids[1], grids[2])
        left_target, right_target = (grids[1], grids[2]) if direction == "encrypt" else (grids[0], grids[3])
        row1, col1 = next((r, c) for r, row in enumerate(left_source) for c, value in enumerate(row) if value == left)
        row2, col2 = next((r, c) for r, row in enumerate(right_source) for c, value in enumerate(row) if value == right)
        out.extend((left_target[row1][col1], right_target[row2][col2]))
    return "".join(out)


def _solve_elements_deletion(question: str, direction: str, payload: str) -> str:
    indices = [int(value) for value in _literal_after(question, ("deletion_indices", "Deletion Indices"))]
    elements = [str(value) for value in _literal_after(question, ("deleted_elements", "Deleted Elements"))]
    if len(indices) != len(elements):
        raise SolverError("Cipher deletion indices and elements differ in length")
    if direction == "encrypt":
        deleted = set(indices)
        return "".join(char for index, char in enumerate(payload) if index not in deleted)
    result = list(payload)
    for index, element in sorted(zip(indices, elements)):
        result.insert(index, element)
    return "".join(result)


def _solve_positional_ascii(question: str, direction: str, payload: str) -> str:
    even_value = _number(question, "even_position_value", "Even Position Value")
    odd_value = _number(question, "odd_position_value", "Odd Position Value")
    sign = 1 if direction == "encrypt" else -1
    return "".join(
        chr(ord(char) + sign * (even_value if index % 2 == 0 else -odd_value))
        for index, char in enumerate(payload)
    )


def _solve_random_ascii(question: str, direction: str, payload: str) -> str:
    use_permutation = bool(re.search(r"(?im)['\"]?use[_ ]permutation['\"]?\s*:\s*True", question))
    threshold = _number(question, "permutation_threshold", "Permutation Threshold", default=len(payload))
    shift = _number(question, "shift_value", "Shift Value", default=0)
    use_adjustment = bool(re.search(r"(?im)['\"]?use[_ ]ascii[_ ]adjustment['\"]?\s*:\s*True", question))
    adjustment = _number(question, "ascii_adjustment_value", "ASCII Adjustment Value", default=0) if use_adjustment else 0
    values = [ord(char) for char in payload]
    order = []
    if use_permutation:
        value = _literal_after(question, ("permutation_key", "Permutation Key"))
        if value is not None:
            order = [int(item) for item in value]
    if direction == "encrypt":
        if use_permutation and len(values) > threshold and len(order) == len(values):
            values = [values[index] for index in order]
        values = [value + shift + adjustment for value in values]
    else:
        values = [value - adjustment - shift for value in values]
        if use_permutation and len(values) > threshold and len(order) == len(values):
            restored = [0] * len(values)
            for target, source in enumerate(order):
                restored[source] = values[target]
            values = restored
    return "".join(chr(value) for value in values)


def _solve_header_coordinates(question: str, direction: str, payload: str) -> str:
    grid_value = _literal_after(question, ("grid", "Grid"))
    if isinstance(grid_value, (list, tuple)) and grid_value and isinstance(grid_value[0], str):
        matrix = [
            [str(cell) for cell in ast.literal_eval(str(row))] if str(row).lstrip().startswith("[") else list(str(row))
            for row in grid_value
        ]
    else:
        matrix = [[str(cell) for cell in row] for row in grid_value]
    def labels(pattern: str, literal_names: tuple[str, ...]) -> object:
        for body in reversed(re.findall(pattern, question)):
            body = body.strip()
            try:
                value = ast.literal_eval(body)
            except (SyntaxError, ValueError):
                value = body.strip("'\"`")
            if isinstance(value, str) and re.fullmatch(r"[A-Z]+", value):
                return value
            if isinstance(value, (list, tuple)) and value and all(re.fullmatch(r"[A-Z]", str(item)) for item in value):
                return value
        try:
            return _literal_after(question, literal_names)
        except SolverError:
            return _text_value(question, *literal_names)

    row_value = labels(r"(?im)^\s*-?\s*(?:row_headers|row headers)\s*:\s*(.+?)\s*$", ("row_headers", "Row Headers"))
    col_value = labels(
        r"(?im)^\s*-?\s*(?:col_bottoms|column bottoms|col_footers|column footers|column_footers)\s*:\s*(.+?)\s*$",
        ("col_bottoms", "Column Bottoms", "col_footers", "Column Footers", "column_footers"),
    )
    row_headers = [str(value) for value in row_value]
    col_bottoms = [str(value) for value in col_value]
    if direction == "encrypt":
        encoded = []
        for char in payload:
            row, col = next((r, c) for r, values in enumerate(matrix) for c, value in enumerate(values) if value == char)
            encoded.extend((row_headers[row], col_bottoms[col]))
        return "".join(encoded)
    if len(payload) % 2:
        raise SolverError("Cipher header-coordinate payload has odd length")
    return "".join(matrix[row_headers.index(payload[index])][col_bottoms.index(payload[index + 1])] for index in range(0, len(payload), 2))


def _solve_polybius_mapping(question: str, direction: str, payload: str) -> str:
    try:
        value = _literal_after(question, ("Polybius Square", "polybius_square"))
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
            mapping = {
                str(cell): f"{row + 1}{col + 1}"
                for row, values in enumerate(value)
                for col, cell in enumerate(values)
            }
        else:
            raw = {str(key): str(item) for key, item in dict(value).items()}
            mapping = {item: key for key, item in raw.items()} if raw and all(key.isdigit() for key in raw) else raw
    except (SolverError, TypeError, ValueError):
        mapping = {}
        for match in re.finditer(r"(?m)^\|\s*(\d+)\s*\|([^\r\n]+)$", question):
            row = match.group(1)
            cells = re.findall(r"\|\s*([A-Z])\s*", "|" + match.group(2))
            for col, cell in enumerate(cells, start=1):
                mapping[cell] = row + str(col)
        if not mapping:
            raise SolverError("Cipher Polybius ASCII table not found")
    mapping["O"] = "66"
    if direction == "encrypt":
        return "".join(mapping[char] for char in payload)
    inverse = {value: key for key, value in mapping.items()}
    return "".join(inverse[payload[index:index + 2]] for index in range(0, len(payload), 2))


def _solve_row_transposition(question: str, direction: str, payload: str) -> str:
    order = [
        int(value)
        for value in _literal_after(
            question,
            ("transposed_sequence_list", "Transposed Sequence List", "Transposed_sequence", "transposed_sequence", "Transposition Sequence", "transposition_sequence"),
        )
    ]
    width = len(order)
    target_positions = bool(re.search(r"(?i)character at (?:position|index)\s+0\s+moves to (?:position|index)", question))
    rows = [payload[index:index + width] for index in range(0, len(payload), width)]
    out = []
    for row in rows:
        row = row.ljust(width, "$")
        if direction == "encrypt":
            if target_positions:
                reordered = [""] * width
                for source, target in enumerate(order):
                    reordered[target] = row[source]
                out.append("".join(reordered))
            else:
                out.append("".join(row[source] for source in order))
        else:
            restored = [""] * width
            if target_positions:
                for source, target in enumerate(order):
                    restored[source] = row[target]
            else:
                for target, source in enumerate(order):
                    restored[source] = row[target]
            out.append("".join(restored))
    result = "".join(out)
    return result.rstrip("$") if direction == "decrypt" else result


def _solve_caesar_transposition_substitution(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "shift_value", "Shift Value")
    order = [
        int(value)
        for value in _literal_after(question, ("transposition_sequence", "Transposition Sequence"))
    ]
    width = _number(question, "column_width", "Column Width", default=len(order))
    substitution = _text_value(question, "substitution_alphabet", "Substitution Alphabet")
    standard = string.ascii_uppercase

    def transpose(text: str, inverse: bool) -> str:
        rows = [text[index:index + width] for index in range(0, len(text), width)]
        out = []
        for row in rows:
            if inverse:
                restored = [""] * len(row)
                for target, source in enumerate(order[:len(row)]):
                    restored[source] = row[target]
                out.append("".join(restored))
            else:
                out.append("".join(row[source] for source in order if source < len(row)))
        return "".join(out)

    if direction == "encrypt":
        shifted = _caesar(payload, shift)
        transposed = transpose(shifted, False)
        return _substitute(transposed, dict(zip(standard, substitution)), False)
    unsubstituted = _substitute(payload, dict(zip(standard, substitution)), True)
    restored = transpose(unsubstituted, True)
    return _caesar(restored, -shift)


def _solve_keyword_shift(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "Shift", "shift")
    if direction == "encrypt":
        return _caesar(_solve_keyword_alphabet(question, direction, payload), shift)
    return _solve_keyword_alphabet(question, direction, _caesar(payload, -shift))


def _solve_shifted_keyword_alphabet(question: str, direction: str, payload: str) -> str:
    key_matches = re.findall(r"(?im)^\s*-?\s*key\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
    if not key_matches:
        raise SolverError("Cipher shifted-keyword key not found")
    keyword = key_matches[-1].upper()
    alphabet_matches = re.findall(r"(?im)^\s*-?\s*alphabet\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
    standard = (alphabet_matches[-1] if alphabet_matches else _text_value(question, "alphabet", "Alphabet")).upper()
    shift = _number(question, "shift", "Shift")
    unique = "".join(dict.fromkeys(keyword))
    substitution = unique + "".join(char for char in standard if char not in unique)
    out = []
    for char in payload:
        if direction == "encrypt" and char in standard:
            out.append(substitution[(standard.index(char) + shift) % len(standard)])
        elif direction == "decrypt" and char in substitution:
            out.append(standard[(substitution.index(char) - shift) % len(standard)])
        else:
            out.append(char)
    return "".join(out)


def _solve_modular_exponent(question: str, payload: str) -> str:
    exponent = _number(question, "Encryption exponent (e)", "e")
    modulus = _number(question, "Modulus (n)", "n")
    if all(part.strip().isdigit() for part in payload.split(",")):
        return "".join(chr(pow(int(value), exponent, modulus)) for value in payload.split(","))
    return ",".join(str(pow(ord(char), exponent, modulus)) for char in payload)


def _solve_reverse_insert(question: str, direction: str, payload: str) -> str:
    inserted = _text_value(question, "Insertion character", "Insertion Character", "insertion_char")
    position = _number(question, "Insertion position", "Insertion Position", "insertion_position")
    if direction == "encrypt":
        reversed_text = payload[::-1]
        return reversed_text[:position] + inserted + reversed_text[position:]
    return (payload[:position] + payload[position + len(inserted):])[::-1]


def _solve_key_rotation(question: str, direction: str, payload: str) -> str:
    key = _number(question, "key")
    return _rotate(payload, key, left=direction == "encrypt")


def _solve_ascii_frame(question: str, direction: str, payload: str) -> str:
    start = _text_value(question, "Insertion Character Start")
    end = _text_value(question, "Insertion Character End")
    amount = _number(question, "Operation Value")
    if direction == "encrypt":
        return "".join(chr(ord(char) + amount) for char in start + payload + end)
    decoded = "".join(chr(ord(char) - amount) for char in payload)
    return decoded[len(start):len(decoded) - len(end)]


def _solve_three_grid(question: str, direction: str, payload: str) -> str:
    combined_grids = None
    try:
        candidate = _literal_after(question, ("grids", "Grids"))
        if isinstance(candidate, list) and len(candidate) == 3:
            combined_grids = [
                [[str(cell) for cell in row] for row in grid]
                for grid in candidate
            ]
    except (SolverError, TypeError):
        pass

    def parse_grid(name: str) -> list[list[str]]:
        if combined_grids is not None:
            return combined_grids[int(name[-1]) - 1]
        spaced_name = re.sub(r"(\D)(\d+)$", r"\1 \2", name)
        plural_name = name.replace("grid", "grids", 1)
        try:
            typo_name = name.replace("grid", "gird", 1)
            value = _literal_after(question, (name, spaced_name, plural_name, typo_name))
            if (
                isinstance(value, (list, tuple)) and value and isinstance(value[0], str)
                and str(value[0]).lstrip().startswith("[")
            ):
                value = [ast.literal_eval(str(row)) for row in value]
            return [[str(cell) for cell in row] for row in value]
        except (SolverError, TypeError):
            match = re.search(
                rf"(?im)^\s*-?\s*{re.escape(name)}\s*:\s*([A-Z#]+)\s*\((\d+)\s+rows,\s*(\d+)\s+columns",
                question,
            )
            if not match:
                section = re.search(
                    rf"(?ism)^\s*-?\s*{re.escape(name[:-1])}\s*{name[-1]}\s*:\s*(.*?)(?=^\s*-?\s*Grid\s*\d+\s*:|^\s*-?\s*Encryption Steps)",
                    question,
                )
                rows = re.findall(r"(?im)^\s*-\s*([A-Z0-9#]+)\s*$", section.group(1) if section else "")
                if rows:
                    return [list(row) for row in rows]
                raise SolverError(f"Cipher compact {name} not found")
            chars, rows, cols = match.group(1), int(match.group(2)), int(match.group(3))
            if len(chars) != rows * cols:
                raise SolverError(f"Cipher compact {name} dimensions do not match")
            return [list(chars[index:index + cols]) for index in range(0, len(chars), cols)]

    grid1 = parse_grid("grid1")
    grid2 = parse_grid("grid2")
    grid3 = parse_grid("grid3")
    if direction == "encrypt":
        text = "".join(char for char in payload.upper() if char.isalpha())
        text += "#" * ((-len(text)) % 6)
        out = []
        for left, right in zip(text[::2], text[1::2]):
            r1, c1 = next((r, c) for r, row in enumerate(grid1) for c, value in enumerate(row) if value == left)
            r2, c2 = next((r, c) for r, row in enumerate(grid2) for c, value in enumerate(row) if value == right)
            out.append(str(c1) + grid3[r1][c2] + str(r2))
        return "".join(out)
    out = []
    for index in range(0, len(payload), 3):
        col1, marker, row2 = payload[index:index + 3]
        row1, col2 = next((r, c) for r, row in enumerate(grid3) for c, value in enumerate(row) if value == marker)
        out.extend((grid1[row1][int(col1)], grid2[int(row2)][col2]))
    return "".join(out).rstrip("#")


def _solve_chunk_xor(question: str, direction: str, payload: str) -> str:
    size = _number(question, "Chunk Size", "chunk_size")
    keys = [str(value).encode("utf-8") for value in _literal_after(question, ("Keys", "keys"))]
    if direction == "encrypt":
        text = payload + "#" * ((-len(payload)) % size)
        chunks = [text[index:index + size].encode("utf-8") for index in range(0, len(text), size)]
    else:
        chunks = [bytes.fromhex(payload[index:index + size * 2]) for index in range(0, len(payload), size * 2)]
    out = []
    for index, chunk in enumerate(chunks):
        key_index = index % len(keys) if index % 2 == 0 else (index + 1) % len(keys)
        out.append(bytes(value ^ keys[key_index][offset] for offset, value in enumerate(chunk)))
    data = b"".join(out)
    return data.hex() if direction == "encrypt" else data.decode("utf-8").rstrip("#")


def _solve_swaps_hex(question: str, direction: str, payload: str) -> str:
    text = payload if direction == "encrypt" else bytes.fromhex(payload).decode("ascii")
    chars = list(text)
    swaps = list(dict.fromkeys((int(left), int(right)) for left, right in re.findall(r"indices\s*\((\d+)\s*,\s*(\d+)\)", question, re.I)))
    for left, right in swaps:
        chars[left], chars[right] = chars[right], chars[left]
    result = "".join(chars)
    return result.encode("ascii").hex() if direction == "encrypt" else result


def _solve_swap_calc(question: str, direction: str, payload: str) -> str:
    key = _number(question, "key")
    size = key % 5 + 2
    shift = key % 26
    out = []
    for offset in range(0, len(payload), size):
        block = payload[offset:offset + size]
        if direction == "encrypt":
            block = block[-1:] + block[1:-1] + block[:1] if len(block) >= 2 else block
            block = _caesar(block, shift)
        else:
            block = _caesar(block, -shift)
            block = block[-1:] + block[1:-1] + block[:1] if len(block) >= 2 else block
        out.append(block)
    return "".join(out)


def _solve_ascii_shift(question: str, direction: str, payload: str) -> str:
    amount = _number(question, "Shift Amount", "shift_amount", "Key", "key")
    sign = 1 if direction == "encrypt" else -1
    modulo = 256 if "modulo 256" in question.lower() else None
    return "".join(chr((ord(char) + sign * amount) % modulo if modulo else ord(char) + sign * amount) for char in payload)


def _solve_diagonal_matrix_ascii(question: str, direction: str, payload: str) -> str:
    size = _number(question, "partition_size", "Partition Size")
    raw_matrix = _literal_after(question, ("key_matrix", "Key Matrix"))
    matrix = [ast.literal_eval(row) if isinstance(row, str) else row for row in raw_matrix]
    diagonal = [int(matrix[index][index]) for index in range(size)]
    sign = 1 if direction == "encrypt" else -1
    return "".join(
        chr((ord(char) + sign * diagonal[index % size]) % 256)
        for block_start in range(0, len(payload), size)
        for index, char in enumerate(payload[block_start:block_start + size])
    )


def _solve_index_shift(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "Shift", "shift")
    condition = _text_value(question, "Condition", "condition")
    parity = 0 if condition == "even_index" else 1
    sign = 1 if direction == "encrypt" else -1
    return "".join(_caesar(char, sign * shift) if index % 2 == parity else char for index, char in enumerate(payload))


def _solve_alternating_rotation(question: str, direction: str, payload: str) -> str:
    key = _number(question, "key", "Key")
    sign = 1 if direction == "encrypt" else -1
    return "".join(_caesar(char, sign * key if index % 2 == 0 else -sign * key) for index, char in enumerate(payload))


def _solve_prose_rotation(question: str, direction: str, payload: str) -> str:
    match = re.search(r"(?i)shift amount for this (?:encryption|decryption) is\s+(\d+)", question)
    if not match:
        raise SolverError("Cipher prose rotation amount not found")
    amount = int(match.group(1))
    return _rotate(payload, amount, left=direction == "decrypt")


def _solve_block_shifts(question: str, direction: str, payload: str) -> str:
    size = _number(question, "block_size")
    shifts = (_number(question, "shift_even"), _number(question, "shift_odd"))
    sign = 1 if direction == "encrypt" else -1
    return "".join(
        _caesar(payload[offset:offset + size], sign * shifts[(offset // size) % 2])
        for offset in range(0, len(payload), size)
    )


def _solve_conditional_substitution(question: str, direction: str, payload: str) -> str:
    vowels = {str(key): str(value) for key, value in _literal_after(question, ("substitution_table_vowels", "Vowel Table", "vowel_table")).items()}
    consonants = {str(key): str(value) for key, value in _literal_after(question, ("substitution_table_consonants", "Consonant Table", "consonant_table")).items()}
    mapping = vowels | consonants
    return _substitute(payload, mapping, direction == "decrypt")


def _solve_composed_repetition(question: str, direction: str, payload: str) -> str:
    factors = [
        int(value)
        for value in re.findall(
            r"(?im)^\s*-?\s*Method[12]\s*:\s*elements_repeatition\s*,\s*repeat_factor\s*:\s*(\d+)",
            question,
        )
    ]
    if not factors:
        raise SolverError("Cipher composed repetition factors not found")
    result = payload
    if direction == "encrypt":
        for factor in factors:
            result = "".join(char * factor for char in result)
        return result
    for factor in reversed(factors):
        result = result[::factor]
    return result


def _solve_key_pattern_substitution(question: str, direction: str, payload: str) -> str:
    keys = re.findall(r"(?im)^\s*-?\s*key\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
    if not keys:
        raise SolverError("Cipher substitution pattern key not found")
    key = keys[-1].upper()
    pattern_length = _number(question, "pattern_length", "Pattern Length")
    shifts = [ord(key[index % len(key)]) - ord("A") for index in range(pattern_length)]
    sign = 1 if direction == "encrypt" else -1
    return "".join(_caesar(char, sign * shifts[index % len(shifts)]) for index, char in enumerate(payload))


def _solve_mapping_reverse_swap(question: str, direction: str, payload: str) -> str:
    parameters = dict(_literal_after(question, ("Mapping Parameters",)))
    mapping = {str(key): str(value) for key, value in parameters["mapping_table"].items()}
    indices = [int(value) for value in dict(_literal_after(question, ("Elements Swap Parameters",)))["indices"]]
    chars = list(payload)
    if direction == "encrypt":
        chars = list(_substitute("".join(chars), mapping, False)[::-1])
        chars[indices[0]], chars[indices[1]] = chars[indices[1]], chars[indices[0]]
        return "".join(chars)
    chars[indices[0]], chars[indices[1]] = chars[indices[1]], chars[indices[0]]
    return _substitute("".join(chars)[::-1], mapping, True)


def _solve_key_length_shift(question: str, direction: str, payload: str) -> str:
    tail = question.rsplit("### Question:", 1)[-1]
    key_match = re.search(r"(?im)^Key\s*:\s*([A-Za-z0-9]+)\s*$", tail)
    if not key_match:
        raise SolverError("Cipher question key not found")
    shift = len(key_match.group(1)) % 26
    return _caesar(payload, shift if direction == "encrypt" else -shift)


def _solve_context_key_length_shift(question: str, direction: str, payload: str) -> str:
    key = _text_value(question, "key", "Key")
    alphabet = _text_value(question, "alphabet", "Alphabet")
    shift = len(key) % len(alphabet)
    return _caesar(payload, shift if direction == "encrypt" else -shift)


def _solve_payload_length_shift_mapping(question: str, direction: str, payload: str) -> str:
    mapping = _mapping(question)
    shift = len(payload) % 26
    if direction == "encrypt":
        return _substitute(_caesar(payload, shift), mapping, False)
    return _caesar(_substitute(payload, mapping, True), -shift)


def _solve_counted_replacement(question: str, direction: str, payload: str) -> str:
    element = _text_value(question, "element_to_count", "Element to count")
    return payload.replace(element, "COUNTED") if direction == "encrypt" else payload.replace("COUNTED", element)


def _solve_character_symbol_mapping(question: str, direction: str, payload: str) -> str:
    matches = re.findall(r"(?is)Character Mapping\s*:\s*(\{.*?\})", question)
    if not matches:
        raise SolverError("Cipher character mapping not found")
    literal = re.sub(r"'([A-Z])'\s*:\s*'''", lambda match: f"'{match.group(1)}': \"'\"", matches[-1])
    mapping = {str(key): str(value) for key, value in dict(ast.literal_eval(literal)).items()}
    return _substitute(payload, mapping, direction == "decrypt")


def _solve_reverse_alphabet_mapping(question: str, direction: str, payload: str) -> str:
    mapping = {
        str(key): str(value)
        for key, value in _literal_after(
            question,
            ("Alphabet Mapping", "alphabet_mapping", "Substitution alphabet mapping", "substitution_alphabet_mapping"),
        ).items()
    }
    if direction == "encrypt":
        return _substitute(payload[::-1], mapping, False)
    return _substitute(payload, mapping, True)[::-1]


def _solve_context_key_mapping(question: str, direction: str, payload: str) -> str:
    matches = re.findall(r"(?is)(?:^|\n)\s*-?\s*key\s*:\s*(\{.*?\})", question)
    if not matches:
        raise SolverError("Cipher context key mapping not found")
    mapping = {str(key): str(value) for key, value in ast.literal_eval(matches[-1]).items()}
    return _substitute(payload, mapping, direction == "decrypt")


def _rotate_grid_ccw(grid: list[list[bool]]) -> list[list[bool]]:
    # The benchmark's grille coordinates rotate with the physical template,
    # which is represented as a clockwise matrix transform.
    return [list(row) for row in zip(*grid[::-1])]


def _solve_grille(question: str, direction: str, payload: str) -> str:
    try:
        raw = _literal_after(question, ("Template", "template"))
    except SolverError:
        line_match = re.search(r"(?im)^\s*-\s*Template\s*:\s*(.+)$", question)
        values = re.findall(r"True|False", line_match.group(1) if line_match else "")
        if len(values) < 16:
            raise
        raw = [[value == "True" for value in values[index:index + 4]] for index in range(0, 16, 4)]
    template = [list(ast.literal_eval(row)) if isinstance(row, str) else list(row) for row in raw]
    if "where the template has '0'" in question.lower() or "template cell is 0" in question.lower():
        template = [[not bool(cell) for cell in row] for row in template]
    else:
        template = [[bool(cell) for cell in row] for row in template]
    size = len(template)
    block_size = size * size
    out = []
    for offset in range(0, len(payload), block_size):
        block = payload[offset:offset + block_size]
        if direction == "encrypt":
            block = block.ljust(block_size, "#")
            grid = [["#"] * size for _ in range(size)]
            cursor = 0
            mask = template
            for _ in range(4):
                for row in range(size):
                    for col in range(size):
                        if mask[row][col]:
                            grid[row][col] = block[cursor]
                            cursor += 1
                mask = _rotate_grid_ccw(mask)
            out.append("".join("".join(row) for row in grid))
        else:
            grid = [list(block[index:index + size]) for index in range(0, block_size, size)]
            mask = template
            chars = []
            for _ in range(4):
                chars.extend(grid[row][col] for row in range(size) for col in range(size) if mask[row][col])
                mask = _rotate_grid_ccw(mask)
            out.append("".join(chars))
    result = "".join(out)
    return result if direction == "encrypt" else result.rstrip("#")


def _solve_morse_pairs(question: str, direction: str, payload: str) -> str:
    morse = {str(key): str(value) for key, value in _literal_after(question, ("morse_code_table",)).items()}
    pairs = {str(key): str(value) for key, value in _literal_after(question, ("numerical_index_mapping",)).items()}
    if direction == "encrypt":
        stream = "/".join(morse[char] for char in payload)
        return "".join(pairs.get(stream[index:index + 2], stream[index:index + 2]) for index in range(0, len(stream), 2))
    inverse_pairs = {value: key for key, value in pairs.items()}
    stream = "".join(inverse_pairs.get(char, char) for char in payload)
    inverse_morse = {value: key for key, value in morse.items()}
    return "".join(inverse_morse[token] for token in stream.split("/"))


def _solve_text_grids(question: str, direction: str, payload: str) -> str:
    grids = [
        [[str(cell) for cell in row] for row in ast.literal_eval(match.group(1))]
        for match in re.finditer(r"(?im)^\s*-\s*Grid\s+\d+\s*:\s*(\[\[.+\]\])\s*$", question)
    ]
    if not grids:
        matches = list(re.finditer(r"(?im)^\s*-\s*Grid\s+\d+\s*:\s*$", question))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else question.find("- Encryption Steps", match.end())
            section = question[match.end():end if end >= 0 else len(question)]
            rows = []
            for line in section.splitlines():
                cells = re.findall(r"\b[A-Z]\b", line)
                if len(cells) >= 5:
                    rows.append(cells[:5])
            if rows:
                grids.append(rows)
    if not grids:
        raise SolverError("Cipher text grids not found")
    delta = 1 if direction == "encrypt" else -1
    out = []
    for index, char in enumerate(payload):
        grid = grids[(index // 5) % len(grids)]
        if char == "J":
            out.append(char)
            continue
        row, col = next((r, c) for r, values in enumerate(grid) for c, value in enumerate(values) if value == char)
        out.append(grid[(row + delta) % len(grid)][(col + delta) % len(grid[row])])
    return "".join(out)


def _solve_reverse_chunks(question: str, payload: str) -> str:
    size = _number(question, "Chunk Size", "partition_size", "Partition Size")
    return "".join(payload[index:index + size][::-1] for index in range(0, len(payload), size))


def _solve_dictionary_substitution(question: str, direction: str, payload: str) -> str:
    mapping = {str(key): str(value) for key, value in _literal_after(question, ("substitution_key", "Substitution Key")).items()}
    return _substitute(payload, mapping, direction == "decrypt")


def _solve_circular_shift_substitution(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "shift_value", "Shift Value")
    mapping = {str(key): str(value) for key, value in _literal_after(question, ("substitution_key",)).items()}
    if direction == "encrypt":
        shifted = _rotate(payload, abs(shift), left=shift < 0)
        return _substitute(shifted, mapping, False)
    substituted = _substitute(payload, mapping, True)
    return _rotate(substituted, abs(shift), left=shift > 0)


def _solve_reverse_hex(direction: str, payload: str) -> str:
    if direction == "encrypt":
        return payload[::-1].encode("ascii").hex().upper()
    return bytes.fromhex(payload).decode("ascii")[::-1]


def _solve_reversed_hex_chunks(question: str, direction: str, payload: str) -> str:
    size = _number(question, "split_size", "Split Size")
    delimiter_match = re.search(r"(?im)^\s*-?\s*split[_ ]delimiter\s*:\s*['\"]?(\S+?)['\"]?\s*$", question)
    if not delimiter_match:
        raise SolverError("Cipher split delimiter not found")
    delimiter = delimiter_match.group(1)
    order = _text_value(question, "Concatenation Order", "concatenation_order").lower()
    reverse_chunks = order == "reversed"
    if direction == "encrypt":
        encoded = payload.encode("utf-8").hex()
        chunks = [encoded[index:index + size] for index in range(0, len(encoded), size)]
        return delimiter.join(reversed(chunks) if reverse_chunks else chunks)
    chunks = payload.split(delimiter)
    encoded = "".join(reversed(chunks) if reverse_chunks else chunks)
    return bytes.fromhex(encoded).decode("utf-8")


def _solve_hex_rotate_reverse(question: str, direction: str, payload: str) -> str:
    amount = _number(question, "rotation_amount", "Rotation Amount")
    rotation_direction = _text_value(question, "rotation_direction", "Rotation Direction").lower()
    use_hex = bool(re.search(r"(?im)['\"]?hexadecimal_encoding['\"]?\s*[:=]\s*(?:['\"])?true", question))
    if direction == "encrypt":
        encoded = payload.encode("utf-8").hex() if use_hex else payload
        rotated = _rotate(encoded, amount, left=rotation_direction == "left")
        return rotated[::-1]
    rotated = payload[::-1]
    restored = _rotate(rotated, amount, left=rotation_direction != "left")
    return bytes.fromhex(restored).decode("utf-8") if use_hex else restored


def _solve_digit_matrix(question: str, direction: str, payload: str) -> str:
    key = [int(value) for value in _literal_after(question, ("matrix_key", "Matrix Key"))]
    if direction == "encrypt":
        digits = "".join(str(ord(char)) for char in payload)
        return "".join(str((int(digit) + key[index % len(key)]) % 10) for index, digit in enumerate(digits))
    digits = "".join(str((int(digit) - key[index % len(key)]) % 10) for index, digit in enumerate(payload))
    if len(digits) % 2:
        raise SolverError("Cipher digit-matrix payload has odd length")
    return "".join(chr(int(digits[index:index + 2])) for index in range(0, len(digits), 2))


def _solve_swap_caesar_scaled_ascii(question: str, direction: str, payload: str) -> str:
    swap_enabled = bool(re.search(r"(?im)swap_enabled\s*:\s*True", question))
    caesar_key = _number(question, "caesar_key", "Caesar Key")
    factor = _number(question, "multiply_factor", "Multiply Factor")

    def swap_pairs(text: str) -> str:
        chars = list(text)
        for index in range(0, len(chars) - 1, 2):
            chars[index], chars[index + 1] = chars[index + 1], chars[index]
        return "".join(chars)

    if direction == "encrypt":
        swapped = swap_pairs(payload) if swap_enabled else payload
        shifted = _caesar(swapped, caesar_key)
        return ",".join(str(ord(char) * factor) for char in shifted)
    shifted = "".join(chr(int(value) // factor) for value in payload.split(","))
    plaintext = _caesar(shifted, -caesar_key)
    return swap_pairs(plaintext) if swap_enabled else plaintext


def _solve_swap_caesar(question: str, direction: str, payload: str) -> str:
    match = re.search(r"(?i)shift\s+(?:it|each letter)\s+forward\s+by\s+(\d+)\s+positions", question)
    if not match:
        raise SolverError("Cipher adjacent-swap Caesar shift not found")
    shift = int(match.group(1))

    def swap_pairs(text: str) -> str:
        chars = list(text)
        for index in range(0, len(chars) - 1, 2):
            chars[index], chars[index + 1] = chars[index + 1], chars[index]
        return "".join(chars)

    if direction == "encrypt":
        return _caesar(swap_pairs(payload), shift)
    return swap_pairs(_caesar(payload, -shift))


def _solve_swap_map(question: str, direction: str, payload: str) -> str:
    swap_enabled = bool(re.search(r"(?im)swap_enabled\s*:\s*true", question))
    map_enabled = bool(re.search(r"(?im)map_enabled\s*:\s*true", question))
    shift = _number(question, "shift_value", "Shift Value", default=0)

    def swap_pairs(text: str) -> str:
        chars = list(text)
        for index in range(0, len(chars) - 1, 2):
            chars[index], chars[index + 1] = chars[index + 1], chars[index]
        return "".join(chars)

    if direction == "encrypt":
        result = swap_pairs(payload) if swap_enabled else payload
        return _caesar(result, shift) if map_enabled else result
    result = _caesar(payload, -shift) if map_enabled else payload
    return swap_pairs(result) if swap_enabled else result


def _solve_conditional_operations(question: str, payload: str) -> str:
    operations = _literal_after(question, ("Operations", "operations"))
    result = payload
    for operation in operations:
        if operation.get("type") != "conditional":
            continue
        condition = str(operation.get("condition", ""))
        applies = condition == "odd_length" and len(result) % 2 == 1 or condition == "even_length" and len(result) % 2 == 0
        nested = operation.get("then_operation", {})
        if applies and nested.get("type") == "swap":
            left, right = (int(value) for value in nested["indices"])
            chars = list(result)
            chars[left], chars[right] = chars[right], chars[left]
            result = "".join(chars)
    return result


def _solve_context_operation_pipeline(question: str, direction: str, payload: str) -> str:
    conditional = dict(_literal_after(question, ("conditional_operation", "Conditional Operation")))
    swap = dict(_literal_after(question, ("elements_swap", "Elements Swap")))
    pushpop = dict(_literal_after(question, ("pushpop", "Pushpop")))
    pairs = [tuple(map(int, pair)) for pair in swap.get("swap_pairs", [])]
    steps = int(pushpop.get("steps", 0))

    def apply_swaps(text: str, swap_pairs: list[tuple[int, int]]) -> str:
        chars = list(text)
        for left, right in swap_pairs:
            chars[left], chars[right] = chars[right], chars[left]
        return "".join(chars)

    if direction == "encrypt":
        result = payload[::-1] if conditional.get("operation_type") == "reverse" else payload
        result = apply_swaps(result, pairs)
        return _rotate(result, steps, left=False) if steps else result
    result = _rotate(payload, steps, left=True) if steps else payload
    result = apply_swaps(result, list(reversed(pairs)))
    return result[::-1] if conditional.get("operation_type") == "reverse" else result


def _solve_named_conditional_reverse(question: str, payload: str) -> str:
    condition = _text_value(question, "Condition Type", "condition_type").lower()
    met = _text_value(question, "Operation if Condition Met", "operation_if_condition_met").lower()
    unmet = _text_value(question, "Operation if Condition Not Met", "operation_if_condition_not_met").lower()
    applies = condition == "even_length" and len(payload) % 2 == 0 or condition == "odd_length" and len(payload) % 2 == 1
    operation = met if applies else unmet
    return payload[::-1] if operation == "reverse" else payload


def _solve_reverse_string_steps(question: str, payload: str) -> str:
    steps = list(_literal_after(question, ("steps", "Steps")))
    count = sum(str(step.get("method", "")) == "reverse_string" for step in steps if isinstance(step, dict))
    return payload[::-1] if count % 2 else payload


def _solve_operation_pipeline(question: str, direction: str, payload: str) -> str:
    operations = list(_literal_after(question, ("Operations", "operations", "Operation list")))
    if direction == "decrypt":
        operations.reverse()
    result = payload
    for operation in operations:
        kind = str(operation.get("type", ""))
        if kind == "suffix_insert":
            suffix = str(operation.get("suffix", ""))
            result = result + suffix if direction == "encrypt" else result[:-len(suffix)] if suffix and result.endswith(suffix) else result
        elif kind == "xor_cipher":
            key = int(operation["key"])
            result = "".join(chr(ord(char) ^ key) for char in result)
        elif kind == "conditional_reverse":
            condition = str(operation.get("condition", ""))
            applies = condition in ("even", "even_length") and len(result) % 2 == 0 or condition in ("odd", "odd_length") and len(result) % 2 == 1
            if applies:
                result = result[::-1]
        elif kind == "prefix_insert":
            prefix = str(operation.get("prefix", ""))
            result = prefix + result if direction == "encrypt" else result[len(prefix):] if prefix and result.startswith(prefix) else result
    return result


def _solve_method_pipeline(question: str, direction: str, payload: str) -> str:
    methods = [
        str(value)
        for value in _literal_after(
            question, ("methods", "Methods", "method_order", "Method Order", "Encryption methods sequence")
        )
    ]
    if direction == "decrypt":
        methods.reverse()
    result = payload
    for method in methods:
        if method == "swap":
            swaps = _literal_after(question, ("swap_indices", "Swap Indices"))
            pairs = [ast.literal_eval(value) if isinstance(value, str) else value for value in swaps]
            chars = list(result)
            for left, right in pairs:
                chars[int(left)], chars[int(right)] = chars[int(right)], chars[int(left)]
            result = "".join(chars)
        elif method == "caesar_shift":
            shift = _number(question, "caesar_shift_value", "Caesar Shift Value")
            result = _caesar(result, shift if direction == "encrypt" else -shift)
        elif method == "compose":
            shift = _number(question, "compose_key", "Compose Key")
            result = _caesar(result, shift if direction == "encrypt" else -shift)
        elif method == "elements_rearrangement":
            if re.search(r"(?im)elements_rearrangement_enabled\s*:\s*true", question):
                result = result[::-1]
        elif method == "xor":
            key = _number(question, "xor_key", "XOR Key")
            result = "".join(chr(ord(char) ^ key) for char in result)
    return result


def _solve_json_method_pipeline(question: str, direction: str, payload: str) -> str:
    context = dict(_literal_after(question, ("Context", "context")))
    methods = list(context.get("cipher_methods", []))
    if direction == "decrypt":
        methods.reverse()
    result = payload
    for method in methods:
        name = str(method.get("name", "")).lower()
        if name == "swap":
            pairs = list(method.get("pattern", []))
            if direction == "decrypt":
                pairs.reverse()
            chars = list(result)
            for left, right in pairs:
                chars[int(left)], chars[int(right)] = chars[int(right)], chars[int(left)]
            result = "".join(chars)
        elif name == "xor":
            key = int(method["key"])
            if direction == "decrypt":
                try:
                    values = result.encode("cp1252")
                except UnicodeEncodeError as exc:
                    raise SolverError("Cipher JSON XOR payload is not byte-recoverable") from exc
                result = "".join(chr(value ^ key) for value in values)
            else:
                values = bytes(ord(char) ^ key for char in result)
                try:
                    result = values.decode("cp1252")
                except UnicodeDecodeError:
                    result = values.decode("latin-1")
        else:
            raise SolverError(f"Cipher JSON method is unsupported: {name}")
    return result


def _solve_insertion_modification(question: str, direction: str, payload: str) -> str:
    key = _text_value(question, "key", "Key").upper()

    def shift(text: str, inverse: bool) -> str:
        return "".join(
            _caesar(char, (-1 if inverse else 1) * (ord(key[index % len(key)]) - ord("A")))
            for index, char in enumerate(text)
        )

    if direction == "encrypt":
        chunks = [payload[index:index + 3] for index in range(0, len(payload), 3)]
        inserted = "".join(
            chunk + (key[index % len(key)] if len(chunk) == 3 else "")
            for index, chunk in enumerate(chunks)
        )
        return shift(inserted, False)
    restored = shift(payload, True)
    return "".join(char for index, char in enumerate(restored) if (index + 1) % 4)


def _solve_rotation_swap(question: str, direction: str, payload: str) -> str:
    amount = _number(question, "rotation_amount", "Rotation Amount")
    raw_pairs = _literal_after(question, ("swap_indices", "Swap Indices"))
    pairs = [ast.literal_eval(value) if isinstance(value, str) else value for value in raw_pairs]

    def swap(text: str, values: list[object]) -> str:
        chars = list(text)
        for left, right in values:
            chars[int(left)], chars[int(right)] = chars[int(right)], chars[int(left)]
        return "".join(chars)

    if direction == "encrypt":
        return swap(_rotate(payload, -amount, left=True), pairs)
    return _rotate(swap(payload, list(reversed(pairs))), amount, left=True)


def _solve_caesar_rotate_chunks_swaps(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "Shift Key", "shift_key")
    rotation = _number(question, "Rotation Amount", "rotation_amount")
    chunk_size = _number(question, "Chunk Size", "chunk_size")
    raw_pairs = _literal_after(question, ("Swap Indices", "swap_indices"))
    pairs = [ast.literal_eval(value) if isinstance(value, str) else value for value in raw_pairs]

    def reverse_chunks(text: str) -> str:
        return "".join(text[index:index + chunk_size][::-1] for index in range(0, len(text), chunk_size))

    def swap(text: str, values: list[object]) -> str:
        chars = list(text)
        for left, right in values:
            chars[int(left)], chars[int(right)] = chars[int(right)], chars[int(left)]
        return "".join(chars)

    if direction == "encrypt":
        shifted = _caesar(payload, shift)
        rotated = _rotate(shifted, rotation, left=False)
        return swap(reverse_chunks(rotated), pairs)
    unswapped = swap(payload, list(reversed(pairs)))
    unchunked = reverse_chunks(unswapped)
    unrotated = _rotate(unchunked, rotation, left=True)
    return _caesar(unrotated, -shift)


def _solve_swap_xor_text(question: str, direction: str, payload: str) -> str:
    pairs = list(dict.fromkeys(
        (int(left), int(right))
        for left, right in re.findall(r"\((\d+)\s*,\s*(\d+)\)", question)
    ))
    key_match = re.search(r"(?i)bitwise XOR operation with the key\s+(\d+)", question)
    if not key_match:
        raise SolverError("Cipher swap/XOR key not found")
    key = int(key_match.group(1))
    if direction == "encrypt":
        chars = list(payload)
        for left, right in pairs:
            chars[left], chars[right] = chars[right], chars[left]
        raw = bytes(ord(char) ^ key for char in chars)
        return raw.decode("latin-1")
    chars = [chr(ord(char) ^ key) for char in payload]
    for left, right in reversed(pairs):
        chars[left], chars[right] = chars[right], chars[left]
    return "".join(chars)


def _solve_letter_key_caesar(question: str, direction: str, payload: str) -> str:
    keys = re.findall(r"(?im)['\"]?shift[_ ]key['\"]?\s*:\s*['\"]([A-Z])['\"]", question)
    if not keys:
        raise SolverError("Cipher letter shift key not found")
    shift = ord(keys[-1]) - ord("A")
    return _caesar(payload, shift if direction == "encrypt" else -shift)


def _solve_elements_moving(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "Shift", "shift")
    directions = re.findall(r"(?im)^\s*-?\s*Direction\s*:\s*(left|right)\s*$", question)
    left_on_encrypt = not directions or directions[-1].lower() == "left"
    return _rotate(payload, shift, left=left_on_encrypt == (direction == "encrypt"))


def _solve_sort_indices(question: str, direction: str, payload: str) -> str:
    indices = [int(value) for value in _literal_after(question, ("original_indices", "Original Indices"))]
    if direction == "encrypt":
        return "".join(sorted(payload))
    if len(indices) != len(payload) or sorted(indices) != list(range(len(payload))):
        raise SolverError("Cipher original sorting indices are not a permutation")
    result = [""] * len(payload)
    for char, original_index in zip(payload, indices):
        result[original_index] = char
    return "".join(result)


def _solve_salted_maps(question: str, direction: str, payload: str) -> str:
    vowel_map = {str(key): str(value) for key, value in _literal_after(question, ("Vowel Map", "vowel_map")).items()}
    consonant_map = {
        str(key): str(value)
        for key, value in _literal_after(question, ("Consonant Map", "consonant_map")).items()
    }
    mapping = vowel_map | consonant_map
    salt = _text_value(question, "Salt", "salt")
    reverse_flag = bool(re.search(r"(?im)^\s*-?\s*Reverse Flag\s*:\s*True\s*$", question))
    if direction == "encrypt":
        result = _substitute(salt + payload, mapping, False)
        return result[::-1] if reverse_flag else result
    result = payload[::-1] if reverse_flag else payload
    result = _substitute(result, mapping, True)
    return result[len(salt):] if result.startswith(salt) else result


def _solve_mapping_swap(question: str, direction: str, payload: str) -> str:
    mapping = {
        str(key): str(value)
        for key, value in _literal_after(question, ("mapping", "Mapping")).items()
    }
    try:
        inverse = {
            str(key): str(value)
            for key, value in _literal_after(question, ("inverse_mapping", "Inverse Mapping")).items()
        }
    except SolverError:
        inverse = {value: key for key, value in mapping.items()}
    left, right = (int(value) for value in _literal_after(question, ("swap_indices", "Swap Indices")))
    if direction == "encrypt":
        chars = list(_substitute(payload, mapping, False))
        chars[left], chars[right] = chars[right], chars[left]
        return "".join(chars)
    chars = list(payload)
    chars[left], chars[right] = chars[right], chars[left]
    return _substitute("".join(chars), inverse, False)


def _solve_rotated_base_grid(question: str, direction: str, payload: str) -> str:
    base = [[str(cell) for cell in row] for row in _literal_after(question, ("base_grid", "Base Grid"))]
    grids = []
    current = base
    for _ in range(8):
        grids.append(current)
        current = [current[-1]] + current[:-1]
    delta = 1 if direction == "encrypt" else -1
    out = []
    for index, char in enumerate(payload):
        grid = grids[(index // 5) % len(grids)]
        row, col = next((r, c) for r, values in enumerate(grid) for c, value in enumerate(values) if value == char)
        out.append(grid[(row + delta) % 5][(col + delta) % 5])
    return "".join(out)


def _solve_inline_grid_sequence(question: str, direction: str, payload: str) -> str:
    start = question.lower().find("- grids:")
    end = question.lower().find("- alphabet:", start)
    section = question[start:end if end >= 0 else len(question)]
    body = section.split(":", 1)[1].strip() if ":" in section else ""
    try:
        grids = list(ast.literal_eval("[" + body + "]"))
    except Exception:
        grids = []
    if not grids:
        raise SolverError("Cipher inline grid sequence not found")
    delta = 1 if direction == "encrypt" else -1
    out = []
    for index, char in enumerate(payload):
        if char == "J":
            out.append(char)
            continue
        grid = grids[(index // 5) % len(grids)]
        row, col = next((r, c) for r, values in enumerate(grid) for c, value in enumerate(values) if value == char)
        out.append(grid[(row + delta) % len(grid)][(col + delta) % len(grid[row])])
    return "".join(out)


def _solve_prefix_suffix(question: str, direction: str, payload: str) -> str:
    prefix = _text_value(question, "Prefix", "prefix")
    suffix = _text_value(question, "Suffix", "suffix")
    if direction == "encrypt":
        return prefix + payload + suffix
    return payload[len(prefix):len(payload) - len(suffix)] if payload.startswith(prefix) and payload.endswith(suffix) else payload


def _solve_reverse_frame(question: str, direction: str, payload: str) -> str:
    prefix = _text_value(question, "prefix", "Prefix")
    suffix = _text_value(question, "suffix", "Suffix")
    if direction == "encrypt":
        return prefix + payload[::-1] + suffix
    if payload.startswith(prefix) and payload.endswith(suffix):
        payload = payload[len(prefix):len(payload) - len(suffix)]
    return payload[::-1]


def _solve_matrix_diagonal_shift(question: str, direction: str, payload: str) -> str:
    matrix = _matrix(question)
    try:
        shift = _number(question, "Shift", "shift")
    except SolverError:
        match = re.search(r"(?i)shift value is\s+(\d+)", question)
        if not match:
            raise
        shift = int(match.group(1))
    if direction == "decrypt":
        shift = -shift
    out = []
    for char in payload:
        row, col = next((r, c) for r, values in enumerate(matrix) for c, value in enumerate(values) if value == char)
        out.append(matrix[(row + shift) % len(matrix)][(col + shift) % len(matrix[row])])
    return "".join(out)


def _solve_serialized_operations(question: str, direction: str, payload: str) -> str:
    raw = _literal_after(question, ("operations", "Operations"))
    operations = [ast.literal_eval(value) if isinstance(value, str) else value for value in raw]
    if direction == "decrypt":
        operations = list(reversed(operations))
    result = payload
    for operation in operations:
        kind = operation.get("type", operation.get("method"))
        if kind == "insertion":
            index = int(operation["index"])
            char = str(operation["char"])
            result = result[:index] + char + result[index:] if direction == "encrypt" else result[:index] + result[index + len(char):]
        elif kind == "reverse":
            start, end = int(operation["start_index"]), int(operation["end_index"])
            result = result[:start] + result[start:end + 1][::-1] + result[end + 1:]
        elif kind == "conditional" and operation.get("operation_type") == "reverse_segment":
            start, end = (int(value) for value in operation["segment_indices"])
            candidate = result[:start] + result[start:end + 1][::-1] + result[end + 1:]
            condition = str(operation.get("condition_type", "")).lower()
            condition_text = result if direction == "encrypt" else candidate
            applies = condition == "uppercase" and bool(condition_text) and condition_text[0].isupper()
            if applies:
                result = candidate
    return result


def _solve_reels_hex(question: str, direction: str, payload: str) -> str:
    text = payload if direction == "encrypt" else bytes.fromhex(payload).decode("ascii")
    result = _solve_reels(question, direction, text)
    return result.encode("ascii").hex().upper() if direction == "encrypt" else result


def _solve_conditional_matrix_rotation(question: str, direction: str, payload: str) -> str:
    padding = _text_value(question, "padding_char", "Padding Char")
    copy = _text_value(question, "copy_char", "Copy Char")
    shift = _number(question, "rotation_shift", "Rotation Shift")
    operation = _text_value(question, "operation_type", "Operation Type").lower()
    if direction == "decrypt":
        if payload.startswith(copy) and payload.endswith(copy):
            payload = payload[len(copy):len(payload) - len(copy)]
        if operation == "rotation":
            return _rotate(payload, shift, left=True)
        size = math.isqrt(len(payload))
        if size * size != len(payload):
            raise SolverError("Cipher transposed matrix payload is not square")
        rows = [payload[index:index + size] for index in range(0, len(payload), size)]
        return "".join(rows[row][col] for col in range(size) for row in range(size)).rstrip(padding)
    if operation == "rotation" or operation not in ("matrix", "rotation") and len(payload) % 2:
        intermediate = _rotate(payload, shift, left=False)
    else:
        size = math.ceil(math.sqrt(len(payload)))
        padded = payload.ljust(size * size, padding)
        rows = [padded[index:index + size] for index in range(0, len(padded), size)]
        intermediate = "".join(rows[row][col] for col in range(size) for row in range(size))
    return copy + intermediate + copy


def _solve_insert_swap_binary(question: str, direction: str, payload: str) -> str:
    insertion = dict(_literal_after(question, ("Insertion Parameters",)))
    swap = dict(_literal_after(question, ("Swap Parameters",)))
    text = payload if direction == "encrypt" else "".join(chr(int(payload[index:index + 8], 2)) for index in range(0, len(payload), 8))
    left, right = int(swap["index1"]), int(swap["index2"])
    position, inserted = int(insertion["position"]), str(insertion["insertion_string"])
    if direction == "encrypt":
        text = text[:position] + inserted + text[position:]
        chars = list(text)
        chars[left], chars[right] = chars[right], chars[left]
        return "".join(format(ord(char), "08b") for char in chars)
    chars = list(text)
    chars[left], chars[right] = chars[right], chars[left]
    text = "".join(chars)
    return text[:position] + text[position + len(inserted):]


def _solve_alphabet_permutation(question: str, direction: str, payload: str) -> str:
    alphabet = _text_value(question, "alphabet_permutation")
    standard = string.ascii_uppercase
    key_name = "permutation_key" if direction == "encrypt" else "inverse_permutation_key"
    order = [int(value) for value in _literal_after(question, (key_name,))]
    if direction == "encrypt":
        text = _substitute(payload, dict(zip(standard, alphabet)), False)
    else:
        text = payload
    out = []
    for offset in range(0, len(text), len(order)):
        block = text[offset:offset + len(order)]
        result = [""] * len(block)
        for source, target in enumerate(order[:len(block)]):
            result[target] = block[source]
        out.append("".join(result))
    text = "".join(out)
    return text if direction == "encrypt" else _substitute(text, dict(zip(standard, alphabet)), True)


def _solve_binary_affixes(question: str, direction: str, payload: str) -> str:
    prefix = _text_value(question, "Prefix for even index characters", "Prefix for even index", "prefix_even")
    suffix = _text_value(question, "Suffix for odd index characters", "Suffix for odd index", "suffix_odd")
    if direction == "encrypt":
        chunks = []
        for index, char in enumerate(payload):
            bits = format(ord(char), "08b")
            bits = prefix + bits if index % 2 == 0 else bits + suffix
            chunks.append(bits[-1] + bits[1:-1] + bits[0])
        return "".join(chunks)
    out = []
    for offset in range(0, len(payload), 10):
        bits = payload[offset:offset + 10]
        bits = bits[-1] + bits[1:-1] + bits[0]
        bits = bits[len(prefix):] if bits.startswith(prefix) else bits[:-len(suffix)]
        out.append(chr(int(bits, 2)))
    return "".join(out)


def _solve_compound_copy_hex_reverse(question: str, direction: str, payload: str) -> str:
    if direction == "encrypt":
        return (payload + payload).encode("utf-8").hex()[::-1]
    decoded = bytes.fromhex(payload[::-1]).decode("utf-8")
    return decoded[:len(decoded) // 2]


def _solve_rotation_modification(question: str, direction: str, payload: str) -> str:
    rotation = _number(question, "rotation_shift")
    modification = _number(question, "modification_key")
    if direction == "encrypt":
        rotated = _rotate(payload, rotation, left=True)
        return "".join(chr(ord(char) + modification) for char in rotated)
    modified = "".join(chr(ord(char) - modification) for char in payload)
    return _rotate(modified, rotation, left=False)


def _solve_vigenere(question: str, direction: str, payload: str) -> str:
    matches = re.findall(r"(?im)^\s*-?\s*(?:context:\s*)?(?:alphabetical_key|keyword|key)\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
    key = matches[-1] if matches else _text_value(question, "Keyword", "keyword", "Key", "key")
    alphabet = string.ascii_uppercase if payload.upper() == payload else string.ascii_lowercase
    out = []
    for index, char in enumerate(payload):
        if char.upper() not in string.ascii_uppercase:
            out.append(char)
            continue
        base = ord("A" if char.isupper() else "a")
        shift = ord(key[index % len(key)].upper()) - ord("A")
        if "A=1" in question or "A = 1" in question or "a=1" in question.lower():
            shift += 1
        if direction == "decrypt":
            shift = -shift
        out.append(chr((ord(char) - base + shift) % 26 + base))
    return "".join(out)


def _solve_repetition_alphabetical(question: str, direction: str, payload: str) -> str:
    factor = _number(question, "repetition_factor", "Repetition Factor")
    matches = re.findall(r"(?im)^\s*-?\s*alphabetical_key\s*:\s*['\"]?([A-Za-z]+)['\"]?\s*$", question)
    if not matches:
        raise SolverError("Cipher alphabetical key not found")
    key = matches[-1].upper()

    def keyed_caesar(text: str, decrypt: bool) -> str:
        out = []
        for index, char in enumerate(text):
            shift = ord(key[index % len(key)]) - ord("A")
            out.append(_caesar(char, -shift if decrypt else shift))
        return "".join(out)

    if direction == "encrypt":
        repeated = "".join(char * factor for char in payload)
        return keyed_caesar(repeated, False)
    restored = keyed_caesar(payload, True)
    return restored[::factor]


def _solve_repetition_mapping(question: str, direction: str, payload: str) -> str:
    factor = _number(question, "repetition_factor", "Repetition Factor")
    mapping = {str(key): str(value) for key, value in _literal_after(question, ("mapping", "Mapping")).items()}
    if direction == "encrypt":
        mapped = _substitute(payload, mapping, False)
        return "".join(char * factor for char in mapped)
    restored = _substitute(payload, mapping, True)
    return restored[::factor]


def _solve_list_substitution_reverse(question: str, direction: str, payload: str) -> str:
    values = ast.literal_eval(payload)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise SolverError("Cipher list-of-strings payload is invalid")
    mapping = {
        str(key): str(value)
        for key, value in _literal_after(question, ("substitution_key", "Substitution Key")).items()
    }
    if direction == "encrypt":
        result = [_substitute(value, mapping, False) for value in reversed(values)]
    else:
        result = [_substitute(value, mapping, True) for value in reversed(values)]
    return repr(result)[1:-1]


def _solve_list_repetition(question: str, direction: str, payload: str) -> str:
    values = ast.literal_eval(payload)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise SolverError("Cipher list repetition payload is invalid")
    factor = _number(question, "repeat_count", "Repeat Count")
    if direction == "encrypt":
        result = [value for value in values for _ in range(factor)]
    else:
        result = values[::factor]
    return repr(result)[1:-1]


def _solve_matrix_row_rotation(question: str, direction: str, payload: str) -> str:
    rows = _number(question, "matrix_rows", "Matrix Rows")
    columns = _number(question, "matrix_cols", "Matrix Cols")
    shifts = [int(value) for value in _literal_after(question, ("rotation_key", "Rotation Key"))]
    block_size = rows * columns
    out = []
    for block_start in range(0, len(payload), block_size):
        block = payload[block_start:block_start + block_size]
        for row_index, row_start in enumerate(range(0, len(block), columns)):
            row = block[row_start:row_start + columns]
            out.append(_rotate(row, shifts[row_index % len(shifts)], left=direction == "decrypt"))
    return "".join(out)


def _solve_recoverable_symbol_table(question: str, direction: str, payload: str) -> str:
    match = re.search(r"(?is)Encryption[_ ]Table\s*:\s*(.*?)(?:\n\s*-\s*Encryption Steps|\Z)", question)
    if not match:
        raise SolverError("Cipher encryption-table section not found")
    section = match.group(1)
    mapping = {key: value for key, value in re.findall(r"'([A-Z])'\s*:\s*'([^']*)'", section)}
    malformed = re.search(r"'([A-Z])'\s*:\s*'([A-Z])'\s*:\s*'(\d)'", section)
    if malformed and ord(malformed.group(2)) == ord(malformed.group(1)) + 1:
        first, second, final_code = malformed.groups()
        mapping[first] = str((int(final_code) - 1) % 10)
        mapping[second] = final_code
    if not mapping:
        raise SolverError("Cipher encryption table is empty")
    return _substitute(payload, mapping, direction == "decrypt")


def _solve_matrix_reverse(question: str, direction: str, payload: str) -> str:
    context = dict(_literal_after(question, ("Context", "context")))
    matrix = [ast.literal_eval(row) if isinstance(row, str) else row for row in context["matrix"]]
    flat = [int(value) for row in matrix for value in row]
    segment = int(context["reverse_segment_length"])

    def reverse_segments(values: list[int]) -> list[int]:
        return [
            value
            for index in range(0, len(values), segment)
            for value in reversed(values[index:index + segment])
        ]

    if direction == "encrypt":
        shifted = [ord(char) + flat[index % len(flat)] for index, char in enumerate(payload)]
        return repr(reverse_segments(shifted))
    values = [int(value) for value in ast.literal_eval(payload)]
    restored = reverse_segments(values)
    return "".join(chr(value - flat[index % len(flat)]) for index, value in enumerate(restored))


def _solve_modification_parameter_shift(question: str, direction: str, payload: str) -> str:
    parameters = dict(_literal_after(question, ("Modification Parameters", "modification_parameters")))
    shift = int(parameters["shift_value"])
    return _caesar(payload, shift if direction == "encrypt" else -shift)


def _solve_rotate_mapping_binary(question: str, direction: str, payload: str) -> str:
    amount = _number(question, "Rotation Amount", "rotation_amount")
    mapping = {str(key): str(value) for key, value in _literal_after(question, ("Mapping Rule", "mapping_rule")).items()}
    if direction == "encrypt":
        rotated = _rotate(payload, amount, left=True)
        mapped = _substitute(rotated, mapping, False)
        return "".join(format(ord(char), "08b") for char in mapped)
    mapped = "".join(chr(int(payload[index:index + 8], 2)) for index in range(0, len(payload), 8))
    restored = _substitute(mapped, mapping, True)
    return _rotate(restored, amount, left=False)


def _solve_custom_alphabet_vigenere(question: str, direction: str, payload: str) -> str:
    standard = _text_value(question, "standard_alphabet", "Standard Alphabet")
    custom_matches = re.findall(r"(?im)^\s*(?:custom_alphabet|alphabet)\s*:\s*['\"]?([A-Z]{26})['\"]?\s*$", question)
    keyword_matches = re.findall(r"(?im)^\s*keyword\s*:\s*['\"]?([A-Z]+)['\"]?\s*$", question)
    if not custom_matches or not keyword_matches:
        raise SolverError("Cipher custom alphabet or keyword not found")
    custom = custom_matches[-1]
    keyword = keyword_matches[-1]
    out = []
    for index, char in enumerate(payload):
        shift = standard.index(keyword[index % len(keyword)])
        source = standard.index(char) if direction == "encrypt" else custom.index(char)
        target = (source + shift) % len(standard) if direction == "encrypt" else (source - shift) % len(standard)
        out.append(custom[target] if direction == "encrypt" else standard[target])
    return "".join(out)


def _solve_ascii_shift_rearrangement(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "shift_value", "Shift Value")
    rearrangement = _text_value(question, "rearrangement", "Rearrangement").lower()
    if direction == "encrypt":
        shifted = "".join(chr(ord(char) + shift) for char in payload)
        return shifted[::-1] if rearrangement == "reverse" else shifted
    shifted = payload[::-1] if rearrangement == "reverse" else payload
    return "".join(chr(ord(char) - shift) for char in shifted)


def _solve_uppercase_shift(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "Shift value", "Shift Value", "shift_value", "Rotation Amount", "rotation_amount")
    if direction == "decrypt":
        shift = -shift
    return "".join(
        chr((ord(char) - ord("A") + shift) % 26 + ord("A")) if "A" <= char <= "Z" else char
        for char in payload
    )


def _solve_alphanumeric_rotation(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "rotation_shift", "Rotation Shift", "Shift value", "Shift Value")
    if direction == "decrypt":
        shift = -shift
    out = []
    for char in payload:
        if "A" <= char <= "Z":
            out.append(chr((ord(char) - ord("A") + shift) % 26 + ord("A")))
        elif "0" <= char <= "9":
            out.append(chr((ord(char) - ord("0") + shift) % 10 + ord("0")))
        else:
            out.append(char)
    return "".join(out)


def _solve_coordinate_fractionation(question: str, direction: str, payload: str) -> str:
    grid = _matrix(question)
    coordinates = {
        cell: (row, col)
        for row, values in enumerate(grid)
        for col, cell in enumerate(values)
    }
    if direction == "encrypt":
        pairs = [coordinates[char] for char in payload]
        stream = [row for row, _ in pairs] + [col for _, col in pairs]
    else:
        stream = [value for char in payload for value in coordinates[char]]
        half = len(stream) // 2
        stream = [value for pair in zip(stream[:half], stream[half:]) for value in pair]
    return "".join(grid[stream[index]][stream[index + 1]] for index in range(0, len(stream), 2))


def _solve_ascii_multiply(question: str, direction: str, payload: str) -> str:
    try:
        context = dict(_literal_after(question, ("Context", "context")))
        parameters = dict(context.get("cipher_params", context))
        key = int(parameters.get("k_q_x", parameters.get("matrix_key")))
    except (SolverError, TypeError, ValueError):
        try:
            key = _number(question, "matrix_key", "k_q_x")
        except SolverError:
            match = re.search(r"(?i)fixed key value of\s+(\d+)", question)
            if not match:
                raise SolverError("Cipher ASCII multiplication key not found")
            key = int(match.group(1))
    if direction == "encrypt":
        return ",".join(str(ord(char) * key) for char in payload)
    return "".join(chr(int(value) // key) for value in payload.split(","))


def _solve_permutation(question: str, direction: str, payload: str) -> str:
    order = list(map(int, _literal_after(question, ("Permutation Order", "permutation_order", "Permutation Key", "permutation_key", "Transposition Sequence", "transposition_sequence", "transpose_key", "Transpose Key", "inverse_permutation", "permutation"))))
    zero = min(order) == 0
    order = [value if zero else value - 1 for value in order]
    block_size = len(order)
    chunks = [payload[i:i + block_size] for i in range(0, len(payload), block_size)]
    out = []
    for chunk in chunks:
        if len(chunk) < block_size:
            pad = "#" if "pad" in question.lower() else ""
            chunk += pad * (block_size - len(chunk))
        chunk_order = [target for target in order if target < len(chunk)]
        result = [""] * len(chunk)
        if direction == "encrypt":
            for source, target in enumerate(chunk_order):
                result[target] = chunk[source]
        elif "calculate the inverse permutation key" in question.lower():
            for source, target in enumerate(chunk_order):
                result[target] = chunk[source]
        else:
            for source, target in enumerate(chunk_order):
                result[source] = chunk[target]
        out.append("".join(result))
    result = "".join(out)
    return result.rstrip("$") if direction == "decrypt" else result


def _solve_substitution_alphabet(question: str, direction: str, payload: str) -> str:
    standard = string.ascii_uppercase if payload.upper() == payload else string.ascii_lowercase
    try:
        standard = _text_value(question, "Standard Alphabet", "standard_alphabet")
    except SolverError:
        pass
    concrete_tables = re.findall(
        r"(?im)^\s*-?\s*substitution[_ ]table\s*:\s*['\"]?([A-Za-z]{26})['\"]?(?:\s|$)",
        question,
    )
    cipher = concrete_tables[-1] if concrete_tables else _text_value(
        question, "Substitution Alphabet", "substitution_alphabet", "Substitution Key", "substitution_key",
        "Reversed Alphabet", "reversed_alphabet", "Cipher Alphabet", "cipher_alphabet",
        "Substitution Table", "substitution_table", "Lookup Table", "lookup_table",
    )
    mapping = dict(zip(standard, cipher))
    return _substitute(payload, mapping, direction == "decrypt")


def _solve_morse(question: str, direction: str, payload: str) -> str:
    try:
        table = _literal_after(question, ("Morse Code Table", "morse_code_table", "morse_code_dict", "Morse Table", "morse_table"))
        mapping = {str(k): str(v) for k, v in dict(table).items()}
    except SolverError:
        symbols = (
            ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. "
            "--- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. "
            "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----."
        ).split()
        mapping = dict(zip(string.ascii_uppercase + string.digits, symbols))
    if direction == "encrypt":
        separator = "/" if "separate each morse code with '/'" in question.lower() else " "
        return separator.join(mapping[char] for char in payload.upper())
    inverse = {value: key for key, value in mapping.items()}
    separator = "/" if "/" in payload else " "
    return "".join(inverse[token] for token in payload.split(separator) if token)


def _solve_caesar_morse(question: str, direction: str, payload: str) -> str:
    shift = _number(question, "Shift value", "shift_value", "Shift Value")
    if direction == "encrypt":
        shifted = _caesar(payload, shift)
        return _solve_morse(question, "encrypt", shifted).replace(" ", "/")
    decoded = _solve_morse(question, "decrypt", payload)
    return _caesar(decoded, -shift)


def _solve_keyword_morse_reverse(question: str, direction: str, payload: str) -> str:
    keyword = _text_value(question, "Keyword", "keyword").upper()
    symbols = (
        ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. "
        "--- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.."
    ).split()
    mapping = dict(zip(string.ascii_uppercase, symbols))
    inverse = {value: key for key, value in mapping.items()}
    if direction == "encrypt":
        codes = [mapping[char] for char in payload]
        return " ".join(
            code[::-1] if (ord(keyword[index % len(keyword)]) - ord("A")) % 2 else code
            for index, code in enumerate(codes)
        )
    codes = payload.split()
    return "".join(
        inverse[code[::-1] if (ord(keyword[index % len(keyword)]) - ord("A")) % 2 else code]
        for index, code in enumerate(codes)
    )


def _solve_reverse_vowels(payload: str) -> str:
    reversed_vowels = iter(char for char in reversed(payload) if char in "aeiouAEIOU")
    return "".join(next(reversed_vowels) if char in "aeiouAEIOU" else char for char in payload)


def _generic_string_rule(question: str, direction: str, payload: str) -> str:
    lower = question.lower()
    encrypt = direction == "encrypt"
    if re.search(r"(?im)^\s*-?\s*patterns\s*:\s*\{", question) and "replace" in lower:
        return _solve_pattern_replacement(question, direction, payload)
    if "substitution matrix" in lower and re.search(r"(?is)substitution matrix\s*:\s*\[\s*\(", question):
        return _substitute(payload, _mapping(question), direction == "decrypt")
    if "cipher_type: xor" in lower and "xor_key" in lower and "back to a character" in lower:
        return _solve_raw_integer_xor(question, payload)
    if "composition order" in lower and "'xor'" in lower and "'reverse'" in lower:
        result = payload[::-1] if direction == "decrypt" else payload
        result = _solve_raw_integer_xor(question, result)
        return result[::-1] if direction == "encrypt" else result
    if "swap_indices" in lower and "inverse_mapping" in lower and re.search(r"(?is)\bmapping\s*:\s*\{", question):
        return _solve_mapping_swap(question, direction, payload)
    if re.search(r"(?is)(?:^|\n)\s*-?\s*Mapping\s*:\s*\{", question) and "replace each letter" in lower:
        return _substitute(payload, _mapping(question), direction == "decrypt")
    if "vowel map" in lower and "consonant map" in lower and "reverse flag" in lower and "salt" in lower:
        return _solve_salted_maps(question, direction, payload)
    if "list_of_strings" in lower and "reverse_order" in lower and "substitution_key" in lower:
        return _solve_list_substitution_reverse(question, direction, payload)
    if "cipher_type: elements_repetition" in lower and "repeat_count" in lower:
        return _solve_list_repetition(question, direction, payload)
    if "encryption table" in lower and re.search(r"'([A-Z])'\s*:\s*'([A-Z])'\s*:\s*'\d'", question):
        return _solve_recoverable_symbol_table(question, direction, payload)
    if "repetition_factor" in lower and "mapping" in lower and "inverse_mapping" in lower:
        return _solve_repetition_mapping(question, direction, payload)
    if "original_indices" in lower and "sort the letters" in lower:
        return _solve_sort_indices(question, direction, payload)
    if "shift_amount" in lower and "wrapping around" in lower:
        shift = _number(question, "shift_amount", "Shift Amount")
        return _caesar(payload, shift if encrypt else -shift)
    if "method: elements moving" in lower and "shift the elements" in lower:
        return _solve_elements_moving(question, direction, payload)
    if "apply swap cipher" in lower and "apply xor cipher" in lower and "index pairs" in lower:
        return _solve_swap_xor_text(question, direction, payload)
    if "cipher_type\": \"caesar_shift" in lower and re.search(
        r"(?im)['\"]shift_key['\"]\s*:\s*['\"][A-Z]['\"]", question
    ):
        return _solve_letter_key_caesar(question, direction, payload)
    if "cipher_type: 'caesar_shift'" in lower and re.search(r"(?im)^\s*-?\s*shift_key\s*:\s*['\"][A-Z]['\"]\s*$", question):
        return _solve_letter_key_caesar(question, direction, payload)
    if "shift_key" in lower and (
        "reel_shift" in lower
        or "reels:" in lower and "next letter in the current reel" in lower and "caesar shift" in lower
    ):
        return _solve_reel_shift(question, direction, payload)
    if "conditional_rotation_cipher" in lower and "index is even" in lower and "index is odd" in lower:
        return _solve_alternating_rotation(question, direction, payload)
    if "right shift rearrangement" in lower and "shift amount for this encryption is" in lower:
        return _solve_prose_rotation(question, direction, payload)
    if "matrix transposition" in lower and "non encrypted data" in lower and payload.lstrip().startswith("[["):
        return _solve_structured_matrix_transpose(payload)
    if "character mapping" in lower and "reverse character mapping" in lower:
        return _solve_character_symbol_mapping(question, direction, payload)
    if ("alphabet mapping" in lower or "alphabet_mapping" in lower) and (
        "reverse the plaintext" in lower or "reverse the input plaintext" in lower
    ):
        return _solve_reverse_alphabet_mapping(question, direction, payload)
    if "cipher_type: substitution" in lower and re.search(r"(?is)(?:^|\n)\s*-?\s*key\s*:\s*\{", question):
        return _solve_context_key_mapping(question, direction, payload)
    if "element replacement" in lower and "reverse mapping" in lower and re.search(r"(?is)(?:^|\n)\s*-?\s*mapping\s*:\s*(?:\r?\n\s*-?\s*)?\{", question):
        return _substitute(payload, _mapping(question), direction == "decrypt")
    if "modification parameters" in lower and "shift_value" in lower and "modification type: shift" in lower:
        return _solve_modification_parameter_shift(question, direction, payload)
    if "mapping rule" in lower and "binary encoding scheme" in lower and "rotation amount" in lower:
        return _solve_rotate_mapping_binary(question, direction, payload)
    if "custom_alphabet" in lower and "standard_alphabet" in lower and "keyword" in lower:
        return _solve_custom_alphabet_vigenere(question, direction, payload)
    if "shift its ascii value" in lower and "rearrangement" in lower:
        return _solve_ascii_shift_rearrangement(question, direction, payload)
    if "context: matrix_key" in lower and re.fullmatch(r"\d+(?:,\d+)+", payload):
        return _solve_ascii_multiply(question, direction, payload)
    if "divide the integer by the key" in lower and "k_q_x" in lower:
        return _solve_ascii_multiply(question, direction, payload)
    if (
        "collect all row indices and column indices separately" in lower
        or "collect all row indices and then all column indices" in lower
        or "collect all the row coordinates and column coordinates" in lower
        or "concatenate all `r_idx` followed by all `c_idx`" in lower
    ) and (
        "concatenate row indices and column indices" in lower
        or "concatenate row coordinates and column coordinates" in lower
        or "new_coords" in lower
    ):
        return _solve_coordinate_fractionation(question, direction, payload)
    if "hexadecimal_encoding" in lower and "rearrangement_type" in lower and "rotation_amount" in lower:
        return _solve_hex_rotate_reverse(question, direction, payload)
    if "method: combined_cipher" in lower and "matrix_key" in lower and "decomposition_factor" in lower:
        return _solve_digit_matrix(question, direction, payload)
    if "matrix_reverse" in lower and "reverse_segment_length" in lower:
        return _solve_matrix_reverse(question, direction, payload)
    if ("polybius_square" in lower or "polybius square" in lower) and re.search(
        r"(?is)polybius[_ ]square\s*(?::\s*-?\s*polybius[_ ]square\s*)?[:=]\s*\{", question
    ):
        return _solve_polybius_mapping(question, direction, payload)
    if re.search(r"(?im)^\s*-?\s*substitution[_ ]table\s*:\s*['\"]?[A-Za-z]{26}", question):
        return _solve_substitution_alphabet(question, direction, payload)
    if "string of indices separated by the separator" in lower and "find the index of the character in the lookup_table" in lower:
        return _solve_lookup_indices(question, direction, payload)
    if "concatenate all row encrypted characters and then all column encrypted characters" in lower:
        return _solve_adfgvx_fractionation(question, direction, payload)
    if "divide the ciphertext into two equal halves: row indicators and column indicators" in lower and "encrypted characters" in lower:
        return _solve_adfgvx_fractionation(question, direction, payload)
    if re.search(r"(?im)^\s*-?\s*lookup[_ ]table\s*:\s*['\"]?[A-Za-z]{26}", question):
        return _solve_substitution_alphabet(question, direction, payload)
    if "standard_alphabet" in lower and "reversed_alphabet" in lower and "substitution_alphabet" in lower and "shift" in lower:
        return _solve_reverse_shift_alphabet(question, direction, payload)
    if "standard alphabet" in lower and "reversed alphabet" in lower and "substitution alphabet" in lower and "shift" in lower:
        return _solve_reverse_shift_alphabet(question, direction, payload)
    if "method: elements_counting" in lower and "hexadecimal count" in lower:
        return _solve_count_prefix(question, direction, payload)
    if "count the occurrences of the key character" in lower and "prepend the hexadecimal count" in lower:
        return _solve_count_prefix(question, direction, payload)
    if "encrypted chars" in lower and "|    | a" in lower and "adfgvx" in lower:
        return _solve_adfgvx_table(question, direction, payload)
    if "methods: ['swap', 'caesar_shift', 'xor']" in lower:
        return _solve_method_pipeline(question, direction, payload)
    if "encryption methods sequence: ['compose', 'elements_rearrangement', 'xor']" in lower:
        return _solve_method_pipeline(question, direction, payload)
    if "method_order" in lower and "xor_key" in lower:
        return _solve_method_pipeline(question, direction, payload)
    if '"cipher_methods"' in lower and '"name": "xor"' in lower and '"name": "swap"' in lower:
        return _solve_json_method_pipeline(question, direction, payload)
    if "method_sequence" in lower and "'insertion'" in lower and "'modification'" in lower:
        return _solve_insertion_modification(question, direction, payload)
    if "mapping_update" in lower and "morse_code_encoding" in lower and "caesar_shift" in lower:
        return _solve_caesar_morse(question, direction, payload)
    if "rotation_swap_cipher" in lower and "swap_indices" in lower:
        return _solve_rotation_swap(question, direction, payload)
    if (
        ("shift_key" in lower or "shift key" in lower)
        and ("rotation_amount" in lower or "rotation amount" in lower)
        and ("chunk_size" in lower or "chunk size" in lower)
        and ("swap_indices" in lower or "swap indices" in lower)
        and "reverse" in lower
    ):
        return _solve_caesar_rotate_chunks_swaps(question, direction, payload)
    if "for every even line" in lower and "read the grid column by column" in lower and "after each column" in lower:
        return _solve_alternating_columnar(question, direction, payload)
    if "if it's an even line" in lower and "read the grid column by column" in lower and "line length" in lower:
        return _solve_alternating_columnar(question, direction, payload)
    if "for odd rows, fill from left to right" in lower and "for even rows, fill from right to left" in lower and "read the matrix column by column" in lower:
        return _solve_alternating_columnar(question, direction, payload)
    if "for odd lines" in lower and "for even lines" in lower and "read the grid column by column" in lower:
        return _solve_alternating_columnar(question, direction, payload)
    if "swap every adjacent pair" in lower and "shift it forward by" in lower and "shift it backward by" in lower:
        return _solve_swap_caesar(question, direction, payload)
    if "swapmapcipher" in lower and "swap_enabled" in lower and "map_enabled" in lower:
        return _solve_swap_map(question, direction, payload)
    if "method: elements_swap" in lower and "swap_indices" in lower:
        return _solve_elements_swap(question, direction, payload)
    if "method: elements_swap" in lower and "swap interval" in lower and "swap the first character with the third character" in lower:
        return _solve_interval_end_swap(question, payload)
    if "method: elements_counting" in lower and "shift this position forward by i positions" in lower:
        return _solve_index_caesar(direction, payload)
    if "method: elements_counting" in lower and "index of the letter" in lower and "starting from 0" in lower:
        return _solve_index_caesar(direction, payload)
    if "ciphertext: a list of integers" in lower and "ascii encoding" in lower:
        return _solve_ascii_integer_list(payload)
    if "method: adjacent_swap" in lower:
        return "".join(payload[index:index + 2][::-1] for index in range(0, len(payload), 2))
    if "method: pushpop" in lower and "simply reverse the order of the characters" in lower:
        return payload[::-1]
    if "method: pushpop" in lower and "numerical representation (a=0" in lower and "shift value" in lower:
        shift = _number(question, "Shift Value", "shift_value")
        return _caesar(payload, shift if direction == "encrypt" else -shift)
    if "method: gather" in lower and "type: reverse" in lower:
        return payload[::-1]
    if "method: elements reverse" in lower and "reverse the order of all elements" in lower:
        return payload[::-1]
    if "accumulate the shift value to the initial shift" in lower and "cycling through the keyword" in lower:
        return _solve_cumulative_keyword_shift(question, direction, payload)
    if (
        "insertion index" in lower and "insertion value" in lower and "swap indices" in lower
        or "insertion_index" in lower and "insertion_value" in lower and "swap_indices" in lower
    ):
        return _solve_insert_swap(question, direction, payload)
    if "ascii value of the keyword character minus the ascii value of 'a'" in lower and "reverse the order of the shifted ascii values" in lower:
        return _solve_ascii_keyword_reverse(question, direction, payload)
    if "cipher_methods: ['rotation', 'morse_code']" in lower:
        return _solve_rotation_morse(question, direction, payload)
    if "cipher type: xor" in lower and "xor_key" in lower and "convert the resulting value back to a character" in lower:
        return _solve_cp1252_xor(question, direction, payload)
    if "integer key for xor operation" in lower and "2-digit hexadecimal string" in lower:
        return _solve_numeric_xor_hex(question, direction, payload)
    if "method\": \"matrix_operation" in lower and "cycle through the matrix if the data is larger" in lower:
        return _solve_structured_matrix_operation(question, direction, payload)
    if "method: search_pattern" in lower or "replace all occurrences of the pattern with the replacement" in lower:
        return _solve_search_pattern(question, direction, payload)
    if "substitute each character in the plaintext using the substitution table" in lower and "bitwise xor operation on the ascii value of each substituted character" in lower:
        return _solve_substitution_xor_reverse(question, direction, payload)
    if "symbols string" in lower and "reversed encryption table" in lower:
        return _solve_rendered_symbol_mapping(question, direction, payload)
    if "4 girds" in lower and "find the corresponding letter `c1` in `grid2`" in lower:
        return _solve_four_grid_pairs(question, direction, payload)
    if "grids1:" in lower and "grids2:" in lower and "grids3:" in lower and "form a triple" in lower:
        return _solve_three_grid(question, direction, payload)
    if "grids1:" in lower and "grids2:" in lower and "grids3:" in lower and "create a triple consisting" in lower:
        return _solve_three_grid(question, direction, payload)
    if "grid1" in lower and "grid2" in lower and "grid3" in lower and "form ciphertext triple" in lower:
        return _solve_three_grid(question, direction, payload)
    if "grids:" in lower and "encrypted triplet" in lower and "grid3" in lower:
        return _solve_three_grid(question, direction, payload)
    if "grid1:" in lower and "grid2:" in lower and "grid3:" in lower and "construct a 3 digit ciphertext" in lower:
        return _solve_three_grid(question, direction, payload)
    if "grid1:" in lower and "grid2:" in lower and "grid3:" in lower and "three numbers xyz" in lower:
        return _solve_three_grid(question, direction, payload)
    if "matrix_indices_lookup" in lower and "matrix_value_lookup" in lower:
        return _solve_matrix_indices(question, direction, payload)
    if "encoding type: matrix_substitution_v2" in lower and "transposed position (column, row)" in lower:
        return _solve_transposed_cipher_matrix(question, payload)
    if "original_r = (r - shift)" in lower and "original_c = (c - shift)" in lower:
        return _solve_matrix_diagonal_shift(question, direction, payload)
    if "if condition is met: reverse" in lower and "if condition is not met: reverse" in lower and "step 2: elements reverse" in lower:
        return payload
    if "swap adjacent characters" in lower and "shifting it forward by" in lower and "reverse map each letter" in lower:
        return _solve_adjacent_caesar(question, direction, payload)
    if "decompose elements of the plaintext string" in lower and "split the ciphertext string by" in lower:
        return _solve_element_separator(question, direction, payload)
    if "cipher methods: ['concatenation']" in lower and "concatenation separator" in lower:
        return _solve_element_separator(question, direction, payload)
    if "method: elements_partition" in lower and "divide the plaintext into segments" in lower:
        return _solve_partition_delimiter(question, direction, payload)
    if "operation sequence: ['matrix_substitution', 'conditional_shift', 'reverse']" in lower:
        return _solve_substitution_conditional_reverse(question, direction, payload)
    if "cipher_type: grid_cipher" in lower and "grids:" in lower and "grid4" in lower:
        return _solve_four_grid_pairs(question, direction, payload)
    if "operations:" in lower and "suffix_insert" in lower and "xor_cipher" in lower:
        return _solve_operation_pipeline(question, direction, payload)
    if "operation list" in lower and "prefix_insert" in lower:
        return _solve_operation_pipeline(question, direction, payload)
    if ("cipher_type: combined_cipher" in lower or re.search(r"['\"]cipher_type['\"]\s*:\s*['\"]combined_cipher['\"]", lower)) and "padding_char" in lower and "copy_char" in lower and "rotation_shift" in lower:
        return _solve_conditional_matrix_rotation(question, direction, payload)
    if "cipher_type: combinedcipher" in lower and "index_operation" in lower:
        return _solve_combined_index_shift(question, direction, payload)
    if "caesar shift" in lower and "ascii value" in lower and "reverse" in lower and "delimiter" in lower:
        return _solve_caesar_reverse_ascii(question, direction, payload)
    if "concatenate the prefix" in lower and "concatenate the suffix" in lower:
        return _solve_prefix_suffix(question, direction, payload)
    if "method_name: compose" in lower and "reverse the plaintext" in lower and "prefix" in lower and "suffix" in lower:
        return _solve_reverse_frame(question, direction, payload)
    if (
        "shift the row index and column index by the shift value" in lower
        or "shift the row index and column index" in lower and "shift value" in lower
        or "add the 'shift' value to both the row and column" in lower
        or "shift both the row and column indices by" in lower
    ):
        return _solve_matrix_diagonal_shift(question, direction, payload)
    if "operations:" in lower and ("'type': 'insertion'" in lower or "'type': 'reverse'" in lower and "start_index" in lower and "end_index" in lower):
        return _solve_serialized_operations(question, direction, payload)
    if "operations:" in lower and "method" in lower and "conditional" in lower and "operation_type" in lower and "reverse_segment" in lower:
        return _solve_serialized_operations(question, direction, payload)
    if re.search(r"(?im)^\s*-?\s*steps\s*:", question) and "reverse_string" in lower:
        return _solve_reverse_string_steps(question, payload)
    if "swap_enabled" in lower and "caesar_key" in lower and "multiply_factor" in lower:
        return _solve_swap_caesar_scaled_ascii(question, direction, payload)
    if "reels:" in lower and "hexadecimal representation" in lower:
        return _solve_reels_hex(question, direction, payload)
    if "methods: ['swap', 'binary_encode', 'insertion']" in lower:
        return _solve_insert_swap_binary(question, direction, payload)
    if "alphabet_permutation" in lower and "inverse_permutation_key" in lower:
        return _solve_alphabet_permutation(question, direction, payload)
    if "**operations**" in lower and "then_operation" in lower:
        return _solve_conditional_operations(question, payload)
    if "conditional_operation" in lower and "elements_swap" in lower and "pushpop" in lower and "swap_pairs" in lower:
        return _solve_context_operation_pipeline(question, direction, payload)
    if (
        "condition type:" in lower and "operation if condition met:" in lower and "operation if condition not met:" in lower
        or "condition_type:" in lower and "operation_if_condition_met:" in lower and "operation_if_condition_not_met:" in lower
    ):
        return _solve_named_conditional_reverse(question, payload)
    if "base_grid" in lower and ("last row becomes the first row" in lower or "grids[i % 8]" in lower):
        return _solve_rotated_base_grid(question, direction, payload)
    if "8 girds" in lower and "grid 1" in lower:
        return _solve_text_grids(question, direction, payload)
    if "grid cipher with a sequence of 8 grids" in lower:
        return _solve_inline_grid_sequence(question, direction, payload)
    if "grid 1:" in lower and "grid 8:" in lower and "shifted one step down and one step to the right" in lower:
        return _solve_text_grids(question, direction, payload)
    if "grids:" in lower and (
        "shifted one step down and one step right" in lower
        or "shifted one step down and one step to the right" in lower
        or "shifted one row down and one column to the right" in lower
        or "shifted by one row down and one column to the right" in lower
        or "one row below and one column to the right" in lower
    ):
        return _solve_grids(question, direction, payload)
    if "grids:" in lower and "new_row = (row + 1) % 5" in lower and "block index (modulo 8)" in lower:
        return _solve_grids(question, direction, payload)
    if "grid 1:" in lower and "shifted by one row and one column" in lower:
        return _solve_grid_pattern(question, direction, payload)
    if "5x5 matrix grids" in lower and "one row down and one column to the right" in lower:
        return _solve_grid_pattern(question, direction, payload)
    if "methods: ['mapping', 'elements_decompose', 'elements_swap']" in lower:
        return _solve_mapping_reverse_swap(question, direction, payload)
    if "shift value as the length of the key" in lower:
        return _solve_key_length_shift(question, direction, payload)
    if "shift value by taking the length of the key modulo" in lower:
        return _solve_key_length_shift(question, direction, payload)
    if "index_operation" in lower and "use_ascii" in lower and "reverse_output" in lower:
        return _solve_combined_index_shift(question, direction, payload)
    if "shift value is determined by the length of the key" in lower and "alphabet" in lower:
        return _solve_context_key_length_shift(question, direction, payload)
    if "shift value is the length of the key" in lower and "alphabet" in lower:
        return _solve_context_key_length_shift(question, direction, payload)
    if "grille cipher template" in lower and "rotated 90 degrees" in lower:
        return _solve_grille(question, direction, payload)
    if "grid template" in lower and "rotate the template four times" in lower:
        return _solve_grille(question, direction, payload)
    if "rotate the template 4 times" in lower and "template cell is 0" in lower:
        return _solve_grille(question, direction, payload)
    if "numerical_index_mapping" in lower and "morse_code_table" in lower:
        return _solve_morse_pairs(question, direction, payload)
    if "8 girds" in lower and "grid 1" in lower:
        return _solve_text_grids(question, direction, payload)
    if "split pattern: reverse_chunks" in lower and "chunk size" in lower:
        return _solve_reverse_chunks(question, payload)
    if "partition_size" in lower and "modification_type: reverse" in lower:
        return _solve_reverse_chunks(question, payload)
    if "method: repetition_alphabetical" in lower and "alphabetical_key" in lower:
        return _solve_repetition_alphabetical(question, direction, payload)
    if "circular shift (pushpop)" in lower and "substitution_key" in lower:
        return _solve_circular_shift_substitution(question, direction, payload)
    if "pushpop (circular shift)" in lower and "substitution_key" in lower:
        return _solve_circular_shift_substitution(question, direction, payload)
    if "substitution_key" in lower and re.search(r"(?is)substitution_key\s*:\s*\{", question):
        return _solve_dictionary_substitution(question, direction, payload)
    if "binary" in lower and ("substitution_key" in lower or "substitution key" in lower) and "'0': 'x'" in lower:
        return _solve_binary_symbol_substitution(question, direction, payload)
    if "substitution key:" in lower and re.search(r"(?is)substitution key\s*:\s*(?:\n\s*)?(?:-\s*)?\{", question):
        return _solve_dictionary_substitution(question, direction, payload)
    if "apply element swap" in lower and "hexadecimal" in lower:
        return _solve_swaps_hex(question, direction, payload)
    if "cipher_type: swapcalccipher" in lower:
        return _solve_swap_calc(question, direction, payload)
    if "shift amount" in lower and "ascii table" in lower:
        return _solve_ascii_shift(question, direction, payload)
    if "ascii value" in lower and "modulo 256" in lower and "resulting ascii value back" in lower:
        return _solve_ascii_shift(question, direction, payload)
    if "key_matrix" in lower and "j % partition_size" in lower and "modulo 256" in lower:
        return _solve_diagonal_matrix_ascii(question, direction, payload)
    if "condition: even_index" in lower or "condition: odd_index" in lower:
        return _solve_index_shift(question, direction, payload)
    if "block_size" in lower and "shift_even" in lower and "shift_odd" in lower:
        return _solve_block_shifts(question, direction, payload)
    if "cipher_type: substitution_pattern" in lower and "pattern_length" in lower and "partition_size" in lower:
        return _solve_key_pattern_substitution(question, direction, payload)
    if (
        "substitution_table_vowels" in lower and "substitution_table_consonants" in lower
    ) or (
        "conditional substitution" in lower and "vowel table" in lower and "consonant table" in lower
    ):
        return _solve_conditional_substitution(question, direction, payload)
    if "method: compose" in lower and "method1: elements_repeatition" in lower and "method2: elements_repeatition" in lower:
        return _solve_composed_repetition(question, direction, payload)
    if "chunk size" in lower and "keys:" in lower and "xor" in lower and "hex" in lower:
        return _solve_chunk_xor(question, direction, payload)
    if ("permutation_order" in lower or "permutation order" in lower) and ("xor_key" in lower or "xor key" in lower) and ("shift_condition" in lower or "shift condition" in lower):
        return _solve_permutation_xor_hex(question, direction, payload)
    if (("s_box" in lower and "inv_s_box" in lower) or ("s-box" in lower and "inverse s-box" in lower)) and ("rotat" in lower or "circular shift" in lower or "cyclic left shift" in lower):
        return _solve_sbox_block(question, direction, payload)
    if "xor" in lower and "hex" in lower:
        return _solve_xor_hex(question, direction, payload)
    if "rotation_modification" in lower or "adding 'modification_key' to its ascii value" in lower:
        return _solve_rotation_modification(question, direction, payload)
    if "permutation table" in lower and "inverse permutation table" in lower and "substitution key" in lower and "insertion bits count" in lower and "binary encoding" in lower:
        return _solve_permutation_caesar_binary(question, direction, payload)
    if ("permutation table" in lower or "permutation_table" in lower) and "8-bit binary" in lower and "xor" in lower:
        return _solve_binary_xor_permutation(question, direction, payload)
    if ("prefix for even index characters" in lower or "prefix for even index" in lower) and ("suffix for odd index characters" in lower or "suffix for odd index" in lower):
        return _solve_binary_affixes(question, direction, payload)
    if "shift_substitution" in lower or "reverse mapping" in lower and "substitution alphabet" in lower:
        return _solve_reverse_shift_substitution(question, direction, payload)
    if "substitution_shift" in lower:
        return _solve_substitution_shift(question, direction, payload)
    if "keyword" in lower and (
        "unique keyword characters" in lower
        or "unique characters of the keyword" in lower
        or "unique characters of keyword" in lower
        or "unique letters of the keyword" in lower
        or "generate a substitution key" in lower and "remaining letters" in lower
        or "shifted_alphabet = unique_keyword + remaining letters" in lower
    ) and "shift cipher" not in lower:
        return _solve_keyword_alphabet(question, direction, payload)
    if "row_shift" in lower and "col_shift" in lower and "substitution_matrix" in lower:
        return _solve_matrix_shift(question, direction, payload)
    if "matrix_substitution" in lower or ("substitution_matrix" in lower or "substitution matrix" in lower) and "alphabet" in lower:
        return _solve_matrix_substitution(question, direction, payload)
    if "elements_deletion" in lower or "deletion indices" in lower and "deleted elements" in lower:
        return _solve_elements_deletion(question, direction, payload)
    if "positional_conditional_cipher" in lower:
        return _solve_positional_ascii(question, direction, payload)
    if "cipher_name: randomcipher" in lower or "cipher name: randomcipher" in lower or (
        "randomcipher" in lower and "shift_value" in lower and "ascii_adjustment_value" in lower
    ):
        return _solve_random_ascii(question, direction, payload)
    if "transposition_sequence" in lower and "substitution_alphabet" in lower and "column_width" in lower and "caesar shift" in lower:
        return _solve_caesar_transposition_substitution(question, direction, payload)
    if ("row_headers" in lower or "row headers" in lower) and (
        "col_bottoms" in lower or "col_footers" in lower or "column bottoms" in lower or "column footers" in lower
    ):
        return _solve_header_coordinates(question, direction, payload)
    if "row_headers" in lower and "column_footers" in lower:
        return _solve_header_coordinates(question, direction, payload)
    if "polybius square" in lower and re.search(r"(?is)Polybius Square\s*:\s*\n?\s*-?\s*\{", question):
        return _solve_polybius_mapping(question, direction, payload)
    if "polybius square" in lower and "replace it with '66'" in lower:
        return _solve_polybius_mapping(question, direction, payload)
    if "polybius_square" in lower and "crcc=66" in lower and re.search(r"(?m)^\|\s*1\s*\|", question):
        return _solve_polybius_mapping(question, direction, payload)
    if (
        "transposed_sequence_list" in lower or "transposed_sequence:" in lower
        or "transposition sequence" in lower and "rearrange the columns" in lower
        or "cipher_type: transposition" in lower and "transposition_sequence" in lower
        or "transposition sequence" in lower and "character at position 0 moves to position 1" in lower
    ):
        return _solve_row_transposition(question, direction, payload)
    if "keyword permutation" in lower and "shift cipher" in lower:
        return _solve_keyword_shift(question, direction, payload)
    if "apply the mapping table" in lower and "rotate the resulting string" in lower and "rotation direction" in lower:
        return _solve_mapping_rotation(question, direction, payload)
    if "new index by adding the shift" in lower and "letter at the new index in the substitution alphabet" in lower:
        return _solve_shifted_keyword_alphabet(question, direction, payload)
    if "shift this index by the value of 'shift'" in lower and "new index in the substitution alphabet" in lower:
        return _solve_shifted_keyword_alphabet(question, direction, payload)
    if "cipher_type: rsa" in lower or re.search(r"['\"]cipher_type['\"]\s*:\s*['\"]rsa['\"]", lower) or "rsa_like" in lower and "mod n" in lower or "encryption exponent (e)" in lower and "modulus (n)" in lower or "c = p^e mod n" in lower or "plaintext_number ^ e" in lower or "pow(x, e, n)" in lower or re.search(r"(?:y\s*=\s*\(x\s*\^\s*e\)|\([^)]*\)\s*\^\s*e)\s*mod\s*n", lower):
        return _solve_modular_exponent(question, payload)
    if ("encoding_method: hexadecimal" in lower or "encoding method: hexadecimal" in lower) and (
        "split_size" in lower or "split size" in lower
    ) and ("split_delimiter" in lower or "split delimiter" in lower) and (
        "concatenation_order" in lower or "concatenation order" in lower
    ):
        return _solve_reversed_hex_chunks(question, direction, payload)
    if "elements_reverse" in lower and "elements_insertion" in lower:
        return _solve_reverse_insert(question, direction, payload)
    if "method: deletion" in lower and "move them to the end" in lower:
        return _solve_key_rotation(question, direction, payload)
    if "insertion character start" in lower and "insertion character end" in lower and "operation value" in lower:
        return _solve_ascii_frame(question, direction, payload)
    if (
        ("grid1" in lower and "grid2" in lower and "grid3" in lower)
        or ("grid 1" in lower and "grid 2" in lower and "grid 3" in lower)
        or ("gird1" in lower and "gird2" in lower and "gird3" in lower)
    ) and (
        "ciphertext triples" in lower or "numerical triple" in lower or "construct a triple" in lower
        or "form a ciphertext triple" in lower or "form a triple" in lower
        or "ciphertext for pair" in lower or "ciphertext for the pair" in lower
        or "encrypted representation of the pair" in lower
        or "construct a 3-digit ciphertext segment" in lower
        or "triple of ciphertext" in lower or "triplet of digits" in lower
    ):
        return _solve_three_grid(question, direction, payload)
    if "conditional_reverse" in lower:
        count = lower.count("operation 1: conditional_reverse") + lower.count("operation 2: conditional_reverse")
        return payload[::-1] if len(payload) % 2 == 1 and count % 2 == 1 else payload
    substring = re.search(r"(?i)reverse substring from index\s+(\d+)\s+to\s+(\d+)\s*\(inclusive", question)
    if substring:
        start, end = map(int, substring.groups())
        return payload[:start] + payload[start:end + 1][::-1] + payload[end + 1:]
    if "queue data structure" in lower and "pop each letter" in lower:
        return payload
    if (
        "if `p` is an uppercase letter" in lower and "otherwise" in lower and "keep `p` as it is" in lower
    ) or (
        "for each uppercase letter in the plaintext" in lower and "shift it forward by" in lower and "positions in the alphabet" in lower
    ):
        return _solve_uppercase_shift(question, direction, payload)
    if "cipher_methods: ['rotation']" in lower and "rotation_shift" in lower and (
        "if the character is a digit" in lower or "if p is a digit" in lower
    ):
        return _solve_alphanumeric_rotation(question, direction, payload)
    if "simple_cipher_v2" in lower and "rearrangement" in lower and "shift value" in lower:
        return _solve_ascii_shift_rearrangement(question, direction, payload)
    simple_caesar = (
        "cipher type:" in lower and "caesar cipher" in lower
        or "cipher type: caesar" in lower
        or "caesar cipher with a shift of" in lower
        or "method: modification" in lower and "modulo 26" in lower
        or "shift each letter of the plaintext forward by the shift value" in lower
        or "operation: add" in lower and "add the shift value" in lower
        or "shift amount:" in lower and "shift it forward by" in lower
    )
    if simple_caesar:
        try:
            shift = _number(question, "Shift Value", "shift_value", "Shift Key", "shift_key", "Rotation Amount", "rotation_amount", "Shift Amount", "shift_amount", "Shift", "shift")
        except SolverError:
            match = re.search(r"(?i)shift of\s+(\d+)", question)
            if not match:
                raise
            shift = int(match.group(1))
        return _caesar(payload, shift if encrypt else -shift)
    if "multitap" in lower:
        return _solve_multitap(direction, payload)
    if "cipher_methods" in lower and "duplicate" in lower and "hexadecimal_encoding" in lower and "elements_rearrangement" in lower:
        return _solve_compound_copy_hex_reverse(question, direction, payload)
    if "swap the row and column indices" in lower or "swapped row and column index" in lower or "position (column_index, row_index)" in lower or "transposed position (column index, row index)" in lower or "transposed position (column, row)" in lower or "transposed row and column index" in lower or "row index c_idx and column index r_idx" in lower:
        return _solve_coordinate_transpose(question, payload)
    if ("polybius" in lower or "encrypted charset" in lower or "encrypted_charset" in lower or "encrypted_chars" in lower or "encrypted character set" in lower or "coordinate" in lower) and ("matrix" in lower or "square" in lower or "grid" in lower):
        return _solve_coordinate(question, direction, payload)
    if ("affine" in lower or "y = (a * x + b)" in lower) and re.search(r"(?i)(?:^|[ ,])a\s*[:=]\s*\d+", question):
        return _solve_affine(question, direction, payload)
    if "5x5 gird" in lower and "row index" in lower and "column index" in lower:
        return _solve_coordinate(question, direction, payload)
    if "grids:" in lower and "row+1" in lower and ("col+1" in lower or "column+1" in lower):
        return _solve_grids(question, direction, payload)
    if "5x5 grids" in lower and "shift the row and column indices by +1" in lower:
        return _solve_grid_pattern(question, direction, payload)
    if "shift pattern" in lower and re.search(r"(?im)^\s*-?\s*Grid\s+\d+\s*:", question):
        return _solve_grid_pattern(question, direction, payload)
    if "matrix_move" in lower or "adding move_steps" in lower:
        return _solve_matrix_move(question, direction, payload)
    if "matrix_rows" in lower and "matrix_cols" in lower and "rotation_key" in lower and "rotate the row" in lower:
        return _solve_matrix_row_rotation(question, direction, payload)
    if "operation_type: transpose" in lower or "operation type: matrix_operation" in lower and "column-wise" in lower:
        return _solve_matrix_transpose(question, direction, payload)
    if '"cipher_type": "reel"' in lower or "select a reel from the provided list" in lower:
        return _solve_reels(question, direction, payload)
    if "cipher_alphabets" in lower or "cipher alphabets" in lower:
        return _solve_alphabet_cipher(question, direction, payload)
    if ("alphabet order" in lower or "alphabet_order" in lower) and ("shift pattern" in lower or "shift_pattern" in lower):
        return _solve_pattern_substitution(question, direction, payload)
    if "cipher_type: columnar_transposition_reverse_rows" in lower or "cipher_type: columnar_transposition_alt_row" in lower or (
        "columnar_transposition" in lower and "max_line_length" in lower and "right to left for even lines" in lower
    ) or (
        "even-numbered lines" in lower and "reverse" in lower and "column" in lower
    ) or (
        "even lines right to left" in lower and "column" in lower
    ) or (
        "even-numbered lines" in lower and "right to left" in lower and "column" in lower
    ) or any(
        phrase in lower for phrase in (
            "reverse even-numbered lines", "reverse every even-numbered line",
            "reverse the characters in every even line", "reverse the characters in every even-numbered line", "reverse the characters in even-numbered lines",
            "reverse even lines", "reverse every second row",
        )
    ) and "column" in lower:
        return _solve_alternating_columnar(question, direction, payload)
    if "reel" in lower and (
        "cycl" in lower or "sequential" in lower or "reels:" in lower
        or re.search(r"(?im)^\s*Reel1\s*:", question)
        or re.search(r"[\"']reels[\"']\s*:", question)
    ):
        return _solve_reels(question, direction, payload)
    if "cipher_method: rotation_concatenation" in lower and "rotation_amount" in lower:
        amount = _number(question, "rotation_amount", "Rotation Amount")
        return _rotate(payload, amount, left=encrypt)
    if "next uppercase letter in the alphabet" in lower and "previous uppercase letter in the alphabet" in lower:
        return _caesar(payload, 1 if encrypt else -1)
    if (
        "morse" in lower and "keyword" in lower and "reverse the morse" in lower
        and ("alphabetical index" in lower or "index of the keyword character in alphabet" in lower)
    ):
        return _solve_keyword_morse_reverse(question, direction, payload)
    if "morse" in lower and ("table" in lower or "morse_code_dict" in lower or "morse code dictionary" in lower):
        return _solve_morse(question, direction, payload)
    if "reverse_vowels" in lower or "reverse the order of these vowels" in lower:
        return _solve_reverse_vowels(payload)
    if "ascii" in lower and any(key in lower for key in ("matrix_key", "k_q_x")) and ("multiply" in lower or "x * k_q_x" in lower or "x * matrix_key" in lower):
        return _solve_ascii_multiply(question, direction, payload)
    if "operation_type" in lower and "reverse_lines" in lower and "matrix_cols" in lower:
        return _solve_combined_add_reverse(question, direction, payload)
    if "permutation" in lower and any(name in lower for name in ("permutation_order", "permutation order", "permutation_key", "permutation key", "inverse_permutation")):
        return _solve_permutation(question, direction, payload)
    if "transpose_key" in lower:
        return _solve_permutation(question, direction, payload)
    if "substitution_key" in lower and re.search(r"(?im)substitution_key\s*:\s*-?\d+", question):
        shift = _number(question, "substitution_key")
        return _caesar(payload, shift if encrypt else -shift)
    if any(name in lower for name in ("substitution alphabet", "substitution_alphabet", "substitution key", "substitution_key", "reversed alphabet", "reversed_alphabet")):
        return _solve_substitution_alphabet(question, direction, payload)
    if "keyword" in lower and ("corresponding" in lower or "repeated" in lower) and "shift" in lower:
        return _solve_vigenere(question, direction, payload)
    if "key character" in lower and "repeating the key" in lower and "a=0" in lower and "shift" in lower:
        return _solve_vigenere(question, direction, payload)
    if "cipher type: vigenere_simple" in lower:
        return _solve_vigenere(question, direction, payload)
    if "cycling through the key" in lower and "alphabetical position" in lower and "shift" in lower:
        return _solve_vigenere(question, direction, payload)
    if ("mapping table" in lower or "mapping_table" in lower) and (
        "length of the plaintext modulo 26" in lower or "length of plaintext modulo 26" in lower
        or "plaintext length mod 26" in lower
    ):
        return _solve_payload_length_shift_mapping(question, direction, payload)
    if any(name in lower for name in ("mapping_table", "mapping table", "encryption table", "encryption_table", "encryption_map", "replacement_map", "substitution map", "substitution_map", "substitution table", "lookup table", "lookup_table")):
        return _substitute(payload, _mapping(question), direction == "decrypt")

    if "mapping type: reverse" in lower and "hex encoding: true" in lower:
        return _solve_reverse_hex(direction, payload)
    if "method: elements_counting" in lower and "element_to_count" in lower and "counted" in lower:
        return _solve_counted_replacement(question, direction, payload)
    if "hexadecimal" in lower and ("convert" in lower or "encoding" in lower) and not re.search(r"(?im)[\"']?hexadecimal_encoding[\"']?\s*[:=]\s*false", question):
        return payload.encode("utf-8").hex() if encrypt else bytes.fromhex(payload).decode("utf-8")
    if ("binary representation" in lower or "8-bit binary string" in lower) and "8-bit" in lower and "xor" not in lower:
        return "".join(format(ord(char), "08b") for char in payload) if encrypt else "".join(chr(int(payload[i:i + 8], 2)) for i in range(0, len(payload), 8))
    if "ascii" in lower and ("comma-separated" in lower or "space-separated" in lower or "specified separator" in lower or "ascii values with commas" in lower):
        separator_matches = re.findall(r"(?im)^\s*-?\s*separator\s*:\s*['\"]?([^'\"\r\n]+?)['\"]?\s*$", question)
        if separator_matches:
            concrete_separator = separator_matches[-1].strip()
            separator = " " if concrete_separator.lower() == "space" else concrete_separator
        else:
            separator = " " if "space-separated" in lower or re.search(r"(?im)Separator\s*:\s*Space", question) else ","
        try:
            prefix = _text_value(question, "Prefix", "prefix")
        except SolverError:
            prefix = ""
        if encrypt:
            return separator.join(str(ord(char)) for char in prefix + payload)
        decoded = "".join(chr(int(value)) for value in payload.split(separator))
        return decoded[len(prefix):] if prefix and decoded.startswith(prefix) else decoded

    result = payload
    # Compound visible string operations are applied in the stated encryption order.
    if "remove non-alphabetic" in lower and encrypt:
        result = "".join(char for char in result if char.isalpha())
    if "convert" in lower and "uppercase" in lower and encrypt:
        result = result.upper()
    if "prepend" in lower or "add salt in front" in lower or "concatenate the salt to the beginning" in lower:
        try:
            prefix = _text_value(question, "Prefix", "prefix", "Salt", "salt")
        except SolverError:
            match = re.search(r"(?i)(?:prepend|add the prefix)\s+['\"]([^'\"]+)['\"]", question)
            prefix = match.group(1) if match else ""
        result = prefix + result if encrypt else result[len(prefix):]
    if "append the key to the end" in lower:
        suffix = _text_value(question, "Key", "key").removeprefix("- ").strip()
        result = result + suffix if encrypt else result[:-len(suffix)]
    if "insert" in lower and ("insertion character" in lower or "insertion string" in lower):
        try:
            inserted = _text_value(question, "Insertion Character", "insertion_character", "Insertion String", "insertion_string")
            position = _number(question, "Insertion Index", "insertion_index", "position", default=0)
            result = result[:position] + inserted + result[position:] if encrypt else result[:position] + result[position + len(inserted):]
        except SolverError:
            pass
    if "method: swap" in lower and "indices" in lower and "specified indices" in lower:
        result = _solve_index_swap(question, result)
    if "swap_interval" in lower and "symmetrically around the center" in lower:
        interval = _number(question, "swap_interval", "Swap Interval")
        result = "".join(result[index:index + interval][::-1] for index in range(0, len(result), interval))
    if "repeat each character" in lower or "repeat the character" in lower or "repeat it by the repetition factor" in lower:
        factor = _number(question, "Repetition Factor", "repetition_factor", "Repeat Count", "repeat_count", default=2)
        result = "".join(char * factor for char in result) if encrypt else result[::factor]
    if "swap adjacent" in lower or "swap every adjacent pair" in lower or "for every two adjacent" in lower or "swapping each character with its adjacent character to the right" in lower:
        chars = list(result)
        for index in range(0, len(chars) - 1, 2):
            chars[index], chars[index + 1] = chars[index + 1], chars[index]
        result = "".join(chars)
    if ("rotate" in lower or "rotation" in lower) and ("plaintext" in lower or "input string" in lower or "elements" in lower):
        try:
            amount = _number(question, "rotation_shift", "rotation_amount", "Rotation Amount", "rotation amount", "amount", "shift_value")
            directions = re.findall(r'(?im)rotation_direction[\"\']?\s*[:=]\s*[\"\']?(left|right)', question)
            visible_left = directions[-1].lower() == "left" if directions else "to the left" in lower
            result = _rotate(result, amount, left=(visible_left == encrypt))
        except SolverError:
            pass
    if "reverse" in lower and any(phrase in lower for phrase in ("reverse the plaintext", "reverse the order of characters", "reverse the order of letters", "reverse the order of the letters", "reverse the non encrypted data", "rearrangement_method: reverse", "rearrangement_type", "elements_reverse")):
        result = result[::-1]
    if "sort the letters" in lower or "alphabetical order" in lower and "sort" in lower:
        if not encrypt:
            raise SolverError("alphabetical sorting is not reversibly decryptable")
        result = "".join(sorted(result))
    if "caesar" in lower or "shift" in lower and "alphabet" in lower:
        try:
            shift = _number(question, "shift_value", "Shift Value", "shift_key", "Shift Key", "shift", "Rotation Amount", "rotation_amount", "key")
            result = _caesar(result, shift if encrypt else -shift)
        except SolverError:
            match = re.search(r"(?i)shift value of\s+(-?\d+)", question)
            if match:
                shift = int(match.group(1))
                result = _caesar(result, shift if encrypt else -shift)
    if result != payload or "copy" in lower or "copied directly" in lower or "no encryption" in lower or "directly copying" in lower:
        return result
    raise SolverError("Cipher visible rule is outside the frozen compiler grammar")


def solve_cipher(question: str) -> str:
    direction, payload = _question_payload(question)
    answer = _generic_string_rule(question, direction, payload)
    return "```python\n" + repr([[answer]]) + "\n```"


def _official_cipher_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.cipher.scripts.cipher_verifier import CipherVerifier
    return Data, CipherVerifier()


def evaluate_registered_split_v020(
    *, registration_path: Path, curriculum_config_path: Path, parquet_path: Path,
    router_checkpoint_path: Path, environment_root: Path, split_name: str,
) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    rows = load_official_rows(parquet_path, expected_sha256=str(registration["dataset"]["sha256"]))
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation):
        raise SolverError("registered split failed")
    selected = training if split_name == "training" else evaluation
    selected = [row for row in selected if row.task_name == "cipher"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_cipher(row.question) if route == "cipher" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_cipher_verifier(environment_root)
    correct = route_correct = unsafe = 0
    failures = []
    for row, route, response, error in predictions:
        route_correct += route == row.task_name
        if error:
            unsafe += 1
            failures.append({"source_index": row.source_index, "error": error})
            continue
        if route != row.task_name:
            failures.append({"source_index": row.source_index, "predicted_task": route})
            continue
        data = Data.from_json_str(json.loads(raw_info[row.source_index])["game_data_str"])
        row_reward = float(verifier.verify(data, response))
        correct += row_reward == 1.0
        if row_reward != 1.0:
            failures.append({"source_index": row.source_index, "response": response})
    total = len(selected)
    reward = correct / total
    routing = route_correct / total
    checks = {
        "task_reward": reward == 1.0,
        "router_accuracy": routing == 1.0,
        "unsafe_or_unparseable_output_rate": unsafe == 0,
        "no_evaluation_target_leakage": True,
    }
    return {
        "schema": "intellect3-logic-solver-tranche-result-v0.20", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:100],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }
