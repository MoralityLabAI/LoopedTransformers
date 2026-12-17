"""Fixed Inkling-2-Mini contextual-digit readout helper (v2).

Resolves the tokenizer bug discovered in `collect_readouts.py` on
`thinkingmachines/Inkling-2-Mini` (HF revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`):
  - Digits '0'..'9' are single tokens 15..24, and leading spaces are NEVER merged
    with digits (' ' is always token 220).
  - Consequently `prompt + " " + d` appends TWO tokens (`[220, 15+d]`), failing
    single-token contextual digit validation.
  - This v2 module fixes contextual digit extraction for BOTH Inkling's native
    zero-CoT chat format (`chat0`, recommended) and trailing-space raw prompts
    (`raw_spaced`), preserving exact prefix identity and 10 unique single-token IDs.

Original `collect_readouts.py` is left untouched to preserve SHA256SUMS base provenance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from gym import ALPHABET, require
from gym_2step_mod10 import chat0_wrap

INKLING_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
INKLING_TOKENIZER_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"


def format_prompt_prefix(prompt: str, format_mode: str = "chat0") -> str:
    """Format a prompt prefix so appending each digit '0'..'9' adds exactly 1 token."""
    if format_mode == "chat0":
        return chat0_wrap(prompt)
    if format_mode == "raw_spaced":
        return prompt if prompt.endswith(" ") else (prompt + " ")
    if format_mode == "raw_exact":
        return prompt
    raise ValueError(f"unknown format_mode: {format_mode}")


def contextual_digit_ids_v2(tokenizer, prompt: str, format_mode: str = "chat0") -> tuple[list[int], list[int], str]:
    """Return `(prefix_ids, digit_ids[0..9], formatted_prefix)` with strict single-token check."""
    prefix = format_prompt_prefix(prompt, format_mode=format_mode)
    ids = list(tokenizer.encode(prefix, add_special_tokens=False))
    digits = []
    for d in ALPHABET:
        full = list(tokenizer.encode(prefix + d, add_special_tokens=False))
        require(
            full[:-1] == ids and len(full) == len(ids) + 1,
            f"non-single-token contextual digit {d!r} under format_mode={format_mode!r}",
        )
        digits.append(int(full[-1]))
    require(len(set(digits)) == 10, "digit token collision")
    return ids, digits, prefix


def verify_tokenizer_parity(
    prompt: str,
    model_id: str = INKLING_MODEL_ID,
    revision: str = INKLING_TOKENIZER_REVISION,
) -> dict:
    """Audit original bug vs fixed v2 behavior directly against pinned Inkling-2-Mini tokenizer."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    # Reproduce the exact original bug safely without crashing
    orig_ids = list(tok.encode(prompt, add_special_tokens=False))
    orig_full_0 = list(tok.encode(prompt + " 0", add_special_tokens=False))
    orig_bug_reproduced = len(orig_full_0) != len(orig_ids) + 1

    chat0_ids, chat0_digits, _ = contextual_digit_ids_v2(tok, prompt, "chat0")
    raw_ids, raw_digits, _ = contextual_digit_ids_v2(tok, prompt, "raw_spaced")
    return {
        "model_id": model_id,
        "tokenizer_revision": revision,
        "original_prompt_plus_space_digit_token_delta": len(orig_full_0) - len(orig_ids),
        "original_bug_reproduced": orig_bug_reproduced,
        "original_added_tokens_for_digit_0": orig_full_0[len(orig_ids) :],
        "v2_chat0_prefix_len": len(chat0_ids),
        "v2_chat0_digit_ids": chat0_digits,
        "v2_raw_spaced_prefix_len": len(raw_ids),
        "v2_raw_spaced_digit_ids": raw_digits,
        "digit_ids_identical_across_modes": chat0_digits == raw_digits,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-tokenizer", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if args.verify_tokenizer:
        sample = (
            "Start with digit 3. Follow these two steps in order.\n"
            "Step 1: add 4, keeping only the units digit.\n"
            "Step 2: add 7, keeping only the units digit.\n"
            "Keep the intermediate result after step 1 in mind; do not write it. "
            "After step 2, give only the final digit.\nFinal digit:"
        )
        rep = verify_tokenizer_parity(sample)
        text = json.dumps(rep, indent=2, sort_keys=True) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8", newline="\n")
        print(text, end="")


if __name__ == "__main__":
    main()
