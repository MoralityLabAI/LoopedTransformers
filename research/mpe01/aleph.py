"""Optional tokenizer-offset bridge and sparse auxiliary loss for a causal LM."""

from collections import defaultdict
from hashlib import sha256
import math

import torch

from .geometry import centered_cka


def bind_sites(row, annotation, rendered, prompt_start, offsets):
    """Bind one rendered, untruncated user message to its last overlapping tokens.

    Offsets are character offsets from the tokenizer over the complete rendered
    example. Call this before packing, then shift the positions by the pack offset.
    Special tokens may have an empty span.
    """
    keys = ("id", "root", "family_id", "split")
    if any(row[k] != annotation[k] for k in keys) or row["split"] != "train":
        raise ValueError("row/annotation custody mismatch")
    message = row["messages"][annotation["message_index"]]
    prompt = message["content"]
    if (
        annotation["authority"] != "observable" or message["role"] != "user"
        or annotation["prompt_sha256"] != sha256(prompt.encode()).hexdigest()
        or prompt_start < 0 or rendered[prompt_start:prompt_start + len(prompt)] != prompt
    ):
        raise ValueError("annotation must bind to the recorded observable prompt")
    used = set()
    bound = []
    for site in annotation["sites"]:
        left, right = site["span"]
        features = site["coordinates"]
        if not 0 <= left < right <= len(prompt) or not features or not all(map(math.isfinite, features)):
            raise ValueError("invalid concept span or coordinate")
        start, stop = prompt_start + left, prompt_start + right
        covering = [i for i, (a, b) in enumerate(offsets) if a < b and a < stop and b > start]
        if (
            not covering or offsets[covering[0]][0] > start or offsets[covering[-1]][1] < stop
            or any(offsets[i][0] < prompt_start or offsets[i][1] > prompt_start + len(prompt) for i in covering)
            or covering[-1] in used
        ):
            raise ValueError("concept span is truncated, crosses the prompt boundary or shares a token")
        position = covering[-1]
        used.add(position)
        bound.append((position, (row["family_id"], annotation["operation"]), tuple(features)))
    return bound


def sparse_auxiliary(hidden, annotations):
    """Compute 1 - CKA per task/operation over annotated positions only.

    hidden is a single selected layer/loop [batch, tokens, width]. Each entry
    in annotations is the list of bound sites for that batch row.
    """
    if len(annotations) != len(hidden):
        raise ValueError("annotation batch does not match hidden states")
    groups = defaultdict(list)
    for batch, sites in enumerate(annotations):
        for position, family_operation, coordinates in sites:
            if not 0 <= position < hidden.shape[1]:
                raise ValueError("annotation position outside sequence")
            groups[family_operation].append((batch, position, coordinates))
    losses = []
    for entries in groups.values():
        if len(entries) < 3:
            continue
        batches, positions, rows = zip(*entries)
        target = torch.tensor(rows, dtype=torch.float32, device=hidden.device)
        if (target.max(0).values != target.min(0).values).any():
            losses.append(1 - centered_cka(hidden[batches, positions], target))
    return torch.stack(losses).mean() if losses else hidden.reshape(-1)[0] * 0
