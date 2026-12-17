"""All registered comparisons, with separate validation shams and sealed readouts."""
from __future__ import annotations

import numpy as np

from .capsules import cairn_request, checkpoint, make_capsule
from .fixtures import digest
from .learning import resume, states
from .transport import apply, calibrate, decode, encode, fit, retrieval


def migration(source, target, anchor, test, spec, rng):
    sa, ta = states(source, anchor), states(target, anchor)
    sx, tx = states(source, test), states(target, test)
    pairs, rows = [], []
    for method in spec["methods"]:
        for i in (1, 2):
            for j in (1, 2):
                codec = fit(sa[i], ta[j], method, spec)
                mapped = apply(codec, sx[i])
                pairs.append((mapped, tx[j]))
                rows.append(dict(method=method, source_loop=i, target_loop=j, **retrieval(mapped, tx[j])))
    for row, correction in zip(rows, calibrate(pairs, spec["permutations"], rng)):
        row.update(correction)
    return rows


def causal(source, target, anchor, test, spec, rng):
    source_a = states(source, anchor)[1]
    target_a = states(target, anchor)[2]
    h = states(source, test)[1]
    receiver = states(target, test)
    # Each row's donor is i and recipient is (i+1) mod n.
    recipients = np.roll(np.arange(len(h)), -1)
    recipient_h = receiver[2][recipients]
    baseline = target(test.x).detach().argmax(1).numpy()[recipients]
    codec = fit(source_a, target_a, "pca", spec)
    wire = encode(codec, h)
    shuffled = fit(source_a, target_a[rng.permutation(len(target_a))], "pca", spec)
    rotation = fit(source_a, target_a, "rotation", spec, rng)
    alternatives = dict(pca=decode(codec, wire), scaled=apply(fit(source_a, target_a, "scaled", spec), h),
                        shuffled=apply(shuffled, h), rotation=apply(rotation, h),
                        donor_self=receiver[2], self_swap=recipient_h)
    predictions = {k: resume(target, v, 2) for k, v in alternatives.items()}
    predictions["untouched"] = baseline
    if not np.array_equal(predictions["self_swap"], baseline):
        raise ValueError("identity self-swap changed recipient predictions")
    y = test.y.numpy()
    discord = y != y[recipients]
    if not discord.any():
        raise ValueError("causal fixture has no discordant oracle pairs")
    rows = [dict(control=k, n=int(discord.sum()), donor_exact=float(np.mean(v[discord] == y[discord])),
                 recipient_exact=float(np.mean(v[discord] == y[recipients][discord])),
                 mean_displacement=float(np.linalg.norm(alternatives[k]-recipient_h, axis=1).mean())
                 if k in alternatives else 0.)
            for k, v in predictions.items()]
    raw = dict(recipient=recipients.tolist(), oracle=y.tolist(), discord=discord.tolist(),
               predictions={k: v.tolist() for k, v in predictions.items()})
    return rows, raw, codec, wire


def export_route(store, source, target, test, codec, wire, raw, context, provenance):
    y, p = raw["oracle"], raw["predictions"]["pca"]
    domain = dict(**context, split="retrieval", ordered_roots=[w.root for w in test.worlds],
                  ordered_problems_sha256=digest([w.problem for w in test.worlds]))
    receipt = dict(oracle=y, prediction=p, correct=[a == b for a, b in zip(p, y)])
    cid = make_capsule(store, codec=codec, wire=wire, domain=domain, provenance=provenance, receipt=receipt,
                       source=checkpoint(store, source), target=checkpoint(store, target))
    return cid, cairn_request(cid, domain)
