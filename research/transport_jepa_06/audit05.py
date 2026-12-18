"""Compare a full TJ05 JSON (or gzipped JSON) to all published binary evidence."""

import base64
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

OLD = Path(__file__).resolve().parent.parent / "transport_jepa_05"


def audit(path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    doc = json.loads(raw)
    ref = json.loads((OLD / "compact_receipt.json").read_text())
    masks = gzip.decompress(
        base64.b64decode((OLD / "final_dev_masks.bin.gz.b64").read_bytes())
    )
    assert (
        hashlib.sha256(masks).hexdigest()
        == "ac180458fc409a85760a88d2b5aec2b7fe7d3e462a52622cab9d7592f3e7f77a"
    )
    scores = {}
    hashes = {}
    finals = bytearray()
    for r in doc["rows"]:
        k = r["seed"], r["arm"], r["step"]
        assert k not in scores
        hashes[k] = r["model_sha256"]
        scores[k] = []
        for panel in ("cal", "dev"):
            bits = bytes.fromhex(r[panel]["binary"])
            assert len(bits) == 64
            count = sum(b.bit_count() for b in bits)
            assert count == 512 * r[panel]["accuracy"]
            scores[k].append(count)
        if k[1] == "Z":
            assert all(d["aux_grad"] == 0 for d in r["diag"])
    assert len(scores) == 360
    diffs = []
    for seed, expected in zip(ref["seeds"], ref["counts"], strict=True):
        keys = [(seed, a, step) for a in ref["arms"] for step in ref["steps"]]
        for k, counts in zip(keys, expected, strict=True):
            if scores[k] != counts:
                diffs.append([k, scores[k], counts])
            if k[1] == "Z":
                assert hashes[k] == hashes[seed, "A", k[2]]
            if k[2] == 300:
                row = next(
                    r for r in doc["rows"] if (r["seed"], r["arm"], r["step"]) == k
                )
                finals.extend(bytes.fromhex(row["dev"]["binary"]))
    summary = {}
    for a in ref["arms"]:
        hits = [
            [k for k in ref["steps"] if scores[s, a, k][0] >= 256] for s in ref["seeds"]
        ]
        summary[a] = {
            "acc": [
                statistics.mean(scores[s, a, k][1] for s in ref["seeds"]) / 512
                for k in ref["steps"]
            ],
            "grid": [min(h or [300]) for h in hits],
            "events": list(map(bool, hits)),
        }
    cal = doc["muon_calibration"]
    assert len(cal["rows"]) == 40 and all(
        x["adam_shadow_maxerr"] == 0 for x in cal["rows"]
    )
    assert statistics.median(x["ratio"] for x in cal["rows"]) == cal["median_ratio"]
    primary = [scores[s, "B", 300][1] - scores[s, "F", 300][1] for s in ref["seeds"]]
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "sha256": digest,
        "original_bytes": digest == ref["verification"]["full_local_receipt_sha256"],
        "python": doc["python"],
        "torch": doc["torch"],
        "mismatched_count_pairs": diffs,
        "matched_pairs": 360 - len(diffs),
        "self_hash_matches": 36,
        "final_bit_errors": sum(
            (a ^ b).bit_count() for a, b in zip(finals, masks, strict=True)
        ),
        "summary_match": summary == ref["summary"],
        "primary_match": primary == ref["primary_counts"],
        "calibration_match": all(cal[k] == v for k, v in ref["calibration"].items()),
    }


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]))
    print(json.dumps(result, indent=2))
    sys.exit(
        int(
            bool(
                result["mismatched_count_pairs"]
                or result["final_bit_errors"]
                or not all(
                    result[k]
                    for k in ("summary_match", "primary_match", "calibration_match")
                )
            )
        )
    )
