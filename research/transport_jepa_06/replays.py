"""Audit original compact TJ05 evidence and compare two complete CPU replays."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

from analyse import write
from audit05 import audit


def canonical(path):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    for row in obj["rows"]:
        del row["fit_seconds"], row["train_seconds"]
    for arm in obj["summary"]["arms"].values():
        del arm["training_seconds"]
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def compare(folder):
    reports = []
    for n in (1, 2):
        path = folder / f"tj05-{n}.json.gz"
        report = audit(path)
        assert report["matched_pairs"] == 360
        assert report["final_bit_errors"] == 0
        assert (
            report["summary_match"]
            and report["calibration_match"]
            and report["primary_match"]
        )
        report["without_timing"] = canonical(path)
        reports.append(report)
    assert reports[0]["without_timing"] == reports[1]["without_timing"]
    return reports


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if len(sys.argv) == 4:
        out.mkdir(exist_ok=True, parents=True)
        for n, path in enumerate(sys.argv[2:], 1):
            (out / f"tj05-{n}.json.gz").write_bytes(
                gzip.compress(Path(path).read_bytes(), mtime=0)
            )
        write(out / "replays.json", compare(out))
    else:
        assert compare(out) == json.loads((out / "replays.json").read_text())
    print("TJ05 replay checks passed")
