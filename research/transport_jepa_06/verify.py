"""Offline standard-library integrity and end-to-end arithmetic checks."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import analyse as a
from diagnostics import compute
from interaction import STARTS, summary
from replays import compare
from replication import check, replication, transfer


def verify(folder, mixer_only=False):
    def get(name):
        return json.loads((folder / name).read_bytes())

    assert compare(folder) == get("replays.json")
    data = a.read(folder / "mixer.jsonl.gz")
    assert compute(data) == get("diagnostics.json")
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        result = a.mixer(data, scratch, False)
        expected = get("summary.json")
        assert result == expected
        assert get("selection.json") == {k: expected[k] for k in ("screen", "selected")}
        for file in ["screen.csv", "primary.csv", "preflight.json"]:
            assert (scratch / file).read_bytes().replace(b"\r\n", b"\n") == (
                folder / file
            ).read_bytes().replace(b"\r\n", b"\n")
        cases = (scratch / "cases.jsonl").read_bytes()
        assert gzip.decompress((folder / "cases.jsonl.gz").read_bytes()) == cases
        fsi = get("fsi_result.json")
        assert fsi["outcomes_sha256"] == hashlib.sha256(cases).hexdigest()
        assert (
            fsi["n_clusters"] == 60
            and fsi["n_cases"] == 30720
            and fsi["verdict"] != "confirmed"
        )
        gate = get("gate.json")
        assert (
            gate["statistical_gate"] == "BLOCKED"
            and gate["confirmation_authorized"] is False
        )
        assert abs(gate["mean_pilot_effect"] - result["primary"]["C2"]["gain"]) < 1e-12
        assert get("exit.json") == {"fsi": 2, "preflight": 2}
        for doc in data.values():
            arm = doc["arm"]
            assert doc["refreshes"] == {"E": 300, "P": 15}.get(arm[0], 0)
            assert doc["shadow_bytes"] == (67584 if arm[0] in "EP" else 0)
            for r in doc["rows"]:
                if arm.startswith("E"):
                    assert all(
                        abs(z["rms"] / z["adam"] - 1) < 2e-5 for z in r["matrices"]
                    )
                if "correct" in r["dev"]:
                    norms = [
                        r["dev"][k + "_norm"]
                        for k in ("native", "correct", "wrong", "wrong2", "independent")
                    ]
                    assert max(norms) - min(norms) < 1e-4 and r["dev"]["zero_norm"] == 0
        for seeds, arms in [(range(601, 613), a.SCREEN), (range(613, 661), a.PRIMARY)]:
            check({k: v for k, v in data.items() if k[0] in seeds}, arms, seeds, 0, 300)
        selected = result["selected"]
        total = len(data)
        config = json.loads(Path("transfer.json").read_text())
        if not mixer_only:
            partial = a.read(folder / "interrupted.jsonl.gz")
            assert set(partial) == {
                (729, "Cl2"),
                (730, "Cl2"),
                (731, "B1"),
                (732, "C1"),
            }
            assert all(
                doc["rows"][-1]["step"] in range(100, 600, 100)
                for doc in partial.values()
            )
        if mixer_only:
            config = []
        for group in [None, *config]:
            key = "replicate" if group is None else str(group["width"])
            path = folder / (key + ".jsonl.gz")
            if key == "648" and not path.exists():
                print("Optional 648 tier absent")
                continue
            docs = a.read(path)
            obj, records = (
                replication(docs, selected)
                if group is None
                else transfer(docs, selected, group)
            )
            assert obj == get(key + ".json")
            a.export_csv(scratch / (key + ".csv"), records)
            assert (scratch / (key + ".csv")).read_text() == (
                folder / (key + ".csv")
            ).read_text()
            total += len(docs)
        if not mixer_only:
            for width in STARTS:
                key = f"interaction-{width}"
                path = folder / (key + ".jsonl.gz")
                if not path.exists():
                    print(f"Optional {key} absent")
                    continue
                docs = a.read(path)
                obj, records = summary(docs, width)
                assert obj == get(key + ".json")
                a.export_csv(scratch / (key + ".csv"), records)
                assert (scratch / (key + ".csv")).read_text() == (
                    folder / (key + ".csv")
                ).read_text()
                total += len(docs)
    print(f"Validated {total} TJ06 fits and two complete TJ05 replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("evidence"))
    parser.add_argument("--mixer-only", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.mixer_only)
