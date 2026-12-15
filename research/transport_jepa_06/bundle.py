"""Small reproducible ZIP from the committed study and necessary siblings."""

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "research/transport_jepa_06"
INDEX = STUDY + "/SHA256SUMS"
SIBLINGS = [
    "AGENTS.md",
    "research/transport_jepa_02/pilot.py",
    "research/transport_jepa_05/pilot.py",
    "research/transport_jepa_05/compact_receipt.json",
    "research/transport_jepa_05/final_dev_masks.bin.gz.b64",
    "research/transport_jepa_05/REPORT.md",
    "research/transport_jepa_05/PROTOCOL.md",
    "research_gym/scripts/evalmath_fsi_gate.py",
]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(name):
    path = (ROOT / name).resolve()
    assert path.is_relative_to(ROOT) and path.is_file()
    raw = path.read_bytes()
    return raw if path.suffix in (".png", ".gz") else raw.replace(b"\r\n", b"\n")


def refresh():
    files = subprocess.check_output(
        ["git", "ls-files", "--", STUDY], cwd=ROOT, text=True
    ).splitlines()
    assert STUDY + "/REPORT.md" in files
    names = sorted(set(files + SIBLINGS) - {INDEX})
    content = "".join(f"{digest(read(k))}  {k}\n" for k in names)
    (ROOT / INDEX).write_bytes(content.encode())


def checked():
    files = {}
    for line in read(INDEX).decode().splitlines():
        expected, name = line.split("  ", 1)
        assert name not in files and name != INDEX
        assert name.startswith(STUDY + "/") or name in SIBLINGS
        assert digest(read(name)) == expected, name
        files[name] = expected
    files[INDEX] = digest(read(INDEX))
    return files


def archive(target, files):
    with zipfile.ZipFile(target, "w") as z:
        for name in sorted(files):
            meta = zipfile.ZipInfo(name, date_time=(2026, 12, 15, 0, 0, 0))
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            z.writestr(meta, read(name), compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert z.namelist() == sorted(files)
        for name, expected in files.items():
            assert digest(z.read(name)) == expected
    print(target.name, digest(target.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Maintainers only. Reindex the tracked study files.",
    )
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    if args.refresh:
        refresh()
    files = checked()
    print(len(files), "files including manifest verified")
    if args.zip:
        archive(args.zip, files)
