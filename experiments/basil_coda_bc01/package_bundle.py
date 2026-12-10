"""Create a deterministic BC01 source/receipt archive and verify its hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

EXCLUDED = {"bc01_replay.zip", "BUNDLE_MANIFEST.json", "BUNDLE_SHA256.txt"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    root = args.root.resolve()
    paths = sorted(q for q in root.rglob("*") if q.is_file()
                   and q.name not in EXCLUDED and q.suffix != ".pyc"
                   and "__pycache__" not in q.parts and ".pytest_cache" not in q.parts)
    assert all(q.name != "model.safetensors" for q in paths), "Model weights must remain outside the bundle"
    manifest = {"schema": "basil-coda-bc01-bundle/v1",
                "evidence": "development_only_single_checkpoint",
                "model_weights_included": False,
                "files": {str(q.relative_to(root)): digest(q.read_bytes()) for q in paths}}
    manifest_path = root / "BUNDLE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    archive = root / "bc01_replay.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for q in sorted(paths + [manifest_path]):
            name = "basil_coda_bc01/" + str(q.relative_to(root))
            info = zipfile.ZipInfo(name, date_time=(2026,12,10,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, q.read_bytes())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name, expected in manifest["files"].items():
            assert digest(z.read("basil_coda_bc01/"+name)) == expected, name
    archive_hash = digest(archive.read_bytes())
    (root / "BUNDLE_SHA256.txt").write_text(archive_hash + "  bc01_replay.zip\n")
    print(json.dumps({"archive":str(archive), "bytes":archive.stat().st_size,
                      "sha256":archive_hash, "files_verified":len(manifest["files"])}))


if __name__ == "__main__":
    main()
