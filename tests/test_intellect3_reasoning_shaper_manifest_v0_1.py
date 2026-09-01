import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_manifest_hashes_match_local_inputs() -> None:
    manifest_path = (
        ROOT / "data" / "manifests" / "intellect3_reasoning_shaper_v0_1.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for sealed in manifest["sealed_inputs"].values():
        if not sealed.get("current_match_required", True):
            continue
        path = ROOT / sealed["path"]
        payload = path.read_bytes()
        assert len(payload) == sealed["bytes"], sealed["path"]
        assert hashlib.sha256(payload).hexdigest() == sealed["sha256"], sealed["path"]
