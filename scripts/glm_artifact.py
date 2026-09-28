"""Stdlib-only checkpoint provenance shared by isolated framework environments."""

import hashlib
import json
from pathlib import Path


def checkpoint_identity(directory):
    directory = Path(directory)
    ready = directory / "READY.json"
    if ready.is_file():
        data = json.loads(ready.read_text())
        return {
            "repo": data["repo"],
            "revision": data["revision"],
            "index_sha256": hashlib.sha256(
                (directory / "model.safetensors.index.json").read_bytes()
            ).hexdigest(),
        }
    files = sorted(directory.glob("*.safetensors"))
    # Local trained-prefix diagnostics are larger than 1 GiB. Still avoid
    # re-hashing a full hundreds-of-GB checkpoint in each GPU worker.
    if sum(f.stat().st_size for f in files) > 4 * 1024**3:
        raise ValueError("Large checkpoints require the revision-pinned CPU preparation READY.json")
    hashes = {}
    for path in files:
        with path.open("rb") as handle:
            hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"file_sha256": hashes}
