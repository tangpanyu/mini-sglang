"""Freeze the read-only SGLang source and its installed dependency closure.

Run with the local SGLang Python after its same-weight baseline passes. This
copies into Mini's artifacts directory; it never edits the SGLang checkout.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import shutil
import subprocess
from collections import deque
from pathlib import Path

import tomllib
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError("Use a new snapshot directory; existing evidence is immutable")
    config = tomllib.loads((source / "python/pyproject.toml").read_text())
    pending = deque(Requirement(x) for x in config["project"]["dependencies"])
    selected, versions = {}, {}
    while pending:
        requirement = pending.popleft()
        if requirement.marker and not requirement.marker.evaluate():
            continue
        name, extras = canonicalize_name(requirement.name), set(requirement.extras)
        if name in selected and extras <= selected[name]:
            continue
        selected.setdefault(name, set()).update(extras)
        installed = metadata.distribution(name)
        if installed.read_text("direct_url.json"):
            raise ValueError(f"Resolve non-index dependency provenance explicitly: {name}")
        versions[name] = installed.version
        for value in installed.requires or []:
            dependency = Requirement(value)
            if not dependency.marker or any(
                dependency.marker.evaluate({"extra": extra}) for extra in {"", *selected[name]}
            ):
                # The parent context already evaluated this marker; evaluating
                # its extra again for the child would silently lose cu13 extras.
                dependency.marker = None
                pending.append(dependency)
    output.mkdir(parents=True)
    shutil.copytree(
        source / "python/sglang",
        output / "sglang",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so"),
    )
    (output / "requirements.lock").write_text(
        "".join(f"{name}=={version}\n" for name, version in sorted(versions.items()))
    )
    patch = subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--binary"])
    (output / "source.patch").write_bytes(patch)
    digest = hashlib.sha256()
    for path in sorted((output / "sglang").rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(output)).encode())
            digest.update(path.read_bytes())
    report = {
        "source": str(source),
        "commit": subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "tree_sha256": digest.hexdigest(),
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
        "dependency_count": len(versions),
        "requirements_sha256": hashlib.sha256(
            (output / "requirements.lock").read_bytes()
        ).hexdigest(),
        "scope": "Independent SGLang oracle only; not a Mini runtime dependency",
        "cloud_validation": "NOT_RUN",
    }
    (output / "PROVENANCE.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
