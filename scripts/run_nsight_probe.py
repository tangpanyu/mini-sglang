"""Reserve the shared cloud budget before building/running the Nsight image."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    ledger_path = root / "artifacts/glm/modal-budget.json"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = (
        json.loads(ledger_path.read_text())
        if ledger_path.exists()
        else {"limit_usd": 30, "reserved_usd": 0, "runs": []}
    )
    if ledger["runs"] and "finished" not in ledger["runs"][-1]:
        raise RuntimeError("Finish or reconcile the current cloud task before starting another")
    if ledger["reserved_usd"] + 2 > min(28, ledger["limit_usd"] - 2):
        raise RuntimeError("Budget guard: Nsight probe needs a $2 reservation plus the $2 margin")
    entry = {"stage": "nsight-probe", "reservation_usd": 2, "started": time.time()}
    ledger["runs"].append(entry)
    ledger["reserved_usd"] += 2
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    environment = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        environment.pop(key, None)
    try:
        subprocess.run(
            [sys.executable, "-m", "modal", "run", "scripts/modal_nsight.py"],
            cwd=root,
            env=environment,
            check=True,
            timeout=1800,
        )
    except Exception as error:
        ledger = json.loads(ledger_path.read_text())
        ledger["runs"][-1].update(error=f"{type(error).__name__}: {error}", finished=time.time())
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
