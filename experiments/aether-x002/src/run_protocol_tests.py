# Gate runner: executes the protocol suite and writes results/protocol-tests.json.
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> int:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=900,
    )
    wall = time.perf_counter() - t0
    out = proc.stdout + proc.stderr
    # unittest -v writes progress to stderr; count ok/FAIL/ERROR lines.
    lines = [ln.strip() for ln in out.splitlines()]
    oks = [ln for ln in lines if ln.endswith("ok")]
    fails = [ln for ln in lines if "FAIL" in ln or "ERROR" in ln]
    tests = [ln.split(" ")[0] for ln in oks]
    record = {
        "gate": "G0-communication-integrity",
        "command": "py -3 -m unittest discover -s tests -v",
        "returncode": proc.returncode,
        "wall_seconds": round(wall, 3),
        "n_ok": len(oks),
        "n_fail": len(fails),
        "passed": proc.returncode == 0 and len(fails) == 0,
        "tests_passed": tests,
        "failures": fails,
        "tail": lines[-15:],
    }
    dest = ROOT / "results" / "protocol-tests.json"
    dest.write_text(json.dumps(record, indent=1))
    print(json.dumps({k: record[k] for k in ("gate", "returncode", "n_ok", "n_fail", "passed")}, indent=1))
    print(f"wrote {dest}")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
