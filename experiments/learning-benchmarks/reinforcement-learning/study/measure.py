"""Time one Python stage and append its command and source revision to a run log."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.arguments:
        parser.error("supply the script or -m module to measure")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )
    started = time.perf_counter()
    result = subprocess.run([sys.executable, *args.arguments])
    record = dict(
        arguments=args.arguments,
        revision=revision,
        dirty_at_start=dirty,
        python=sys.version.split()[0],
        seconds=time.perf_counter() - started,
        returncode=result.returncode,
    )
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a") as f:
        print(json.dumps(record), file=f)
    sys.exit(result.returncode)
