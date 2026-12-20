"""Serial GPU scheduling with resumable retries, atomic manifests and log files."""

import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path


def run(config):
    name = config["name"]
    base = Path("artifacts/physical")
    base.mkdir(exist_ok=True, parents=True)
    lock = Path("artifacts/exports/gpu.lock")
    lock.parent.mkdir(exist_ok=True, parents=True)
    args = [sys.executable, "physical/train.py", name]
    for key, value in config.items():
        if key == "name" or value is None or value is False:
            continue
        args.append("--" + key)
        if value is not True:
            args.append(str(value))
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        with (base / (name + ".log")).open("a") as stream:
            for attempt in range(3):
                status = subprocess.run(
                    args, check=False, stdout=stream, stderr=subprocess.STDOUT
                )
                if status.returncode == 0:
                    break
                if attempt == 2:
                    status.check_returncode()
                time.sleep(4)
    print((base / name / "manifest.json").read_text(), flush=True)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        cfg = json.loads(Path(path).read_text())
        for item in cfg if isinstance(cfg, list) else [cfg]:
            run(item)
