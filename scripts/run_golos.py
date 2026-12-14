"""One local, append-only log for both training processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from recipe import recipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = recipe(args.config)
    root = Path(cfg["mono"]["experiment"]).parent
    root.mkdir(exist_ok=True, parents=True)
    name = Path(cfg["mono"]["experiment"]).name
    log = root / (name + "_pipeline.log")
    print(log.resolve(), flush=True)
    started = time.monotonic()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    with log.open("a", encoding="utf8") as f:
        print(time.ctime(), json.dumps(cfg), file=f, flush=True)
        for stage in ("mono", "tri"):
            command = [sys.executable, f"scripts/train_{stage}.py", args.config]
            if stage == "mono":
                command.extend(["--end", "lm"])
            if args.resume:
                command.append("--resume")
            print(time.ctime(), command, file=f, flush=True)
            result = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT)
            print(time.ctime(), stage, result.returncode, time.monotonic() - started, file=f, flush=True)
            result.check_returncode()


if __name__ == "__main__":
    main()
