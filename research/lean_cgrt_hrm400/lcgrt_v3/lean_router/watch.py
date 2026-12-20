"""Native Linux host for a bounded Lean process. Only execute trusted jobs in a trusted Lake project."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path


def recover(lines, jobs):
    # Only complete, sequential receipts are reusable after a worker exit.
    parsed = []
    for i, line in enumerate(lines):
        record = json.loads(line)
        if i >= len(jobs) or jobs[i]["key"] != record["key"]:
            raise ValueError("Wrong job order")
        parsed.append(record)
    return parsed


def timeout_row(key, elapsed):
    return {
        "key": key,
        "context_ns": int(elapsed * 1e9),
        "results": [],
        "lean": None,
        "reduced": False,
        "error": "timeout",
        "kind": "watchdog",
    }


def run(jobs, output, lake, seconds=600, runner=None):
    if seconds < 1:
        raise ValueError("Positive timeout required")
    script = runner or Path(__file__).with_name("Batch.lean")
    task_lines = jobs.read_bytes().splitlines()
    cases = [json.loads(x) for x in task_lines]
    if len({j["key"] for j in cases}) != len(cases):
        raise ValueError("Duplicate case")
    with tempfile.TemporaryDirectory() as temp, output.open("x", encoding="utf8", newline="\n") as log:
        idx = 0
        while idx < len(cases):
            inp = Path(temp) / f"cases{idx}.jsonl"
            out = Path(temp) / f"log{idx}.jsonl"
            inp.write_bytes(b"\n".join(task_lines[idx:]) + b"\n")
            cmd = [str(lake), "env", "lean", "--run", str(script), str(inp), str(out)]
            start = time.monotonic()
            proc = subprocess.Popen(cmd, start_new_session=True)
            try:
                pos = 0
                while True:
                    code = proc.poll()
                    if out.exists():
                        with out.open("rb") as f:
                            f.seek(pos)
                            for line in f:
                                if not line.endswith(b"\n"):
                                    break
                                record = recover([line], cases[idx : idx + 1])[0]
                                print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
                                pos += len(line)
                                idx += 1
                                start = time.monotonic()
                    if code is not None:
                        if code or idx != len(cases):
                            raise RuntimeError(f"Lean exited {code} at {idx}")
                        break
                    elapsed = time.monotonic() - start
                    if elapsed >= seconds:
                        if idx == len(cases):
                            raise TimeoutError("Lean shutdown")
                        if not out.exists():
                            raise TimeoutError("Lean initialization")
                        print(json.dumps(timeout_row(cases[idx]["key"], elapsed)), file=log, flush=True)
                        idx += 1
                        break
                    time.sleep(0.4)
            finally:
                # The child group was created exclusively for this invocation.
                if proc.poll() is None:
                    import os
                    import signal

                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lake", type=Path, default=Path.home() / ".elan/bin/lake")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--runner", type=Path)
    run(**vars(parser.parse_args()))
