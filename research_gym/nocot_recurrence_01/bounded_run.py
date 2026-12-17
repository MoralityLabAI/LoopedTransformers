"""Bound wall time, per-process address space and aggregate owned-group RSS."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time


GIB = 1024**3
POLL_SECONDS = 0.1
TERMINATE_GRACE_SECONDS = 5.0


def positive_finite(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("limit must be finite and positive")
    return number


def _memory_bytes(parser, name, gib):
    if gib > sys.maxsize / GIB:
        parser.error(f"{name} must represent 1..{sys.maxsize} bytes")
    cap = int(gib * GIB)
    if not 1 <= cap <= sys.maxsize:
        parser.error(f"{name} must represent 1..{sys.maxsize} bytes")
    return cap


@dataclass(frozen=True)
class GroupUsage:
    rss_bytes: int
    live_pids: tuple[int, ...]


def process_group_usage(pgid, proc_root=Path("/proc")):
    """Sum RSS once per process in the owned process group and session.

    A single /proc/PID/stat read binds group membership to the RSS sample.
    Summing process RSS charges shared resident pages in each process that maps
    them. Children that keep the inherited group remain visible after the
    original leader exits. Zombies have no live workload to terminate.
    """
    page_size = os.sysconf("SC_PAGE_SIZE")
    rss, live = 0, []
    for entry in proc_root.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            # comm may contain spaces and closing parentheses; later fields do not.
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            state, group, session, resident_pages = fields[0], int(fields[2]), int(fields[3]), int(fields[21])
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
            # Processes can disappear while /proc is being scanned.
            continue
        if group != pgid or session != pgid or state in {"Z", "X"}:
            continue
        live.append(int(entry.name))
        rss += max(0, resident_pages) * page_size
    return GroupUsage(rss, tuple(sorted(live)))


def _signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def terminate_owned_group(process, *, grace_seconds):
    """Escalate based on surviving group members, including an exited leader."""
    pgid = process.pid
    if pgid == os.getpgrp():
        raise RuntimeError("refusing to signal the supervisor's process group")
    if process_group_usage(pgid).live_pids:
        _signal_group(pgid, signal.SIGTERM)
        deadline = time.monotonic() + grace_seconds
        while process_group_usage(pgid).live_pids and time.monotonic() < deadline:
            process.poll()
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        if process_group_usage(pgid).live_pids:
            _signal_group(pgid, signal.SIGKILL)
    # Reap the owned leader. A kernel-blocked process can retain pending SIGKILL;
    # the supervisor itself must still leave within a bounded interval.
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        _signal_group(pgid, signal.SIGKILL)
        print("owned worker still has pending SIGKILL", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=positive_finite, default=600.0)
    parser.add_argument("--address-space-gib", type=positive_finite, default=8.0)
    parser.add_argument("--rss-gib", type=positive_finite, default=4.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required")
    as_cap = _memory_bytes(parser, "address-space-gib", args.address_space_gib)
    rss_cap = _memory_bytes(parser, "rss-gib", args.rss_gib)
    if not Path("/proc/self/stat").is_file():
        parser.error("Linux /proc is required for aggregate process-group RSS accounting")

    def limits():
        _, inherited_hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = as_cap if inherited_hard == resource.RLIM_INFINITY else min(as_cap, inherited_hard)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    started = time.monotonic()
    process = subprocess.Popen(command, preexec_fn=limits, start_new_session=True)
    deadline = started + args.seconds
    reason = None
    try:
        while True:
            returncode = process.poll()
            usage = process_group_usage(process.pid)
            if time.monotonic() >= deadline:
                reason = "wall_time_limit"
                break
            if returncode is not None and not usage.live_pids:
                return returncode
            if usage.rss_bytes > rss_cap:
                reason = "rss_limit"
                break
            time.sleep(min(POLL_SECONDS, max(0.0, deadline - time.monotonic())))
    finally:
        # The termination grace cannot extend the registered wall-time deadline.
        grace = min(TERMINATE_GRACE_SECONDS, max(0.0, deadline - time.monotonic()))
        terminate_owned_group(process, grace_seconds=grace)
    print(f"owned worker stopped: {reason}", file=sys.stderr)
    return 124


if __name__ == "__main__":
    raise SystemExit(main())
