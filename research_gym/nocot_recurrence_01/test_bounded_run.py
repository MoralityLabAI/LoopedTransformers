"""Resource guards must include descendants that outlive their group leader."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from . import bounded_run


@pytest.mark.parametrize("option", ["--seconds", "--rss-gib", "--address-space-gib"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-1"])
def test_invalid_numeric_limit_never_launches(option, value, monkeypatch):
    def forbidden_launch(*_args, **_kwargs):
        pytest.fail("an invalid limit launched a worker")

    monkeypatch.setattr(bounded_run.subprocess, "Popen", forbidden_launch)
    with pytest.raises(SystemExit) as error:
        bounded_run.main([f"{option}={value}", "--", sys.executable, "-c", "pass"])
    assert error.value.code == 2


@pytest.mark.parametrize("value", ["1e300", "1e-100", str(2**63 / 1024**3)])
def test_memory_limit_must_fit_platform_bytes(value, monkeypatch):
    monkeypatch.setattr(bounded_run.subprocess, "Popen", lambda *_a, **_k: pytest.fail("launched"))
    with pytest.raises(SystemExit) as error:
        bounded_run.main(["--address-space-gib", value, "--", sys.executable, "-c", "pass"])
    assert error.value.code == 2


def test_aggregate_rss_binds_process_group_and_session(tmp_path):
    def stat(pid, group, session, pages, state="S"):
        fields = [state, "1", str(group), str(session), *(["0"] * 17), str(pages)]
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(f"{pid} (worker ) with spaces) " + " ".join(fields))

    stat(101, 101, 101, 17)
    stat(102, 101, 101, 23)
    stat(103, 555, 555, 999)
    stat(104, 101, 999, 999)
    stat(105, 101, 101, 999, "Z")
    usage = bounded_run.process_group_usage(101, tmp_path)
    assert usage.live_pids == (101, 102)
    assert usage.rss_bytes == 40 * os.sysconf("SC_PAGE_SIZE")


def _run_worker(script, *limits, timeout=12):
    return subprocess.run(
        [sys.executable, "-m", "research_gym.nocot_recurrence_01.bounded_run",
         *limits, "--", sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=timeout,
    )


def _live(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state not in {"Z", "X"}
    except FileNotFoundError:
        return False


def _assert_stopped_or_cleanup(pid):
    deadline = time.monotonic() + 1
    while _live(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    alive = _live(pid)
    if alive:
        os.kill(pid, signal.SIGKILL)
    assert not alive, "the wrapper left an owned descendant alive"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc accounting")
def test_rss_guard_terminates_large_child_that_ignores_term(tmp_path):
    pid_path = tmp_path / "child.json"
    child = (
        "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "data=bytearray(64*1024**2); data[::4096]=b'x'*(len(data)//4096); time.sleep(30)"
    )
    script = (
        "import json,os,pathlib,subprocess,sys,time; "
        f"child=subprocess.Popen([sys.executable,'-c',{child!r}]); "
        f"pathlib.Path({str(pid_path)!r}).write_text(json.dumps({{'child':child.pid,'leader':os.getpid()}})); "
        "time.sleep(30)"
    )
    result = _run_worker(script, "--seconds", "8", "--rss-gib", "0.04", "--address-space-gib", "0.25")
    pids = json.loads(pid_path.read_text())
    _assert_stopped_or_cleanup(pids["child"])
    _assert_stopped_or_cleanup(pids["leader"])
    assert result.returncode == 124
    assert "rss_limit" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc accounting")
def test_wall_guard_keeps_tracking_children_after_leader_exits(tmp_path):
    pid_path = tmp_path / "child.pid"
    script = (
        "import pathlib,subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        f"pathlib.Path({str(pid_path)!r}).write_text(str(child.pid))"
    )
    result = _run_worker(script, "--seconds", "0.5", "--rss-gib", "0.25", "--address-space-gib", "0.25")
    _assert_stopped_or_cleanup(int(pid_path.read_text()))
    assert result.returncode == 124
    assert "wall_time_limit" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS integration")
def test_address_space_cap_reaches_the_worker_and_preserves_exit_code():
    script = "import sys\ntry:\n data=bytearray(128*1024**2)\nexcept MemoryError:\n sys.exit(42)\nsys.exit(0)"
    result = _run_worker(script, "--seconds", "5", "--rss-gib", "0.25", "--address-space-gib", "0.0625")
    assert result.returncode == 42, result.stderr
