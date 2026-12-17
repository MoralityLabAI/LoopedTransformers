"""Launch one CPU worker under a Windows Job Object before it executes."""

import argparse
import ctypes as c
from ctypes import wintypes as w
import json
import os
from pathlib import Path
import subprocess
import time


LIMIT = 6 * 1024**3
THREADS = 2
SMOKE_SECONDS = 25
FIT_SECONDS = 30 * 60


class BasicLimit(c.Structure):
    _fields_ = [
        ("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", w.DWORD),
        ("min_ws", c.c_size_t), ("max_ws", c.c_size_t), ("processes", w.DWORD),
        ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD),
    ]


class ExtendedLimit(c.Structure):
    _fields_ = [
        ("basic", BasicLimit), ("io", c.c_uint64 * 6),
        ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
        ("peak_process_memory", c.c_size_t), ("peak_job_memory", c.c_size_t),
    ]


class MemoryCounters(c.Structure):
    _fields_ = [("size", w.DWORD), ("faults", w.DWORD), ("peak_rss", c.c_size_t),
                ("rss", c.c_size_t), ("other_counters", c.c_size_t * 6)]


def windows_api():
    api = c.WinDLL("kernel32", use_last_error=True)
    for name, result, args in (
        ("CreateJobObjectW", w.HANDLE, [c.c_void_p, w.LPCWSTR]),
        ("SetInformationJobObject", w.BOOL, [w.HANDLE, w.INT, c.c_void_p, w.DWORD]),
        ("QueryInformationJobObject", w.BOOL, [w.HANDLE, w.INT, c.c_void_p, w.DWORD, c.c_void_p]),
        ("AssignProcessToJobObject", w.BOOL, [w.HANDLE, w.HANDLE]),
        ("GetProcessAffinityMask", w.BOOL, [w.HANDLE, c.POINTER(c.c_size_t), c.POINTER(c.c_size_t)]),
        ("SetProcessWorkingSetSizeEx", w.BOOL, [w.HANDLE, c.c_size_t, c.c_size_t, w.DWORD]),
        ("GetProcessWorkingSetSizeEx", w.BOOL, [w.HANDLE, c.POINTER(c.c_size_t),
                                               c.POINTER(c.c_size_t), c.POINTER(w.DWORD)]),
        ("ResumeThread", w.DWORD, [w.HANDLE]),
        ("K32GetProcessMemoryInfo", w.BOOL, [w.HANDLE, c.c_void_p, w.DWORD]),
    ):
        function = getattr(api, name)
        function.restype = result
        function.argtypes = args
    return api


def check(result):
    if not result:
        raise c.WinError(c.get_last_error())


def supervised(command, log, seconds, receipt):
    if os.name != "nt" or c.sizeof(c.c_size_t) != 8:
        raise RuntimeError("A 64-bit Windows Job Object supervisor is required")
    import _winapi as win
    import msvcrt

    api = windows_api()
    job = api.CreateJobObjectW(None, None)
    check(job)
    process = thread = None
    started = time.perf_counter()
    try:
        available, system = c.c_size_t(), c.c_size_t()
        check(api.GetProcessAffinityMask(win.GetCurrentProcess(), c.byref(available), c.byref(system)))
        cpus = [i for i in range(64) if available.value & (1 << i)][:THREADS]
        if len(cpus) != THREADS:
            raise RuntimeError("Two logical CPUs are required")
        limits = ExtendedLimit()
        # ACTIVE_PROCESS, AFFINITY, JOB_MEMORY, KILL_ON_JOB_CLOSE.
        limits.basic.flags = 0x8 | 0x10 | 0x200 | 0x2000
        limits.basic.processes = 1
        limits.basic.affinity = sum(1 << i for i in cpus)
        limits.job_memory = LIMIT
        check(api.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)))

        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = str(THREADS)
        with open(log, "wb") as output, open(os.devnull, "rb") as null:
            output_handle = msvcrt.get_osfhandle(output.fileno())
            input_handle = msvcrt.get_osfhandle(null.fileno())
            startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESTDHANDLES,
                                             hStdInput=input_handle, hStdOutput=output_handle,
                                             hStdError=output_handle)
            startup.lpAttributeList = {"handle_list": [input_handle, output_handle]}
            os.set_handle_inheritable(input_handle, True)
            os.set_handle_inheritable(output_handle, True)
            process, thread, _, _ = win.CreateProcess(
                command[0], subprocess.list2cmdline(command), None, None, True,
                0x4 | subprocess.CREATE_NO_WINDOW, env, None, startup,
            )
        check(api.AssignProcessToJobObject(job, process))
        # One active process makes its hard working-set limit a tree RSS limit.
        # Leave 1 MiB below the boundary for page-level accounting granularity.
        resident_limit = LIMIT - 1024**2
        check(api.SetProcessWorkingSetSizeEx(process, 1024**2, resident_limit, 0x6))
        minimum, maximum, flags = c.c_size_t(), c.c_size_t(), w.DWORD()
        check(api.GetProcessWorkingSetSizeEx(process, c.byref(minimum), c.byref(maximum), c.byref(flags)))
        check(api.QueryInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits), None))
        actual, system = c.c_size_t(), c.c_size_t()
        check(api.GetProcessAffinityMask(process, c.byref(actual), c.byref(system)))
        if (maximum.value != resident_limit or not flags.value & 4 or limits.job_memory != LIMIT
                or limits.basic.processes != 1 or actual.value != sum(1 << i for i in cpus)):
            raise RuntimeError("Resource limits could not be verified before launch")
        receipt.update(commit_limit_bytes=LIMIT, working_set_limit_bytes=maximum.value,
                       hard_working_set_flags=flags.value, process_limit=1, affinity_cpus=cpus)
        if api.ResumeThread(thread) != 1:
            raise RuntimeError("Expected exactly one suspended worker thread")
        receipt["worker_started"] = True
        remaining_ms = max(0, int((seconds - (time.perf_counter() - started)) * 1000))
        wait = win.WaitForSingleObject(process, remaining_ms)
        receipt["timed_out"] = wait == win.WAIT_TIMEOUT
        if receipt["timed_out"]:
            win.TerminateProcess(process, 124)
            win.WaitForSingleObject(process, 5000)
        elif wait != 0:
            raise RuntimeError(f"Unexpected wait status {wait}")
        receipt["exit_code"] = win.GetExitCodeProcess(process)
        counters = MemoryCounters(size=c.sizeof(MemoryCounters))
        check(api.K32GetProcessMemoryInfo(process, c.byref(counters), c.sizeof(counters)))
        check(api.QueryInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits), None))
        receipt.update(peak_working_set_bytes=counters.peak_rss,
                       peak_job_commit_bytes=limits.peak_job_memory)
        if counters.peak_rss > LIMIT or limits.peak_job_memory > LIMIT:
            raise RuntimeError("Resource accounting exceeded the 6 GiB envelope")
    finally:
        if process is not None:
            if win.GetExitCodeProcess(process) == 259:
                win.TerminateProcess(process, 125)
            win.CloseHandle(process)
        if thread is not None:
            win.CloseHandle(thread)
        win.CloseHandle(job)
        receipt["wall_seconds"] = time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "fit"), required=True)
    parser.add_argument("--max-seconds", type=int, help="Lower the phase cap after time already spent")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not Path(command[0]).is_file():
        parser.error("specify an absolute worker executable after --")
    seconds = SMOKE_SECONDS if args.phase == "smoke" else FIT_SECONDS
    if args.max_seconds is not None:
        if not 0 < args.max_seconds <= seconds:
            parser.error("--max-seconds must be within the phase cap")
        seconds = args.max_seconds
    receipt = {"phase": args.phase, "timeout_seconds": seconds, "compute_threads": THREADS,
               "worker_started": False, "supervisor": "Windows Job Object"}
    try:
        supervised(command, args.log, seconds, receipt)
    except (OSError, RuntimeError) as exc:
        receipt["supervisor_error"] = str(exc)
    finally:
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 125 if "supervisor_error" in receipt else receipt["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
