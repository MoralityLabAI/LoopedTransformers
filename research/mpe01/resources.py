"""Apply the experiment's OS-enforced 6 GiB memory ceiling before importing Torch."""

import os
import sys


CAP = 6 * 1024**3
_job = None


def _windows_api():
    import ctypes as c
    from ctypes import wintypes as w

    class Basic(c.Structure):
        _fields_ = [
            ("per_process_time", c.c_int64), ("per_job_time", c.c_int64),
            ("flags", w.DWORD), ("minimum_ws", c.c_size_t), ("maximum_ws", c.c_size_t),
            ("active_processes", w.DWORD), ("affinity", c.c_size_t),
            ("priority", w.DWORD), ("scheduling", w.DWORD),
        ]

    class Extended(c.Structure):
        _fields_ = [
            ("basic", Basic), ("io", c.c_uint64 * 6),
            ("process_limit", c.c_size_t), ("job_limit", c.c_size_t),
            ("peak_process", c.c_size_t), ("peak_job", c.c_size_t),
        ]

    k = c.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.argtypes, k.CreateJobObjectW.restype = [c.c_void_p, w.LPCWSTR], w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.QueryInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p]
    k.GetCurrentProcess.restype = w.HANDLE
    return c, k, Extended


def enforce():
    global _job
    if os.name == "nt":
        if _job is not None:
            return
        c, k, extended = _windows_api()
        handle = k.CreateJobObjectW(None, None)
        limit = extended()
        limit.basic.flags = 0x200 | 0x2000  # JOB_MEMORY, KILL_ON_JOB_CLOSE
        limit.job_limit = CAP
        if not handle or not k.SetInformationJobObject(handle, 9, c.byref(limit), c.sizeof(limit)):
            raise c.WinError(c.get_last_error())
        if not k.AssignProcessToJobObject(handle, k.GetCurrentProcess()):
            raise c.WinError(c.get_last_error())
        _job = handle
    elif sys.platform == "linux":
        import resource

        _, current_hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = CAP if current_hard == resource.RLIM_INFINITY else min(CAP, current_hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    else:
        raise RuntimeError("A hard memory ceiling is available on Windows and Linux")


def measurements():
    if os.name == "nt":
        from ctypes import wintypes as w

        c, k, extended = _windows_api()
        info = extended()
        if _job is None or not k.QueryInformationJobObject(_job, 9, c.byref(info), c.sizeof(info), None):
            raise c.WinError(c.get_last_error())

        class Memory(c.Structure):
            _fields_ = [("size", w.DWORD), ("faults", w.DWORD), ("peak_working", c.c_size_t),
                        ("working", c.c_size_t), ("other", c.c_size_t * 6)]

        data = Memory()
        data.size = c.sizeof(data)
        k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, c.c_void_p, w.DWORD]
        if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), c.byref(data), data.size):
            raise c.WinError(c.get_last_error())
        return {"cap_mode": "windows_job_commit", "cap_bytes": info.job_limit,
                "peak_job_commit_bytes": info.peak_job, "peak_rss_bytes": data.peak_working}
    import resource

    return {"cap_mode": "linux_address_space", "cap_bytes": resource.getrlimit(resource.RLIMIT_AS)[1],
            "peak_rss_bytes": 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
