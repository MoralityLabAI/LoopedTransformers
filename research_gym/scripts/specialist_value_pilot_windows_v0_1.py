"""Windows handle-width repair only; frozen pilot implementation remains unchanged."""
import ctypes
from ctypes import wintypes
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research_gym.scripts import specialist_value_pilot_v0_1 as pilot

class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb",wintypes.DWORD),("faults",wintypes.DWORD)] + [
        (name,ctypes.c_size_t) for name in
        ("peak","working_set","qpp","qp","qnp","qn","page","peakpage")]

def resident_memory():
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    psapi=ctypes.WinDLL("psapi",use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.GetCurrentProcess.argtypes=[]
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(MemoryCounters),wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
    info=MemoryCounters()
    info.cb=ctypes.sizeof(info)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(info),info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    if info.working_set<=0:
        raise RuntimeError("Invalid RAM measurement")
    return int(info.working_set)

if __name__=="__main__":
    pilot.rss=resident_memory
    pilot.main()
