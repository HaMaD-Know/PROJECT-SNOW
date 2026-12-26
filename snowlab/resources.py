"""CPU / GPU / RAM / storage detection using only the standard library + optional CuPy."""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess

from .config import DATA, ROOT


def _ram_bytes() -> tuple[int, int]:
    """(total, available); zeros when the platform gives no answer."""
    if os.name == "nt":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return int(m.ullTotalPhys), int(m.ullAvailPhys)
        return 0, 0
    try:
        info = {}
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                k, v = line.split(":")
                info[k] = int(v.split()[0]) * 1024
        return info["MemTotal"], info.get("MemAvailable", info["MemFree"])
    except (OSError, KeyError, ValueError):
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), 0
        except (ValueError, OSError, AttributeError):
            return 0, 0


def process_rss_bytes() -> int:
    """Resident memory of this process (0 when unknown)."""
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        fn = k.K32GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        return int(c.WorkingSetSize) if fn(k.GetCurrentProcess(), ctypes.byref(c), c.cb) else 0
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return 0


def _gpus() -> list[dict]:
    """NVIDIA GPUs as reported by the driver (no Python GPU package required)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=8, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        name, _, mem = line.rpartition(",")
        try:
            gpus.append({"name": name.strip(), "memory_mb": int(float(mem))})
        except ValueError:
            gpus.append({"name": line.strip(), "memory_mb": None})
    return gpus


def cupy_usable() -> tuple[bool, str]:
    try:
        import cupy  # type: ignore
    except Exception as exc:  # any import-time failure means "not usable"
        return False, f"CuPy not importable ({type(exc).__name__}); the CPU path is used"
    try:
        n = cupy.cuda.runtime.getDeviceCount()
        if n < 1:
            return False, "CuPy installed but no CUDA device found"
        if float(cupy.arange(4.0).sum()) != 6.0:
            return False, "CuPy self-test returned a wrong answer"
        return True, f"CuPy with {n} CUDA device(s)"
    except Exception as exc:
        return False, f"CuPy installed but unusable: {exc}"


def detect() -> dict:
    total, avail = _ram_bytes()
    disk = shutil.disk_usage(DATA if DATA.exists() else ROOT)
    ok, why = cupy_usable()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": os.cpu_count() or 1,
        "ram_total_mb": total // 2**20,
        "ram_available_mb": avail // 2**20,
        "disk_free_mb": disk.free // 2**20,
        "gpus": _gpus(),
        "gpu_compute": ok,
        "gpu_note": why,
    }
