"""Read the launcher and solver working sets without importing the solver."""
import sys


def working_set_bytes(pid):
    if not pid:
        return None
    try:
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [('size', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                    (key, ctypes.c_size_t) for key in (
                        'peak', 'current', 'quota_peak_paged', 'quota_paged',
                        'quota_peak_nonpaged', 'quota_nonpaged', 'pagefile', 'peak_pagefile')]

            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            read = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
            read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
            read.restype = wintypes.BOOL
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            try:
                counters = Counters()
                counters.size = ctypes.sizeof(counters)
                if read(handle, ctypes.byref(counters), counters.size):
                    return dict(current=counters.current, peak=counters.peak)
            finally:
                kernel.CloseHandle(handle)
        elif sys.platform.startswith('linux'):
            with open(f'/proc/{pid}/status', encoding='utf8') as stream:
                values = dict(line.strip().split(':', 1) for line in stream if ':' in line)
            return {key: int(values[field].split()[0]) * 1024
                    for key, field in [('current', 'VmRSS'), ('peak', 'VmHWM')]}
    except (OSError, ValueError, KeyError):
        pass
    return None
