"""Launch only the installed circuit simulator. Nothing in a project selects a program."""
import os
from pathlib import Path
import subprocess
import sys
import time


def executable():
    if getattr(sys, 'frozen', False):
        path = Path(sys._MEIPASS) / 'ngspice' / 'ngspice_con.exe'
    elif os.environ.get('PCB_THERMAL_NGSPICE'):
        path = Path(os.environ['PCB_THERMAL_NGSPICE'])
    else:
        path = Path('/usr/bin/ngspice') if os.name != 'nt' else Path(sys.prefix) / 'Library/bin/ngspice_con.exe'
    if not path.is_absolute() or not path.is_file():
        raise ValueError('未找到 ngspice。请使用内置 ngspice 的新版完整包，源码版可在启动前设置 PCB_THERMAL_NGSPICE 绝对路径。')
    if os.name == 'nt' and not (Path(os.environ['SystemRoot']) / 'System32/vcomp140.dll').is_file():
        raise ValueError('请先安装 Microsoft Visual C++ 2015–2022 x64 运行库，再运行 ngspice')
    return str(path.resolve())


def _windows_job(process):
    """Terminate the simulator even when the desktop cancels by killing the worker."""
    import ctypes as c
    from ctypes import wintypes as w
    api = c.WinDLL('kernel32', use_last_error=True)
    class Basic(c.Structure):
        _fields_ = [('process_time', c.c_int64), ('job_time', c.c_int64), ('flags', w.DWORD),
                    ('min_ws', c.c_size_t), ('max_ws', c.c_size_t), ('active', w.DWORD),
                    ('affinity', c.c_size_t), ('priority', w.DWORD), ('schedule', w.DWORD)]
    class Extended(c.Structure):
        _fields_ = [('basic', Basic), ('io', c.c_uint64 * 6), ('process_memory', c.c_size_t),
                    ('job_memory', c.c_size_t), ('peak_process', c.c_size_t), ('peak_job', c.c_size_t)]
    api.CreateJobObjectW.argtypes = [c.c_void_p, w.LPCWSTR]
    api.CreateJobObjectW.restype = w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
    api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    api.CloseHandle.argtypes = [w.HANDLE]
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x2000 | 0x100  # KILL_ON_JOB_CLOSE | PROCESS_MEMORY
    limits.process_memory = 768 * 1024**2
    if not (api.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
            and api.AssignProcessToJobObject(job, int(process._handle))):
        err = c.get_last_error()
        api.CloseHandle(job)
        if process.poll() is None:
            raise c.WinError(err)
        return None
    return lambda: api.CloseHandle(job)


def run_spice(args, cwd, timeout):
    # Use relative, fixed filenames even when the user's temporary directory
    # contains non-ASCII characters. The caller has written our own spinit.
    if list(args) != ['-n', '-b', '-r', 'trace.raw', 'circuit.cir']:
        raise ValueError('ngspice 启动参数异常')
    program = executable()
    cwd = Path(cwd).resolve()
    env = {k: os.environ[k] for k in ('SystemRoot', 'WINDIR', 'LANG') if k in os.environ}
    env.update(HOME=str(cwd), USERPROFILE=str(cwd), TMP=str(cwd), TEMP=str(cwd), TMPDIR=str(cwd),
               SPICE_SCRIPTS='.', OMP_NUM_THREADS='1', LC_ALL='C', PATH=os.defpath)
    if os.name == 'nt':
        env['PATH'] = str(Path(env['SystemRoot']) / 'System32')
    log, raw = cwd / 'spice.log', cwd / 'trace.raw'
    deadline = time.monotonic() + min(timeout, 120)
    with log.open('wb') as stream:
        try:
            proc = subprocess.Popen([program, *args], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except OSError as exc:
            raise ValueError('无法启动 ngspice，请检查运行库和安装完整性') from exc
        close = None
        try:
            if os.name == 'nt':
                close = _windows_job(proc)
            while True:
                status = proc.poll()
                if log.stat().st_size > 1024**2 or (raw.exists() and raw.stat().st_size > 64*1024**2):
                    raise ValueError('ngspice 输出超过上限，请缩短时长或增大步长')
                if status is not None:
                    return status
                if time.monotonic() > deadline:
                    raise ValueError('ngspice 超时，请检查元件参数、仿真时长和步长')
                time.sleep(.025)
        finally:
            if close:
                close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
