"""CPU team sizing, affinity, DLL trust boundaries and fallback without real Windows DLLs."""
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import sysconfig
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from pcbthermal import cpu_policy as policy


def check_profiles():
    def check(topology, teams, **limits):
        with patch.object(policy, '_topology', return_value=topology), patch.dict(os.environ, limits, clear=True):
            result = policy.cpu_profile()
            assert json.loads(json.dumps(result, allow_nan=False)) == result
            assert dict(os.environ) == limits
        assert tuple(result[key] for key in ('threads', 'native_threads', 'raster_threads')) == teams, result
        assert result['threads'] <= result['available'] <= result['logical']
        return result

    for logical, cores, teams in [(2, 1, (1, 0, 1)), (4, 2, (2, 0, 2)), (8, 4, (4, 4, 4)),
                                  (12, 6, (6, 4, 4)), (16, 8, (8, 8, 8)), (64, 32, (8, 8, 8))]:
        check((logical, logical, cores, cores), teams)
    big = (32, 32, 16, 16)
    for key in policy._LIMITS:
        assert check(big, (3, 0, 2), **{key: '3'})['reason'] == key
    check(big, (5, 4, 4), OMP_NUM_THREADS='5,2', OMP_THREAD_LIMIT='6', PCB_THERMAL_CPU_THREADS='12')
    check(big, (1, 0, 1), MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='8')
    check(big, (8, 8, 8), PCB_THERMAL_CPU_THREADS='auto', OMP_NUM_THREADS='0', MKL_NUM_THREADS='-1')
    check((16, 4, 8, 2), (2, 0, 2))
    check((16, 4, 8, 4), (4, 4, 4))
    assert check((None, None, None, None), (1, 0, 1))['physical'] is None
    check((16, 16, None, None), (1, 0, 1))
    check((16, None, 8, None), (1, 0, 1))
    print('CPU profiles, nested OpenMP teams and explicit limits passed')


def check_windows_masks():
    # Simulate eight physical cores with two logical threads each. CPU 0
    # and CPU 1 share a core. The process may run on just one of them.
    kernel = Mock()
    masks = [3 << (2*i) for i in range(8)]
    process_mask = 0x5555

    def affinity(handle, process, system):
        process._obj.value = process_mask
        system._obj.value = 0xffff
        return 1

    def topology(entries, length):
        if entries is None:
            length._obj.value = (len(masks)+1)*32  # x64 API record length
            return 0
        for record, mask in zip(entries, masks):
            record.mask = mask
        entries[-1].relation = 3  # processor package
        entries[-1].mask = 0xffff
        return 1

    kernel.GetProcessAffinityMask.side_effect = affinity
    kernel.GetLogicalProcessorInformation.side_effect = topology
    with (patch.object(ct, 'WinDLL', return_value=kernel, create=True),
          patch.object(policy, '_windows_api', policy._windows_api.__wrapped__),
          patch.object(policy, 'sys', SimpleNamespace(platform='win32')),
          patch.object(os, 'cpu_count', return_value=16), patch.dict(os.environ, clear=True),
          patch.dict(sys.modules, {'psutil': None})):
        assert policy.cpu_profile()['native_threads'] == 8
        process_mask = 0x00ff
        p = policy.cpu_profile()
        assert (p['physical'], p['available'], p['available_physical'], p['native_threads']) == (8, 8, 4, 4)
        process_mask = 0x000f
        assert policy.cpu_profile()['native_threads'] == 0
        masks[1] = masks[0]  # Malformed topology must not increase the team.
        assert policy.cpu_profile()['threads'] == 1
        kernel.GetProcessAffinityMask.side_effect = OSError
        assert policy.cpu_profile()['threads'] == 1
        optional = SimpleNamespace(Error=RuntimeError, cpu_count=lambda logical: 8,
                                   Process=lambda: SimpleNamespace(cpu_affinity=lambda: list(range(16))))
        with patch.dict(sys.modules, {'psutil': optional}):
            assert policy.cpu_profile()['native_threads'] == 8
    print('Simulated Windows x64 process masks, SMT and optional psutil passed')


def rejects(error, fn, *args):
    try:
        fn(*args)
    except error:
        return
    raise AssertionError(f'{fn} unexpectedly accepted {args}')


def check_native():
    import engine
    import numpy as np
    from scipy import sparse
    from adaptive import native_amg
    from pcbthermal import native_raster

    dll = Mock()
    win = SimpleNamespace(platform='win32', frozen=False)
    with (TemporaryDirectory() as folder, patch.object(policy, 'sys', win), patch.object(engine, 'sys', win),
          patch.object(native_amg, 'sys', win), patch.object(native_raster, 'sys', win),
          patch.object(sysconfig, 'get_platform', return_value='win-amd64'),
          patch.object(policy, '_topology', return_value=(16, 16, 8, 8)),
          patch.object(ct, 'CDLL', return_value=dll) as loader,
          patch.dict(os.environ, clear=True)):
        base = Path(folder).resolve()
        root, bundled = base/'local', base/'amgcl'
        for parent in (root, bundled):
            parent.mkdir()
            for name in ('amg_cpu.dll', 'raster_cpu.dll'):
                (parent/name).touch()
        for path in (None, 'relative', '//host/share', str(base/'missing'), str(base/'local'/'..'/'amgcl')):
            if path:
                os.environ['PCB_THERMAL_AMGCL_ROOT'] = path
            os.environ['PCB_THERMAL_NATIVE_64BIT'] = '1'
            assert native_raster.desktop_kernels() is None
            rejects(OSError, native_amg._load_library)
        os.environ['PCB_THERMAL_AMGCL_ROOT'] = str(root)
        os.environ['PCB_THERMAL_NATIVE_64BIT'] = '0'
        rejects(OSError, native_amg._load_library)
        os.environ['PCB_THERMAL_NATIVE_64BIT'] = '1'
        rejects(OSError, policy.native_library_path, '../amg_cpu.dll')
        with patch.object(sysconfig, 'get_platform', return_value='win-arm64'):
            rejects(OSError, native_amg._load_library)
        loader.assert_not_called()
        assert native_amg._load_library() is dll
        raster = native_raster.desktop_kernels()
        assert raster.threads == 8
        assert loader.call_args_list == [call(str(root/name), winmode=0x1100)
                                         for name in ('amg_cpu.dll', 'raster_cpu.dll')]
        win.frozen = True
        rejects(OSError, native_amg._load_library)
        win._MEIPASS = str(base)
        assert policy.native_library_path('amg_cpu.dll') == bundled/'amg_cpu.dll'
        # Simulate a resolved symlink or junction escape, including on Windows
        # workers without the privilege to create symbolic links.
        for frozen, approved in ((False, root), (True, base)):
            win.frozen = frozen
            with patch.object(Path, 'resolve', side_effect=[approved, base/'outside'/'amg_cpu.dll']):
                rejects(OSError, native_amg._load_library)
        print('Source and frozen DLL directory checks passed')

        matrix = sparse.eye(4, format='csr')
        factor = native_amg.FixedAMG(matrix, engine._native_cpu_stats({}))
        try:
            assert dll.create.call_args.args[-1] == 8
            os.environ['PCB_THERMAL_CPU_THREADS'] = '4'
            assert engine._native_cpu_stats({})['threads'] == 4
            rejects(ValueError, factor.solve, matrix, np.zeros(4), None)
            dll.solve.assert_not_called()
            assert raster._choose(0) == 4
            os.environ['OMP_THREAD_LIMIT'] = '2'
            stats = engine._native_cpu_stats({})
            assert stats['threads'] == 0 and stats['fallback'] == 'cpu_thread_limit'
            assert raster._choose(0) == 2
            rejects(ValueError, native_amg.FixedAMG, matrix, dict(threads=4, setups=0))
            rejects(ValueError, native_amg.solve_diagonal, sparse.eye(100000, format='csr'),
                    np.zeros(100000), None, 4)
            dll.solve_diagonal.assert_not_called()
        finally:
            factor.close()
        # The memory guard remains a second, independent limit.
        assert native_raster.thread_budget(4, 100, 100+(2 << 20)) == 2
        rejects(MemoryError, native_raster.thread_budget, 1, 101, 100)
        print('Native thread budget reduction and memory guard checks passed')


if __name__ == '__main__':
    print('Host CPU policy', json.dumps(policy.cpu_profile(), sort_keys=True))
    check_profiles()
    check_windows_masks()
    check_native()
