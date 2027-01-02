"""Portable CUDA/NVML selection and failure tests. No native DLLs are loaded."""
from contextlib import contextmanager, ExitStack
import ctypes as ct
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import progress
from electrical import cudss_backend as gpu, transient_backend as policy

MIB = gpu.MIB


def verify_vram_stats(stats):
    """Validate hardware runs, retaining the historical fixed limits for old logs."""
    reserve = stats.get('reserve_mib', 3072)
    budget = stats.get('budget_mib', 2048)
    if any(key in stats for key in ('reserve_mib', 'budget_mib', 'total_mib')):
        expected = gpu.vram_limits(stats['total_mib']*MIB, stats['start_free_mib']*MIB, stats.get('memory_profile','conservative'))
        assert (stats['reserve_mib']*MIB, stats['budget_mib']*MIB) == expected, stats
        assert budget*MIB >= gpu.PREFLIGHT + gpu.MARGIN, stats
        # Free memory is rounded down, the observed drop is rounded up.
        drop = stats['start_free_mib'] - stats['min_free_mib']
        assert 0 <= drop <= stats['observed_delta_mib'] <= drop + 1, stats
    assert stats['min_free_mib'] >= reserve and 0 <= stats['observed_delta_mib'] <= budget <= 2048, stats


class Drivers:
    """Simulate independent physical IDs, CUDA visibility and real sampler threads."""
    def __init__(self, cards, visible):
        self.total = [gib*1024*MIB for gib, _ in cards]
        self.free = [free*MIB for _, free in cards]
        self.pci = [f'0000:{idx+10:02x}:00.0' for idx in range(len(cards))]
        self.visible = visible
        self.active = None
        self.inits = self.shutdowns = self.directories = 0
        self.samples, self.binds, self.released = [], [], []
        self.bad_pci = self.wrong_binding = self.mig = False
        self.driver_error = self.nvml_error = self.release_error = 0
        self.after_bind = None
        self.runtime_version = 12090
        self.thread = threading.get_ident()

    @contextmanager
    def dll_directory(self, folder):
        self.directories += 1
        try:
            yield
        finally:
            self.directories -= 1

    def cudaRuntimeGetVersion(self, dest):
        dest._obj.value = self.runtime_version
        return 0

    def cudssGetProperty(self, key, dest):
        dest._obj.value = (0, 7, 1)[key]
        return 0

    def cudaGetDeviceCount(self, dest):
        dest._obj.value = len(self.visible)
        return self.driver_error

    def cudaDeviceGetPCIBusId(self, buf, length, index):
        assert threading.get_ident() == self.thread
        buf.value = self.pci[self.visible[index]].encode('ascii')
        return 0

    def cudaSetDevice(self, index):
        self.binds.append(index)
        self.active = index
        if self.after_bind is not None:
            self.free[self.visible[index]] = self.after_bind*MIB
        return 0

    def cudaGetDevice(self, dest):
        dest._obj.value = self.active + int(self.wrong_binding)
        return 0

    def cudaMalloc(self, ptr, size):
        ptr._obj.value = 123
        return 0

    def cudaMemcpy(self, *args):
        return 2  # force cleanup after allocation

    def cudaFree(self, ptr):
        self.released.append(ptr.value)
        return 0

    def nvmlInit_v2(self):
        self.inits += 1
        return self.nvml_error

    def nvmlShutdown(self):
        self.shutdowns += 1
        return self.release_error

    def nvmlDeviceGetHandleByPciBusId_v2(self, bus, dest):
        dest._obj.value = self.pci.index(bus.decode('ascii')) + 1
        return 0

    def nvmlDeviceGetPciInfo_v3(self, handle, dest):
        bus = '0000:ef:00.0' if self.bad_pci else self.pci[handle.value-1]
        # Real v3 layout has a 16-byte legacy ID and five unsigned 32-bit
        # fields before the full 32-byte PCI string.
        assert ct.sizeof(dest._obj) == 68
        raw = ('0000' + bus.upper()).encode('ascii')
        ct.memmove(ct.addressof(dest._obj) + 36, raw, len(raw))
        return 0

    def nvmlDeviceGetMigMode(self, handle, current, pending):
        current._obj.value = int(self.mig)
        return 0 if self.mig else 3  # NVML_ERROR_NOT_SUPPORTED

    def nvmlDeviceGetMemoryInfo(self, handle, dest):
        index = handle.value - 1
        self.samples.append(index)
        dest._obj[0], dest._obj[1] = self.total[index], self.free[index]
        return 0

    def nvmlDeviceGetName(self, handle, buf, length):
        buf.value = f'GPU {handle.value-1}'.encode('ascii')
        return 0


@contextmanager
def simulated(cards=((8, 6100),), visible=None, requested=None, mask=None):
    dll = Drivers(cards, list(range(len(cards))) if visible is None else visible)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='0'))
        for key, value in [('PCB_THERMAL_GPU_DEVICE', requested), ('CUDA_VISIBLE_DEVICES', mask)]:
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        stack.enter_context(patch.object(policy.sys, 'platform', 'win32'))
        stack.enter_context(patch.object(policy.memory, 'check_desktop_budget', return_value=(True, {})))
        stack.enter_context(patch.object(gpu, 'libraries', return_value=[Path(p) for p in gpu.LIBS]))
        stack.enter_context(patch.object(os, 'add_dll_directory', dll.dll_directory, create=True))
        stack.enter_context(patch.object(ct, 'CDLL', return_value=dll))
        load = stack.enter_context(patch.object(ct, 'WinDLL', return_value=dll, create=True))
        yield dll
        if load.called:
            load.assert_called_once_with('nvml.dll', winmode=0x800)
        assert dll.shutdowns == (0 if dll.nvml_error else dll.inits)
        assert not dll.directories


def fallback(reason, *, n=100000, dtype=np.float64):
    backend = policy.TransientBackend({'electrical': {'transient_backend': 'gpu'}}, True, quadtree=True)
    m = sp.eye(n, format='csr', dtype=dtype)
    for _ in range(2):  # a rejected session must not be retried on the next solve
        assert backend.try_gpu(m, np.ones(n), 0, False) is None
    assert not backend.enabled and backend.session is None
    assert backend.stats['actual'] == 'cpu' and backend.stats['cpu_calls'] == 2
    assert reason in backend.stats['fallback'], backend.stats
    json.dumps(backend.stats, allow_nan=False)
    return backend.stats


def test_selection():
    cards = [(12, 7000), (4, 3600), (24, 22000)]
    events = []
    with simulated(cards, [1, 0], mask='1,0') as dll, progress.progress_scope(events.append):
        stats = {}
        session = gpu.Session(stats)
        try:
            assert stats['device_selection'] == 'auto' and stats['visible_devices'] == 2
            assert stats['device_index'] == 1 and dll.binds == [1]
            assert stats['device_pci_bus_id'] == events[-1]['gpu_pci_bus_id'] == dll.pci[0]
            assert stats['device_name'] == events[-1]['gpu_device_name'] == 'GPU 0'
            assert dll.samples[:2] == [1, 0] and set(dll.samples[2:]) == {0}
            assert stats['start_free_mib'] == 7000 and stats['total_mib'] == 12288
            dll.free[0] -= 700*MIB
            session.monitor.guard()
        finally:
            session.close()
        assert stats['observed_delta_mib'] == 700 and stats['min_free_mib'] == 6300
        verify_vram_stats(stats)
        assert not session.monitor.worker.is_alive()
        session.close()
        json.dumps(stats, allow_nan=False)
    with simulated(cards, [1, 0], requested='0', mask='GPU-b, GPU-a') as dll:
        stats = {}
        with patch.object(progress, 'emit_now', side_effect=AssertionError) as emit:
            gpu.Session(stats).close()
            emit.assert_not_called()
        assert stats['device_selection'] == 'explicit' and stats['device_index'] == 0
        assert dll.binds == [0] and set(dll.samples) == {1}
    # Higher free memory may be committed to a larger mandatory reserve.
    with simulated([(8, 4430), (4, 3600)]) as dll, progress.progress_scope(events.append), \
            patch.object(progress, 'emit_now', side_effect=RuntimeError('progress unavailable')):
        gpu.Session({}).close()
        assert dll.binds == [1]
    with simulated([(6, 4800), (8, 5500), (12, 5500), (12, 5500)]) as dll:
        gpu.Session({}).close()
        assert dll.binds == [2]


def test_limits():
    verify_vram_stats(dict(min_free_mib=3072, observed_delta_mib=2048))
    with np.testing.assert_raises(AssertionError):
        verify_vram_stats(dict(min_free_mib=3071, observed_delta_mib=2048))
    for total_mib in (4096, 4098, 8191):
        assert (gpu.vram_limits((total_mib+1)*MIB-1, 4000*MIB-1)
                == gpu.vram_limits(total_mib*MIB, 3999*MIB))
    for gib, reserve, budget in ((4, 1536, 1536), (6, 2304, 2048), (8, 3072, 2048), (12, 3072, 2048)):
        assert gpu.vram_limits(gib*1024*MIB, gib*1024*MIB) == (reserve*MIB, budget*MIB)
        minimum = reserve + 1200 + 128
        with simulated([(gib, minimum-1)]) as dll:
            fallback('insufficient VRAM headroom')
            assert not dll.binds
        with simulated([(gib, minimum)]) as dll:
            stats = {}
            gpu.Session(stats).close()
            assert stats['budget_mib'] == 1328 and stats['reserve_mib'] == reserve
            verify_vram_stats(stats)
            for key, wrong in (('reserve_mib', reserve-1), ('budget_mib', 1329),
                               ('min_free_mib', reserve-1), ('observed_delta_mib', 1329)):
                with np.testing.assert_raises(AssertionError):
                    verify_vram_stats(dict(stats, **{key: wrong}))
    with simulated([(4, 4000)]) as dll:
        dll.after_bind = 3250  # less than the 768 MiB + 128 MiB context margin
        fallback('insufficient VRAM headroom')
        assert dll.binds == [0]
    with simulated([(4, 4000)]) as dll:
        stats = {}
        session = gpu.Session(stats)
        try:
            dll.free[0] = 2700*MIB
            with np.testing.assert_raises(gpu.NoRoom):
                session.monitor.guard(128*MIB)
            dll.free[0] = 2400*MIB  # over budget even with sufficient reserve
            with np.testing.assert_raises_regex(RuntimeError, 'VRAM guard'):
                session.monitor.guard()
        finally:
            session.close()
        assert stats['observed_delta_mib'] == 1600


def test_watchdog():
    # Simulate one synchronous query overrunning the heartbeat without a
    # second thread racing the mocked clock.
    monitor = gpu.Monitor.__new__(gpu.Monitor)
    monitor.worker = monitor.failure = None
    monitor.observe = lambda: 6000*MIB
    with patch.object(gpu, 'monotonic', side_effect=[1., 4.]):
        with np.testing.assert_raises_regex(RuntimeError, 'stale NVML'):
            monitor.guard()
    with simulated() as dll:
        session = gpu.Session(dict(main={}))
        try:
            dll.wrong_binding = True
            with np.testing.assert_raises_regex(RuntimeError, 'different device'):
                session.solve(None, None, False)
        finally:
            session.close()
    # If a sampler is still inside the driver, never shut down its NVML
    # reference from the owner underneath it. It must release on return.
    with simulated() as dll:
        entered, release = threading.Event(), threading.Event()
        read = dll.nvmlDeviceGetMemoryInfo

        def stalled(handle, result):
            if threading.get_ident() != dll.thread:
                entered.set()
                release.wait(timeout=10.)
            return read(handle, result)

        dll.nvmlDeviceGetMemoryInfo = stalled
        stats = {}
        session = gpu.Session(stats)
        worker = session.monitor.worker
        try:
            assert entered.wait(timeout=3.)
            with patch.object(worker, 'join'):  # simulate the join timeout
                session.close()
            assert not dll.shutdowns and 'timed out' in stats['cleanup_error']
        finally:
            release.set()
            worker.join(timeout=3.)
        assert not worker.is_alive() and dll.shutdowns == 1


def test_library_paths():
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve() / 'trusted'
        files = [root / path for path in gpu.LIBS]
        for file in files:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        with patch.dict(os.environ, PCB_THERMAL_CUDA_ROOT=str(root)):
            assert gpu.libraries() == files
            # Use a fresh link with the expected path under the trusted root.
            # Creating symlinks on Windows may require Developer Mode.
            try:
                (root / 'file-link.dll').symlink_to(files[0])
            except OSError:
                if os.name != 'nt':
                    raise
                return
            outside = Path(folder).resolve() / 'other'
            outside.mkdir()
            (outside / 'other.dll').touch()
            (root / 'escaped.dll').symlink_to(outside / 'other.dll')
            (root / 'dir-link').symlink_to(outside, target_is_directory=True)
            for path in ('escaped.dll', 'dir-link/other.dll'):
                with patch.object(gpu, 'LIBS', (path,)):
                    with np.testing.assert_raises_regex(RuntimeError, 'outside the trusted root'):
                        gpu.libraries()


def test_failures():
    with simulated() as dll, patch.object(ct, 'CDLL', side_effect=OSError('missing DLL')):
        fallback('missing DLL')
        assert not dll.inits
    with simulated() as dll:
        dll.driver_error = 35
        fallback('cudaGetDeviceCount')
    with simulated() as dll:
        dll.nvml_error = 9
        fallback('nvmlInit')
    with simulated() as dll:
        dll.runtime_version = 12080
        fallback('expected CUDA runtime')
    with simulated(visible=[]):
        fallback('no visible CUDA')
    for mask in ('', '  -1  '):
        with simulated(visible=[], mask=mask) as dll, patch.object(
                ct, 'CDLL', side_effect=AssertionError('hidden GPU must not load DLLs')):
            fallback('CUDA_VISIBLE_DEVICES')
            assert not dll.inits
    with simulated(visible=[0, 0]):
        fallback('ambiguous CUDA PCI')
    with simulated() as dll:
        dll.bad_pci = True
        fallback('NVML/CUDA PCI mismatch')
        assert not dll.samples and not dll.binds
    with simulated() as dll:
        dll.mig = True
        fallback('MIG')
    with simulated() as dll:
        dll.nvmlDeviceGetMigMode = None
        fallback('MIG query unavailable')
        assert not dll.samples and not dll.binds
    with simulated() as dll:
        dll.nvmlDeviceGetMigMode = lambda *_: 4  # NVML_ERROR_NO_PERMISSION
        fallback('unverified or active MIG mode')
        assert not dll.samples and not dll.binds
    with simulated() as dll:
        def disabled(handle, current, pending):
            current._obj.value = 0
            return 0
        dll.nvmlDeviceGetMigMode = disabled
        gpu.Session({}).close()
        assert dll.binds == [0]
    with simulated() as dll:
        dll.wrong_binding = True
        fallback('different device')
    with simulated() as dll:
        dll.free[0] = 9000*MIB
        fallback('invalid NVML sample')
    for invalid in ('-1', '1', 'GPU0', ''):
        with simulated(requested=invalid) as dll:
            fallback('PCB_THERMAL_GPU_DEVICE')
            assert not dll.binds
    with simulated([(8, 4000), (12, 9000)], requested='0') as dll:
        fallback('insufficient VRAM headroom')
        assert not dll.binds and dll.samples == [0]
    with simulated() as dll:
        fallback('outside_validated_size_range', n=99999)
        fallback('outside_validated_size_range', n=500001)
        assert not dll.inits
    with simulated() as dll:
        dll.release_error = 1
        stats = fallback('invalid FP64 operands', dtype=np.float32)
        assert 'nvmlShutdown' in stats['cleanup_error']
    with simulated() as dll:
        session = gpu.Session({})
        try:
            session.slots[False] = slot = gpu.Slot(session)
            with np.testing.assert_raises_regex(RuntimeError, 'cudaMemcpy'):
                slot.upload(np.ones(10))
        finally:
            session.close()
        assert dll.released == [123]


if __name__ == '__main__':
    test_selection()
    test_limits()
    test_watchdog()
    test_library_paths()
    test_failures()
    print('PASS simulated CUDA visibility, PCI binding, VRAM limits, CPU fallback and cleanup')

