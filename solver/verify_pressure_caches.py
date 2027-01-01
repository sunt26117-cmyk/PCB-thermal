"""Tiny regressions for optional cache eviction under memory pressure."""
import json
import sys
import unittest
import weakref

from pcbthermal.pressure import release_optional_caches


class ReleaseTests(unittest.TestCase):
    def test_01_cold_release(self):
        heavy = ('numpy', 'scipy', 'engine', 'preview_copper', 'thermal_rom_cache')
        self.assertTrue(all(name not in sys.modules for name in heavy))

        class Cycle:
            pass

        cycle = Cycle()
        cycle.ref = cycle
        ref = weakref.ref(cycle)
        del cycle
        report = release_optional_caches()
        json.dumps(report, allow_nan=False)
        self.assertIsNone(ref())
        self.assertTrue(all(name not in sys.modules for name in heavy))

    def test_artwork_and_masks(self):
        import engine
        import numpy as np
        import preview_copper
        from pcbthermal import copper
        from unittest.mock import patch

        src = np.array([[17, 240]], dtype=np.uint8)
        packed = copper.pack_coverage(src)
        original = dict(packed)
        live = copper.unpack_coverage(packed)
        abandoned = weakref.ref(copper.unpack_coverage(copper.pack_coverage(src + 1)))
        parsed = engine._parse_artwork((), '')
        marker = object()
        with patch.object(engine.copper, 'import_copper', return_value=marker):
            imported = engine._import_artwork((), '', '', False, 1., 1.)
        preview_copper.layers_for_preview((), (0, 0, 1, 1), '', '', False)
        with patch.object(engine, 'LAST_FIELD_BYTES', b'result'):
            json.dumps(release_optional_caches(), allow_nan=False)
            self.assertEqual(engine.LAST_FIELD_BYTES, b'result')
        for cached in (engine._parse_artwork, engine._import_artwork,
                       preview_copper.layers_for_preview, copper._unpack):
            self.assertEqual(cached.cache_info().currsize, 0)
        self.assertIsNone(abandoned())
        self.assertEqual(parsed, ([], None))
        self.assertIs(imported[0], marker)
        self.assertEqual(original, packed)
        np.testing.assert_array_equal(live, src)
        np.testing.assert_array_equal(copper.unpack_coverage(packed), src)

    def test_rom_cache_lock_and_lifetime(self):
        import thermal_rom_cache as rom
        from unittest.mock import patch
        snapshot = (b'basis',)
        with patch.object(rom._worker, 'regular', 'active mesh', create=True):
            with rom._lock:
                rom._remember(b'test', snapshot)
                release_optional_caches()
                self.assertIs(rom._lru[b'test'], snapshot)
            report = release_optional_caches()
            self.assertEqual(report['rom_entries'], 1)
            self.assertEqual(rom.cache_info()['entries'], 0)
            self.assertEqual(rom._worker.regular, 'active mesh')
            self.assertEqual(release_optional_caches()['rom_entries'], 0)

    def test_submodel_factor_remains_owned_by_solver(self):
        import submodel_cache
        from unittest.mock import Mock, patch

        cache = submodel_cache.Cache(b'case')
        factor = Mock()
        cache.factors[b'operator'] = (factor, 16)
        with patch.object(submodel_cache._worker, 'last', cache, create=True):
            release_optional_caches()
            self.assertIs(submodel_cache._worker.last.factors[b'operator'][0], factor)
            factor.close.assert_not_called()


if __name__ == '__main__':
    unittest.main()
