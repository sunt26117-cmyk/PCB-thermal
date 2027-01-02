"""Release process-local, reproducible data when a solver reservation is tight."""
import gc
import sys


# These lru_cache wrappers only own references to derived objects. Dropping
# their entries cannot invalidate references already held by callers.
_DERIVED_CACHES = (
    ('preview_copper', 'layers_for_preview'),
    ('engine', '_import_artwork'),
    ('engine', '_parse_artwork'),
    ('pcbthermal.copper', '_unpack'),
    ('adaptive.hybrid_curves', '_regular_cost'),
    ('adaptive.hybrid_curves', '_unit_ring'),
)


def release_optional_caches():
    """Drop optional references in loaded modules and collect unreachable cycles.

    The LRU count is sampled before clearing and may vary with concurrent
    calls. Neither entry counts nor the GC count measure reclaimed RSS.
    """
    entries = 0
    for module_name, name in _DERIVED_CACHES:
        cached = getattr(sys.modules.get(module_name), name, None)
        if callable(getattr(cached, 'cache_info', None)) and callable(getattr(cached, 'cache_clear', None)):
            entries += cached.cache_info().currsize
            cached.cache_clear()
    release_thermal = getattr(sys.modules.get('adaptive.job_cache'), 'release_idle', None)
    if release_thermal is not None:
        release_thermal()
    release_rom = getattr(sys.modules.get('thermal_rom_cache'), 'release_basis_cache', None)
    rom_entries = release_rom() if release_rom is not None else 0
    return dict(derived_entries=entries, rom_entries=rom_entries, gc_collected=gc.collect())
