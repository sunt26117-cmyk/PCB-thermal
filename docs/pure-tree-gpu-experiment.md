# Explicit legacy pure-thermal GPU experiment

This follow-up is based on the separate cloud branch, not the production branch. The default stays CPU. Existing mixed-grid, enclosure, local submodel, electrothermal and ampacity routing is unchanged.

- Selecting GPU for a fixed-coefficient bare board in legacy smart mode sends `pure_thermal_backend=cudss_tree`. The actual whole-board legacy mesh uses the existing `TransientBackend` admission, FP64 cuDSS, and same-operator CPU fallback. Deferred flux and Picard/CN steps use their existing equations, time grid and convergence checks. The existing 100k–500k node / 6M nnz admission bounds, Windows x64, memory and residual gates remain intact.
- If smart geometry chooses full-fine regular mesh before solving, preserve that geometry and use the separate explicit regular cuDSS route against its actual matrix. Local windows, shells, variable coefficients, reduced models and unsupported modes do not silently promote to GPU.
- Runtime output distinguishes GPU, CPU, combined CPU/GPU and the refusal reason. This is experimental; do not infer native speed or accuracy from mocks.

Portable tests: `python solver/verify_pure_tree_gpu.py`, `python solver/verify_pure_regular_gpu.py`, `python solver/verify_transient_backend.py`, `python solver/verify_thermal_board.py`, `node --test public/web/hybrid-patch.test.ts public/web/solver-choice.test.ts`. Native acceptance with trusted desktop runtime: `python solver/verify_pure_tree_native.py --mode both` and `python solver/verify_pure_tree_native.py --public-board --mode steady`.

Cloud synthetic 80 x 50 mm slot board: tree selected with 136,444 rows (within existing bounds), steady 28.714 C, heat balance 2.23e-13 W, 6 CPU calls and 0 GPU calls. Correctly refused GPU due to non-Windows environment. This is not native GPU verification. A public BLDC preparation at 0.5 mm with adaptive full-board margin selected regular fine geometry (240,000 rows) due to the existing density guard; no geometry change is authorized just to obtain GPU use.

## CPU profiling from unchanged mixed-grid public BLDC fast fixture

Cold run under Python cProfile: 23.90 s engine total, 16.83 s `mixed_board.build` (inclusive), 9.64 s `build_heat` (within build), 6.88 s `build_mesh`, 4.75 s `_partition`, 3.51 s `compact_arcs`, 2.15 s `_outline`, and 5.15 s SuperLU numeric factorization. These are inclusive and not additive; Linux timing is not desktop performance. 225,616 thermal rows, peak 65.475 C, balance 4.03e-12 W. Independent electrical or thermal spatial convergence is not established by this profile.

A prefilter of cross-foil distance candidates and zero-motion chords preserved the reported nodes, peak and energy balance and passed 30 geometry tests, but did not demonstrate a speed gain under measured cloud conditions. It was deliberately reverted; do not claim a CPU speedup. The next useful targets are exact shared geometry reuse and partition/overlay profiling; avoid relaxing geometric continuity protections or comparing different mesh physics.
