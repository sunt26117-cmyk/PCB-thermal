# P3 independent-layer thermal prototype (offline; not production dispatch)

## Scope and acceptance status

This branch is a generic experiment for a **bare, constant-property multilayer PCB** with prescribed heat sources, physical round plated barrels and plated slots. Each plane owns a straight P1/Q1 integration mesh. Cross-layer couplings are integrated over physical polygon overlaps. No shared supermesh temperature DOFs are created. This does not implement dynamic contacts, enclosure, radiation, nonlinear electrothermal feedback, signal coupling, package paths, or analytic curved elements. Do not enable it in production until those models and the independent spatial/temporal convergence gates are implemented. Do not merge based on a peak-temperature comparison alone.

- `nonmatching_heat.py`: conservative overlap of adjacent meshes, positive degree-five quadrature, with optional exact analytical coincident-cell blocks and a positive degree-two rule for P1/P1. Coverage and row-conservation audits remain active.
- `nonmatching_barrels.py`: shared physical angular axis, independent rim traces, antipad skip, active/passive barrel storage.
- `nonmatching_slots.py`: common slot perimeter axis, exact liner cross-section, independently matched intervals with positive axial integration and local ring stiffness.
- `nonmatching_repair.py`: exact CAD-lattice collinearity repair. Preserve all real positive-area material cells; split any physical long-edge face at retained middle vertices. No area tolerance deletion.
- `nonmatching_direct.py`: direct physical sheet, overlap, face/side film, power, storage and liner assembly. Optional per-layer protected control-map Galerkin contraction. Strict per-layer reference arc reduction preserves copper area and existing clearance checks; no cross-layer contour fitting.
- `nonmatching_block.py`: block-diagonal preconditioned CG; standard checked local factorization, original full linear-system residual and power balance.

## Independent oracles

Run the existing solver virtualenv (Windows example; adapt environment to your checkout):
```
python -B solver/verify_nonmatching_heat.py
python -B solver/verify_nonmatching_barrels.py
python -B solver/verify_nonmatching_slots.py
python -B solver/verify_nonmatching_repair.py
python -B solver/verify_nonmatching_direct.py
python -B solver/verify_nonmatching_fast_match.py
python -B solver/verify_nonmatching_block.py
```
Test results: constant/affine patch, exact single-gap and multilayer 2/4/6/8/12 cases, heat-capacity conservation, antipads, unequal via/slot mesh traces, exact positive overlap and duplicate-cell rejection passed. The real board output is software simulation, not a measured board temperature.

## Repository BLDC artwork, bare PCB fixed-property 0.25 W, 25 C

| Variant | Temperature controls | NNZ | Build / solve | Peak C | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Existing shared grid | 192312 | 2341534 | 13.95 s / about 2 s including result handling | 34.34594 | Accepted existing baseline |
| Raw P3 1.2 mm | 269036 | 6638826 | 79.54 s / refused | none | Direct memory and CG refusal |
| P3 certified hole rims | 211972 | 4782978 | 54.38 s / 11.06 s | 34.31122 | Block CG accepted |
| P3 + protected layer controls | 208236 | 4726988 | 53.39 s / 10.76 s | 34.31122 | Accepted |
| P3 adaptive overly coarse | 174753 | 4360803 | 57.42 s / 8.29 s | 32.10989 | REJECTED spatial accuracy |
| P3 adaptive with 15 mm halo | 175269 | 4357331 | 56.87 s / 8.13 s | 31.99465 | REJECTED spatial accuracy |
| P3 strict arcs + controls + exact integration | 173659 | 3801699 | 38.78 s / 8.89 s | 34.31114 | Accepted numerical solve; still slower than production |

The last variant has 256156 triangles versus 541600 shared, and 109662 angles below 5 degrees versus 151048 shared, counted over all four integration layers. Its 159018 common chord-domain samples differ from preceding P3 local-control result by max 0.03920 C, p95 0.000025 C. This is **not** a fine-grid convergence certificate: the earlier P3 versus production chord-domain cross-check had max local difference 1.42 C. No peak comparison establishes full-field spatial accuracy.

Both prior full P3 projection bridge attempts were rejected (memory/conditioning) and are retained only as research tests. The strict P3 result is still slower than the existing optimized shared grid; no dispatch or merge is approved by this test. Repeated-power, time-domain, temperature-dependent, GPU, enclosure, and second real board performance remain unverified.

## Reproduce the accepted strict variant (output path must be new)

```
python -B solver/verify_nonmatching_real.py --pitch 1.2 --compact-rims --controls --strict-arcs --fast-match --block-cg --out BLDC_p3_strict.png
python solver/plot_nonmatching_direct.py BLDC_p3_strict.npz BLDC_p3_strict.png
python -B solver/verify_nonmatching_real.py --pitch 1.2 --compact-rims --block-cg --out BLDC_p3_rims.png
python -B solver/verify_nonmatching_fast_match.py --real BLDC_p3_rims.npz --degree2
python -B solver/verify_nonmatching_profile.py --out BLDC_p3_profile.png
```

The fast matching benchmark expects the **unmodified rim-only** actual board NPZ, not the strict-arc variant (its copper geometries differ); supply a run without `--strict-arcs` to compare exactly matching material coefficients. Baseline and direct configurations use different geometry processing and control bases. Keep the exact physical comparison between direct variants separate from the comparison with current production.

Latest exact matching + degree-two three adjacent-pair benchmark on rim-only board: 46.19 s -> 41.97 s, max absolute matrix entry difference < 7e-17 W/K. This is same-mesh assembly A/B, not an overall cold build speedup.


## Profiling and P3.5

An instrumented repeat of the strict configuration measured assembly 40.61 s, of which adjacent overlap matrices took 30.71 s; mesh generation 6.55 s, copper classification 0.77 s, per-layer control reduction 0.66 s, via assembly 0.66 s. Quadrature and basis evaluation together took 1.62 s (nested in overlap). Round-arc preprocessing took 2.21 s outside assembly. Solve 9.44 s. Sampled process peak RSS 379.4 MiB, not whole-system usage or a guaranteed resource bound.

The exact same model with 2 bounded overlap workers: build 29.75 s, solve 9.38 s. Full temperature vectors bitwise identical vs serial. With a shared 121-node coarse algebraic correction (10 mm mode spacing), the same fine matrix solved in 95 iterations vs 201, 4.91 s vs 9.38 s, maximum reconstructed temperature difference 3.23e-10 K, residual 8.09e-11. Build 30.54 s; total build + solve 35.46 s. Still not a production-speed win; no merge.

```
python -B solver/verify_nonmatching_real.py --pitch 1.2 --compact-rims --controls --strict-arcs --fast-match --block-cg --overlap-workers 2 --coarse-mm 10 --out BLDC_p3_twolevel.png
```

Threading is bounded by actual layer pairs and the desktop memory budget. The two-level operator is solely a preconditioner, not a geometry coarsening. Local factors must be fixed checked direct routes; no iterative fallback as a variable block preconditioner.

## Second real board holdout (local only)

The 4-layer second physical artwork has 480 active round plated holes and 3 plated slots. Six prescribed 0.25 W heat sources, total 1.5 W, ambient 25 C. At nominal 0.8 mm using strict arcs, protected layer controls, exact quadrature, two overlap workers and 10 mm coarse preconditioner: 274215 controls, 5867525 nonzeros, 132 iterations, residual 1.85e-10, heat balance 2.84e-9 W, peak 87.54659 C, build 57.68 s, solve 10.59 s. The historical shared fixed-property comparison peak is 86.32733 C with 334428 controls. New peak difference 1.22 K; independent spatial convergence is still required. No raw Gerber or generated local temperature arrays are in the repository.

Reproduction uses the same generic direct algorithm with `--board <authorized locally available PCB2 Gerber archive>` (the fixture payload helper is board-specific, not the solver).

## P3.7 bounded spatial parallelism and layer mesh scheduling

Same real BLDC L1/L2 operator: 1/2/4/8 spatial threads 9.82/5.52/3.18/2.22 s, 1542063 nonzeros, bitwise matrix parity. Each worker is explicitly bounded to pair_batch candidate overlaps; query and sparse reduction ordering are deterministic. Standalone parallel modes are exclusive (no nested worker pools). Four layer meshes may be concurrently generated with conservative memory admission; actual admitted worker count is reported.

BLDC using 4 mesh workers + 8 spatial workers + coarse correction: 11.75 s assembly + 5.28 s solve = 17.03 s excluding Gerber preprocessing, with exact mesh and temperature equality to the earlier P3 physical model. Second board: 21.27 s assembly + 10.72 s solve = 31.99 s, bitwise mesh and temperature parity to the earlier 68.27 s run. These timings were measured before tightening the bounded candidate producer; that tightened version was revalidated on the 0.6/0.4 mm second-board runs. Do not assume a cold end-to-end speedup over production from the assembly + solve timings alone.

Second board fixed 1.5 W, nominal pitches 0.8/0.6/0.4 mm: controls 274215/302333/378910, peak 87.54659/87.97312/88.32016 C, all numerical residual checks passed. For 0.4 mm, explicitly lock geometry preprocessing to 0.8 mm. The 0.6 mm preprocessing audit was identical to the 0.8 mm one. Peak still changes with spatial resolution; not a final accuracy acceptance. An observed int32 overflow in the parallel mesh budget at fine pitch was caught, the own process stopped, and integer conversion fixed before retry. Correctly admitted 3 mesh workers at 0.4 mm.

Production cache reuse must be extended rather than duplicated: see `mixed_backend.py` Backend.factor(reuse=...), begin_steady_cache/take_steady_cache and `mixed_board.py` revalidation on power-only changes. Cache correctness must include material/geometry/source footprint/terminal/board conditions and time step; no unsafe old-number reuse across changed matrices.
