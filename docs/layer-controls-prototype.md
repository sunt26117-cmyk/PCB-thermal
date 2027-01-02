# Layer-specific thermal controls — P2 offline prototype

Commit base: 7ea7be621528df11ef15604652b928d997f8bd78.

This prototype is not connected to production UI/engine dispatch and is not a
new performance claim. It leaves the shared physical integration grid, source
injection, copper/laminate geometry, original via and slot links, electrical
mesh, and production solver unchanged. It introduces another nested projection
on the already assembled shared-control thermal operator.

## Algebra and implementation

Let the existing shared prolongation be P and the additional layer-specific
maps be Q_l. Q = block_diag(Q_1, ... Q_L). The effective fine representation is
P Q_l in layer l. Starting from the already assembled, checked shared K:

- K_r = Q^T K Q, c_r = Q^T c, g_r = Q^T g, q_r = Q^T q.
- Constant field and affine coordinates must be preserved; sparse weights
  are nonnegative within tolerance. Each contracted P1 star is independently
  checked for closed boundary, valid triangulation, area, and mesh quality.
- Each candidate must see uniform own-layer material across the original
  integration support and its incident control triangles. Constrain only
  eligible short-node neighbourhoods away from actual sources, probe/contact
  footprints, real loaded nets, plated holes, slots, and refined core.
- Row-sum roundoff is checked per row against an absolute coefficient
  roundoff budget before correcting the diagonal. Energy/capacity checks
  are not waived.
- The prototype can restore eliminated shared rows using a residual
  indicator and verify again; the indicator alone is not a rigorous error
  bound.
- Transient tests compare diagonal lumped c_r with consistent
  Q^T diag(c) Q by identical backward Euler steps; both conserve total
  heat capacity. The native transient driver has not been adapted.
- Coupled test uses the original MixedDC electrical solve on reconstructed
  shared temperatures and the exact existing adjoint element heat mapping;
  the fixed thermal operator is then projected. This is an independent
  offline Picard driver, not the production nonlinear driver.

## Validated local results

All numbers below were software tests using the user's authorized local
PCB2 artwork; the raw artwork and detailed JSON reports are not included in
this branch. They are not measured PCB temperatures or device ratings.

On a Windows/PARDISO fixed-k bare board, six 0.25 W heaters:
- P2.1 pure thermal steady: shared 334,428 DOF; 0.05 mm experimental edge
  limit yields 327,886 DOF, max matched shared-node delta 0.1211 K. The
  most aggressive checked 0.12 mm limit yielded 325,756 DOF (2.59% fewer)
  and max delta 0.324 K. All four candidates passed local 0.5 K max /
  0.05 K p95 / 0.1 K peak-and-probe gates. Broader uniform-interior
  selection produced identical retained counts; do not assume further
  benefit from that option. Planning and projection overhead outweigh
  cold single-solve savings; warm RHS timings are single observations.
- P2.2 pure thermal fixed dt=0.05 s, 2 s heating + 2 s cooling (80
  backward Euler steps), 1.5 W during heat: shared peak rise 6.62386 K.
  At 0.05 mm, lumped max shared-node delta 0.0177427 K; consistent
  0.0174750 K. Both energy errors under 1e-12 J and both pass all
  numerical gates. Fixed transient timings 12.346 s shared, 12.277 s
  lumped, 12.721 s consistent; planning/assembly not included in those
  step timings. No demonstrated end-to-end speedup.
- P2.3 fixed thermal operator, 8 A, six 0.25 W external loads, explicit
  temperature-dependent electrical resistance iteration: same original
  DC mesh, 23 iterations each, PARDISO. Shared 343,968 to 337,196 thermal
  DOF, max temperature delta 0.13097 K, peak difference 0.000113 K,
  copper-loss/drop relative delta about 2.10e-7, both converged and
  passed numerical gates. Coupled iteration wall time 8.589 vs 8.672 s
  before the additional layout/projection overhead.

The result establishes feasibility, not a material performance improvement
or approval for deployment. It does not validate variable thermal k(T),
thermal-electrical transients, shell/STEP, TIM/package attachments,
native GPU/production backend dispatch, or actual hardware. The P1 overlay
control experiment from another worktree is NOT included.

## Run independent analytical checks

From the repository root using the existing desktop Python environment:
- python -B solver/verify_layer_controls.py
- python -B solver/verify_layer_transient.py
- python -B solver/verify_layer_coupled.py

The three scripts also accept --board and a new --out path for authorized
local private PCB2 archives. Use --help for exact options. The sweep
script additionally supports --limits and --uniform-interior.
Do not add private Gerber or local report JSONs to Git.
