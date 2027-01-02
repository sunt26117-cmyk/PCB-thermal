# Native GPU routing / fallback audit (independent branch, 2027-01-02)

Base `66656ab`. No production merge. Hardware: RTX 5060 Laptop, NVML total 8151 MiB. Native CUDA/cuDSS runtime extracted from the user's existing full desktop EXE into a separate local diagnostics folder (not tracked in Git); no external AMGX runtime was installed or tested.

## Confirmed observations

1. Explicit cuDSS works on the actual RTX. Two manufactured small FP64 systems passed, relative residual ~1e-15. An identical small auto request used CPU. On repository BLDC shared mixed thermal system (192312 rows, 2341534 nonzeros), actual cuDSS succeeded. Assembly 14.13 s, solver 1.74 s, cuDSS analysis 1.313 s/factor 0.047 s/solve 0.015 s, observed VRAM delta 314 MiB. Low GPU utilization does not by itself prove a fallback.
2. Old acceptance falsely rejected a native GPU solution on the second actual board. On the same 334428-row, 4025004-NNZ operator, raw GPU relative residual 7.7163e-10, L1 6.0461e-10, signed balance 4.0995e-11 W; existing mixed outer accepted it but legacy cuDSS absolute-L1 <1e-10 rejected. Pardiso accepted L1 4.2675e-10. Raw GPU vs accepted CPU max temperature delta 2.4741e-9 K; two diagnostic same-factor refinements did not make strict L1 pass. This was not VRAM exhaustion.
3. After the targeted mixed-only validation change, the real same-size PCB2 matrix completed on actual cuDSS with no fallback, max CPU/GPU node delta 2.47186e-9 K, GPU heat balance 3.31886e-11 W. CPU 3.04 s, GPU 3.16 s cold factor+solve, GPU analysis 2.547 s, observed VRAM increase 434 MiB. Same common outer FP64 gate plus signed-balance check; legacy internal strict L1 unchanged. No speed claim for cold solve.
4. In patched engine.run mixed fixtures, explicit native cuDSS coupled ran thermal 2/electric 1 calls, ampacity thermal 7/electric 1 calls, no fallback; ampacity bracketed. Small solver fixture, not a large-board or full GUI acceptance.
5. Preexisting hard GPU memory policy `solver/electrical/cudss_backend.py:20–23,60–70`: reserve 3072 MiB, cap 2048 MiB, margin 128 MiB. Actual idle free ~4610 MiB yields 1538 MiB planned budget, before margin. This limit applies to AMGX (shared Monitor) too. Existing historical native run `docs/handoff/desktop/windows-gpu-637882.json` also proves a host-budget fallback after 84 accepted calls even with min free VRAM 4966 MiB. Mixed GPU host check separately reserves 768 MiB + 240*(rows+NNZ), plus process RSS. Default limits 700000 rows and 6000000 NNZ (only explicit large AMGX expands). The 0.4 mm P3 experimental matrix has >6M NNZ, so default mixed GPU admission cannot accept it; P3 remains CPU-only offline.
6. Pure ordinary full-board / legacy quadtree heat has no general GPU dispatch. Actual mixed thermal can explicitly request cuDSS or AMGX; auto routes are CPU unless explicitly promoted/selected. Mixed geometry fallback can change the solver family. Electrical auto-fast deliberately prefers CPU for smart variable/enclosed/adaptive-step cases; only eligible bare/fixed-coefficient/fixed-step coupled paths may promote cuDSS. Legacy quadtree ampacity is explicitly unsupported by GPU (existing tests require this restriction).
7. Mixed ampacity previously discarded saved AMGX parameters and could choose cuDSS instead. The patched front end forwards the selected AMGX **only into supported mixed ampacity**, never enables legacy quadtree flags; when AMGX capability not ready, explicitly uses CPU with a recorded reason rather than substitute cuDSS. No native AMGX binary available, so native AMGX validation remains outstanding.
8. A single GPU session is currently retired at factor switches, even thermal↔electrical, and progressive stages may rebuild. These are potential costs, not independently verified causes in every project. Use per-physics calls, requested/actual, fallback logs and analysis/factor/solve timing to choose routes. Do not share stale numeric factors.

## Changes here

- `solver/electrical/cudss_backend.py`, `solver/adaptive/mixed_backend.py`: only mixed cuDSS opts into the same existing checked FP64 relative/roundoff standard and explicit signed residual balance. The full mixed caller continues to recheck the actual matrix. Legacy strict L1 unchanged; wrong solution and excessive total power imbalance are rejected by tests.
- `public/web/electrical-utils.js`: mixed ampacity preserves selected AMGX/large-board preference, fail closed if capability unavailable; unrelated legacy route remains disabled.
- `public/web/solver-choice.js`: display GPU request, typed fallback causes, and initial free/budget. Unknown archived exception text is not emitted in UI.
- Optional `PCB_THERMAL_GPU_MEMORY_PROFILE=balanced` environment-only experiment (not default or persistent user setting): dynamic reserve for nominal 8 GiB = 2048 MiB rather than 3072, max extra budget capped at min(4 GiB, one half of physical total, free minus reserve). Both selection and live Monitor use the same profile; preflight/margin/continuous NVML remain. Actual RTX small synthetic native solve passed with free 4558 MiB/reserve 2048/budget 2510/observed increase 122 MiB. This tests policy and device; it is not evidence of safe sustained 4 GiB use. No default or production settings changed.

## Validation and next work

```
python -B solver/verify_mixed_backend.py
python -B solver/verify_gpu_devices.py
python -B solver/verify_gpu_mixed_acceptance.py
# Optional current native runtime, authorized local board file:
python -B solver/verify_gpu_mixed_acceptance.py --board <local PCB2 archive>
node <existing tsx CLI> --test public/web/electrical-utils.test.ts public/web/solver-choice.test.ts
```

13 mixed backend tests, simulated CUDA/NVML/visibility/device selection/headroom/cleanup, targeted acceptance discrimination, and 87 relevant web tests pass. Native actual GPU verified as above.

Before merging: test actual native AMGX runtime/large-board profile; GUI entry parity for all three functions; real electrothermal and reverse-current board with changing conductivity, contact conditions, pulse time steps; repeated GPU factor/setup reuse with CPU matched reference; sustained VRAM admission and host-memory pressure; regular pure thermal GPU path as a separate supported design (not just forwarding flags); no lowering of physical accuracy guards. P3 independent-layer work is separate and not production-enabled.

