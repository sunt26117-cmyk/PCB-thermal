# Optional Windows x64 AMGCL initial guess

This product includes Kratos Multi-Physics technology.

Use Git, Visual Studio 2022 Community with x64 C++ tools, and x64 Python
3.10+ for the standalone smoke test. From desktop/amgcl in PowerShell run

    .\build.cmd
    python smoke.py

The first build fetches [AMGCL](https://github.com/ddemidov/amgcl)
at commit 99a44ca31adb3434c043e35838d824e642b77de5. Subsequent builds can
reuse the local checkout offline. The script checks HEAD and tracked headers.
Use a clean, trusted directory. The checkout and generated binaries stay local.
The smoke test uses ctypes with a 400-row SPD system and checks true residuals
at one and two threads. See amg_cpu.h for the C ABI.

## Numerical checks

Compile `verify_kernels.cpp` with the same include path, C++17, OpenMP and
precise floating-point flags as the DLL, omitting `/LD`. The standalone test
compares 18,000 row sums with the pinned AMGCL implementation. It exercises
unaligned vectors, empty and uneven thread partitions and an exact 64-bit
integer reference for the compensated FP64 inner product. The Windows x64
build uses SSE2 without requiring AVX. The inner product changes summation
order. Acceptance still uses the true residual of the current operator.

## Low-memory pre-pulse solve

The optional `solve_diagonal_steady` export uses OpenMP Jacobi PCG on a
grounded thermal graph. It checks exact symmetry and certifies positivity
without adding an artificial transient mass. The Python caller checks the
true residual and net balance against the original CSR or CSC matrix.
Pre-pulse solves keep their own thread samples and counters. Older builds
without this export continue to use the standard CPU fallback.

Run these checks from the repository root after building the DLL.

    $env:PCB_THERMAL_NATIVE_64BIT = '1'
    desktop\.venv\Scripts\python.exe -B solver\verify_steady_diagonal_kernel.py --dll desktop\amgcl\amg_cpu.dll
    desktop\.venv\Scripts\python.exe -B solver\verify_pre_steady_diagonal.py --dll desktop\amgcl\amg_cpu.dll

## Optional desktop packaging

After successful tests, from desktop/amgcl in the same PowerShell session run

    $env:PCB_THERMAL_AMGCL_ROOT = (Get-Location).Path
    $env:PCB_THERMAL_BUNDLE_AMGCL = '1'
    Set-Location ..
    .\build_exe.bat

The root may instead be another trusted absolute directory containing
amg_cpu.dll built from these sources. The spec places it under
`sys._MEIPASS/amgcl/` and places LICENSE.md and NOTICES.txt under
`licenses/amgcl/`. Ship both notices with the distribution documentation.
Unset PCB_THERMAL_BUNDLE_AMGCL to return to the default build. Packaging
controls availability only.

The /MD /openmp build depends on the x64 Microsoft VC++ runtime and
VCOMP140.DLL. Provision a compatible Microsoft x64 redistributable on the
target through its official installer. Verify the dependencies listed by
`dumpbin /dependents amg_cpu.dll` are available to the Windows DLL loader
on the target. The spec excludes auto-collected vcomp140.dll for this build.
Do not copy runtime files from the build host. Verify redistribution rights
before distributing Microsoft components.

## Calling contract

- create accepts a full SPD matrix, 0-based int32 CSR, sorted unique columns per
  row, finite FP64 values, n > 0, and 1 to 64 threads. Caller guarantees SPD,
  buffer sizes and index ranges representable in int32, including the input
  nonzero count. Internal CSR row offsets use 64-bit ptrdiff_t. Input is copied during setup. NULL signals failure.
- solve uses disjoint contiguous FP64 buffers of length n. Initialize x with
  zeros or a warm start. Reuse the handle serially for new right-hand sides.
  Return values are PCG iterations, -1 for invalid arguments, -2 for a
  nonfinite solver error, and -3 for caught exceptions. Check the true
  residual separately, especially on return of 5000. The recursive residual
  threshold is max(1e-11 * norm(rhs), 1e-14).
- `last_kernel_threads()` reports the minimum size observed in iterative
  preconditioner work on the caller's last accepted native solve. It returns
  zero when the initial guess sufficed, the solve failed, or no such region
  ran. Python counts a sample only after the true residual passes. Older DLLs
  exporting just `last_team_threads` cannot provide this measurement.
- destroy releases a handle exactly once. NULL is accepted.

## Preconditioner

Setup allows at most 12 levels. After setup, the wrapper sums exact level
nonzero counts from the pinned AMGCL report and rejects a total above four
times the input nonzeros. An unrecognized report also fails setup. This
check cannot bound peak memory during setup. Recheck the report format when
upgrading AMGCL.

One fixed zero-start smoothed-aggregation V-cycle uses restriction P^T,
Galerkin coarse matrices and a direct skyline solve at up to 256 rows.
The same Jacobi step S = omega D^-1 is applied before and after correction.
Each level sets omega = (4/3) / ||D^-1 A||_infinity. For SPD A this bounds
omega times the scaled spectral radius by 4/3, so 2S - SAS is SPD. The
coarse term (I - SA) P Bc P^T (I - AS) is positive semidefinite for SPD Bc.
This assumes full-rank transfer and nonsingular coarse matrices. AMGCL can
fall back to paired smoothing if aggregation stops early.
