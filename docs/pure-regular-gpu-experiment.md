# Explicit pure regular GPU prototype (cloud continuation)

The old GPU path for a pure ordinary-grid thermal calculation is not merely
a memory fallback: it is absent. Mixed thermal paths already support explicit
GPU. This independent follow-up adds an explicit opt-in for native cuDSS
`pure_thermal_backend: "cudss"` on a regular, fixed-coefficient, bare thermal
board in load mode, steady or pulse. Default CPU behavior is unchanged.
An experimental pure regular device selector is separate from the mixed backend selector; default CPU remains unchanged. Native acceptance remains outstanding. Unsupported/requested/actual status appears in the pure thermal result diagnostic.

The existing linear thermal factor entry point routes the *same* assembled
physical K and C/dt matrix through checked Backend.factor; the returned
temperature still uses the entire existing engine packing and energy
calculation. A new owned Backend is closed even on failure. GPU failure
falls through the existing checked CPU routes against the same physical
matrix. Unsupported explicit requests get a diagnostic `eligible: false`
with a reason, not a fraudulent GPU success. Reject/leave CPU for coupled
electric heat, mixed/grid-adaptive, local observer, unit modes, nonlinear
coefficients, enclosure, packages/contacts, reduction or unexpected border.

Cloud portable mock GPU tests use the real engine entry for steady/pulse,
compare probe curves and temperature outputs, verify unsupported mode
never opens CUDA, and validate GPU failure fallback plus cleanup.

Native GPU acceptance pending on Windows:
```
python -B solver/verify_pure_regular_native.py
```
Use the trusted packaged runtime and combine with the independently
validated mixed cuDSS residual consistency patch (local GPU audit 1f80091).
Report actual CPU/GPU path, timing, field/probe differences, and guard
reasons. If one of these paths chooses CPU or fails accuracy checks, reject
as a GPU acceptance. Native GPU unavailable in this cloud session.
