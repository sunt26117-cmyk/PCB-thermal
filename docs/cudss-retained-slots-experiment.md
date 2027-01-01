# Opt-in mixed cuDSS slot retention (cloud continuation)
Base 66656ab. This is the next experiment after the Windows local GPU audit branch
`1f80091`, which is saved on the laptop and **has not been merged into this cloud checkout**.
No native NVIDIA validation is possible in this Linux execution environment. Do not
merge or enable the new route by default based on the portable tests alone.

The measured Windows mixed real-board coupled run did 13 thermal and 28 electrical
cuDSS solves, all valid but with repeated factor builds, because the existing
Backend tears down the GPU session on factor switching. The two physics operators
need independently owned, numerically exact matrix slots.

The opt-in `retain_cudss_slots=True` in a mixed Backend's configuration:
- one cuDSS Session shares the physical GPU monitor and budget;
- at most two named slots, one for thermal and one for electrical;
- comparison of the complete canonical CSR graph; a changed graph disposes that slot;
- existing Slot.solve compares numerical data, refactorizes changed data, and
  otherwise reuses the factor, never an old temperature;
- ordinary checked successful factor close can retain the slot until Backend.close;
  a failure or caller-side residual rejection discards the session;
- current host admission stays active, and when the optional other slot blocks
  memory, it is evicted before a single checked retry of the very same RHS;
- AMGX and legacy main/probe APIs are unchanged, default route unchanged.

Portable tests:
```
python -B solver/verify_mixed_backend.py
python -B solver/verify_cudss_retained_slots.py
```
Native acceptance once the laptop has reconnected, after combining with the
locally validated mixed GPU residual-consistency fix:
```
python -B solver/verify_cudss_retained_native.py
```
Set the previously verified native runtime environment, choose the same known
physical RTX device, and keep both VRAM/host admission checks and the mixed
true residual/energy checks. Then test public BLDC and local PCB2 coupled and
ampacity in the actual engine path, comparing both same-model CPU and old/new
GPU routes. Only report GPU speedup from actual hardware timings. A test
where the old GPU route rejects a correct solution is not a same-backend
performance comparison.

These changes are local cloud work, not a push or default production dispatch.
