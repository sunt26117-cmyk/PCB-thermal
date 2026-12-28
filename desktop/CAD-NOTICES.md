# Optional CAD runtime

Local Windows assemblies use cadquery-ocp-novtk 7.9.3.1.1 and its matching proxy.
CAD is opt-in and uses CPython 3.12 x64 on Windows. The wheel metadata is
included under `cad/` in CAD-enabled EXEs.

## Source and Windows EXE Kit

Run the following PowerShell commands from `desktop/` in the source checkout
or from the extracted Windows EXE Kit root. Use a `python` command and an
existing `.venv`, if present, that both use CPython 3.12 x64.

To run the desktop app from source with CAD, install the optional wheel into
the same `.venv` as the desktop dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cad.txt
.\run_native.bat
```

To build the standard EXE with CAD, install the wheel into a separate trusted
directory and set `PCB_THERMAL_CAD_ROOT` for the build:

```powershell
python -m pip install --target .cad-runtime -r requirements-cad.txt
$env:PCB_THERMAL_CAD_ROOT = (Resolve-Path .cad-runtime).Path
try { .\build_exe.bat } finally { Remove-Item Env:PCB_THERMAL_CAD_ROOT }
```

For the `light` or `full` variant, run `scripts/package-windows.py` from the
checkout or Kit root with the desktop build environment's Python and pass
`--cad-root` with that same directory. Both variants require `--amgcl-root`
pointing to a trusted directory containing `amg_cpu.dll`. The `full` variant
also requires `--cuda-root`. The Kit includes the packaging script and AMGCL
notices. Supply the optional native runtimes separately.

## Third-party sources and notices

- OCP bindings and build sources https://github.com/CadQuery/OCP
- Binary package https://pypi.org/project/cadquery-ocp-novtk/7.9.3.1.1/
- Open CASCADE Technology sources https://github.com/Open-Cascade-SAS/OCCT
- OCCT licensing and exception https://occt3d.com/dev/doc/overview/html/occt_public_license.html

This optional runtime includes additional third-party libraries. The wheel's
metadata alone does not constitute a complete redistribution notice.
Review native dependency notices and source availability before redistribution.
