"""Reproduce the local Windows x64 AMGX 2.5.0 build. See docs/amgx-build.md."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

COMMIT = "cc1cebdbb32b14d33762d4ddabcb2e23c1669f47"
AMGX_SHA = "622cf80bb30d6adf701c9e7587053dc1679043f6b4de9468d75a9e6cfb380601"
CUDA_URL = "https://developer.download.nvidia.com/compute/cuda/redist/"
CUDA_SHA = "8335301010b0023ee1ff61eb11e2600ca62002d76780de4089011ad77e0c7630"
PACKAGES = ("cuda_nvcc", "cuda_cccl", "cuda_cudart", "cuda_nvtx", "libcublas",
            "libcurand", "libcusparse", "libcusolver", "libnvjitlink")
TOOLS = """\
cmake==3.31.6 --hash=sha256:bbaed969cef3c427f4f17591feb28db4ae595e3a4bbd45cb35522cee14df6a32
ninja==1.11.1.4 --hash=sha256:4617b3c12ff64b611a7d93fd9e378275512bb36eff8babff7c83f5116b4f8d66
"""


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path, url, expected):
    if path.exists() and sha256(path) == expected:
        return
    part = path.with_suffix(".part")
    subprocess.run(["curl.exe", "-q", "-fsSL", "--retry", "3", "-o", part, url], check=True)
    if sha256(part) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    part.replace(path)


def restrict_to_real():
    """Match the real-only template macro where upstream explicitly names complex types."""
    source = Path("src/src")
    for name in ("amg", "cycles/cg_cycle", "cycles/cg_flex_cycle",
                 "cycles/f_cycle", "cycles/v_cycle", "cycles/w_cycle"):
        file = source / (name + ".cu")
        text, count = re.subn(r"^template class \w+<AMGX_vec(?:Double)?Complex,.*?;$",
                              "", file.read_text(encoding="utf-8"), flags=re.MULTILINE)
        if count != 3:
            raise ValueError(f"Unexpected complex instantiations in {file}")
        file.write_text(text, encoding="utf-8", newline="\n")
    # Reject Matrix Market conversions that would instantiate complex host matrices.
    file = source / "readers.cu"
    text = file.read_text(encoding="utf-8")
    start = text.index("        // read system as complex valued system")
    end = text.index("        return true;", start)
    text = (text[:start] + '        FatalError("Complex conversion unavailable in real-only build", AMGX_ERR_IO);\n'
            + "        return false;" + text[end + len("        return true;"):])
    file.write_text(text, encoding="utf-8", newline="\n")


def prepare():
    download(Path("amgx.tar.gz"), "https://codeload.github.com/NVIDIA/AMGX/tar.gz/" + COMMIT, AMGX_SHA)
    download(Path("cuda.json"), CUDA_URL + "redistrib_12.9.1.json", CUDA_SHA)
    manifest = json.loads(Path("cuda.json").read_bytes())

    def fetch(name):
        item = manifest[name]["windows-x86_64"]
        download(Path(name + ".zip"), CUDA_URL + item["relative_path"], item["sha256"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, PACKAGES))

    for name in PACKAGES:
        with zipfile.ZipFile(name + ".zip") as archive:
            for member in archive.infolist():
                # NVIDIA component archives each have a different top-level folder.
                if member.is_dir():
                    continue
                member.filename = member.filename.split("/", 1)[1]
                if member.filename == "LICENSE":
                    member.filename = name + ".LICENSE"
                archive.extract(member, "cuda")
    Path("src").mkdir(exist_ok=True)
    subprocess.run(["tar.exe", "-xf", "amgx.tar.gz", "--strip-components", "1", "-C", "src"], check=True)
    restrict_to_real()
    Path("requirements.txt").write_text(TOOLS, encoding="ascii")
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check",
                    "install", "--no-cache-dir",
                    "--only-binary=:all:", "--require-hashes", "--no-deps", "--target", "tools",
                    "-r", "requirements.txt"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Dedicated empty build folder outside the checkout")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--configure-only", action="store_true")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize < 2**32 or sys.version_info < (3, 11):
        parser.error("Requires 64-bit Python 3.11+ on Windows")
    root = args.root.resolve()
    smoke = Path(__file__).resolve().with_name("amgx_smoke.cpp")
    if args.jobs < 1 or any(c.isspace() for c in str(root)) or root.is_relative_to(smoke.parents[1]):
        parser.error("Use positive --jobs and a path outside the repository without spaces")
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([vswhere, "-latest", "-products", "*", "-version", "[17,18)",
                                  "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                  "-property", "installationPath", "-utf8"], encoding="utf-8").strip()
    if not vs:
        parser.error("Visual Studio 2022 with x64 C++ tools required")
    root.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    marker = Path(".amgx-build")
    if any(root.iterdir()) and (not marker.exists() or marker.read_text() != COMMIT):
        parser.error("Choose an empty build folder or a previous build from this script")
    marker.write_text(COMMIT)
    Path("tmp").mkdir(exist_ok=True)
    os.environ["TEMP"] = os.environ["TMP"] = str(root / "tmp")
    if not Path(".prepared-real-v1").exists():
        prepare()
        Path(".prepared-real-v1").touch()
    # Keep all real-valued specializations, including internal single-precision helpers.
    header = Path("real_only.h")
    if not header.exists():
        header.write_text('#include "src/include/amgx_config.h"\n'
                          '#undef AMGX_FORCOMPLEX_BUILDS\n'
                          '#define AMGX_FORCOMPLEX_BUILDS(M)\n', encoding="ascii")
    shutil.copyfile(smoke, "amgx_smoke.cpp")
    env = dict(os.environ, VSROOT=vs, JOBS=str(args.jobs), HEADER=header.resolve().as_posix())
    Path("run.cmd").write_text(r"""@echo off
setlocal
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set "CUDA_PATH=%CD%\cuda"
set "CUDACXX="
set "CUDAHOSTCXX="
set "PATH=%CD%\tools\cmake\data\bin;%CD%\tools\bin;%CUDA_PATH%\bin;%PATH%"
set "VSLANG=1033"
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real ^
  -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DCUDAToolkit_ROOT="%CUDA_PATH%" ^
  -DCMAKE_CUDA_STANDARD=17 -DCMAKE_NO_MPI=ON -DCMAKE_DISABLE_FIND_PACKAGE_MPI=ON ^
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DAMGX_INCLUDE_EXTERNAL=ON ^
  -DCMAKE_CUDA_FLAGS="-Xcompiler=/utf-8 --pre-include=%HEADER%" || exit /b 1
if "%1"=="configure" exit /b 0
ninja -C build -j%JOBS% amgxsh || exit /b 1
copy /y build\amgxsh.dll cuda\bin\amgxsh.dll >nul || exit /b 1
dumpbin /dependents cuda\bin\amgxsh.dll || exit /b 1
cl /nologo /EHsc /std:c++17 /MD /W4 /I src\include amgx_smoke.cpp build\amgxsh.lib /Fe:cuda\bin\amgx_smoke.exe || exit /b 1
cuda\bin\amgx_smoke.exe
exit /b %errorlevel%
""", encoding="ascii")
    subprocess.run(["cmd.exe", "/d", "/c", "run.cmd", "configure" if args.configure_only else "build"],
                   env=env, check=True)


if __name__ == "__main__":
    main()
