"""Builds the portable package of GartyMoE for Windows. Nothing is downloaded.

  python packaging/build_windows.py --engine <folder of llama-server.exe> --cuda <folder of cublas64_13.dll>

The package gets the running Python (3.10 or newer, with tkinter and numpy), the engine and the redistributable libraries of CUDA and Visual C++.
Visual Studio Build Tools compile the small launcher.
"""
from __future__ import annotations

import argparse
import compileall
import hashlib
import importlib.metadata
import os
import py_compile
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAG = f"{sys.version_info.major}{sys.version_info.minor}"
NO_LIB = {"test", "idlelib", "lib2to3", "ensurepip", "turtledemo", "site-packages", "__pycache__", "pydoc_data", "distutils", "venv", "sqlite3", "msilib"}
DLLS = {"_ctypes.pyd", "_bz2.pyd", "_lzma.pyd", "_decimal.pyd", "_multiprocessing.pyd", "_queue.pyd", "_socket.pyd", "_tkinter.pyd", "_uuid.pyd", "pyexpat.pyd", "_elementtree.pyd",
        "select.pyd", "unicodedata.pyd", "libffi-8.dll", "tcl86t.dll", "tk86t.dll", "zlib1.dll", "_overlapped.pyd", "_asyncio.pyd"}
ENGINE = ["llama-server.exe", "llama-fit-params.exe", "llama-gguf-split.exe"]


def icon(path: Path) -> None:
    """A grid of experts, the active ones in blue."""
    images = []
    for size in (16, 32, 48, 256):
        rows = []
        for y in range(size):
            row = bytearray(b"\0")
            for x in range(size):
                u, v = (x + 0.5) / size, (y + 0.5) / size
                dx, dy = max(abs(u - 0.5) - 0.32, 0), max(abs(v - 0.5) - 0.32, 0)
                if (dx * dx + dy * dy) ** 0.5 > 0.18:
                    row += b"\0\0\0\0"
                    continue
                cx, cy = min(3, max(0, int((u - 0.14) / 0.18))), min(3, max(0, int((v - 0.14) / 0.18)))
                near = ((u - 0.23 - 0.18 * cx) ** 2 + (v - 0.23 - 0.18 * cy) ** 2) ** 0.5 < 0.066
                active = (cx, cy) in {(1, 0), (2, 0), (0, 1), (0, 2), (2, 2), (3, 2), (1, 3), (2, 3), (3, 3)}
                row += bytes((94, 176, 255, 255) if near and active else (74, 84, 99, 255) if near else (22, 27, 34, 255))
            rows.append(bytes(row))

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        images.append((size, b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", size, size, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")))
    head, offset = struct.pack("<3H", 0, 1, len(images)), 6 + 16 * len(images)
    for size, data in images:
        head += struct.pack("<4B2H2I", size % 256, size % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.write_bytes(head + b"".join(d for _, d in images))


def vcvars() -> Path:
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    found = subprocess.run([str(finder), "-products", "*", "-sort", "-property", "installationPath"], capture_output=True, text=True, check=True).stdout.split("\n")
    for folder in found:
        path = Path(folder.strip()) / "VC/Auxiliary/Build/vcvars64.bat"
        if folder.strip() and path.is_file():
            return path
    raise SystemExit("aucun compilateur C++ de Visual Studio trouve")


def redist(vars_file: Path) -> list[Path]:
    base = vars_file.parents[2] / "Redist/MSVC"
    found = [p for d in sorted(base.glob("14.*"), key=lambda p: [int(x) for x in p.name.split(".")]) for p in d.glob("x64/Microsoft.VC*.*/*.dll")]
    return list({p.name.lower(): p for p in found if p.name.lower() in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll")}.values())


def compile_launchers(work: Path, version: str, vars_file: Path) -> None:
    icon(work / "gartymoe.ico")
    numbers = ",".join((version.split("-")[0].split(".") + ["0"])[:4])
    (work / "app.rc").write_text(f'''1 ICON "gartymoe.ico"
1 VERSIONINFO FILEVERSION {numbers} PRODUCTVERSION {numbers}
{{ BLOCK "StringFileInfo" {{ BLOCK "040904b0" {{ VALUE "ProductName", "GartyMoE" VALUE "FileDescription", "GartyMoE" VALUE "FileVersion", "{version}" VALUE "ProductVersion", "{version}" VALUE "CompanyName", "arty" VALUE "LegalCopyright", "Copyright (c) 2026 arty and GartyMoE contributors. MIT License" }} }}
BLOCK "VarFileInfo" {{ VALUE "Translation", 0x409, 1200 }} }}
''', encoding="ascii")
    source, base = HERE / "launcher.c", Path(sys.base_prefix)
    python = f'/DINTERPRETER /I"{base / "include"}"'
    link = f'/link /LIBPATH:"{base / "libs"}" python3.lib'
    script = work / "build.bat"
    script.write_text(f'''@echo off
call "{vars_file}" >nul || exit /b 1
cd /d "{work}" || exit /b 1
rc /nologo app.rc || exit /b 1
cl /nologo /utf-8 /O1 /MT /W3 /D_CRT_SECURE_NO_WARNINGS "{source}" app.res /Fe:GartyMoE.exe /link user32.lib /SUBSYSTEM:WINDOWS || exit /b 1
cl /nologo /utf-8 /O1 /MD /W3 {python} "{source}" app.res /Fe:gartymoe-ui.exe {link} /SUBSYSTEM:WINDOWS || exit /b 1
cl /nologo /utf-8 /O1 /MD /W3 /DCONSOLE {python} "{source}" app.res /Fe:gartymoe-cli.exe {link} /SUBSYSTEM:CONSOLE || exit /b 1
''', encoding="mbcs")
    subprocess.run(["cmd", "/c", str(script)], check=True)


def python_runtime(out: Path) -> None:
    base, lib = Path(sys.base_prefix), out / "Lib"
    out.mkdir(parents=True)
    shutil.copytree(base / "Lib", lib, ignore=lambda d, names: [n for n in names if n in NO_LIB or n.endswith(".pyc")])
    (out / "DLLs").mkdir()
    for p in (base / "DLLs").iterdir():
        if p.name in DLLS:
            shutil.copyfile(p, out / "DLLs" / p.name)
    for name in (f"python{TAG}.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copyfile(base / name, out / name)
    for name in ("tcl8.6", "tk8.6", "tcl8"):
        shutil.copytree(base / "tcl" / name, out / "tcl" / name, ignore=shutil.ignore_patterns("demos", "tzdata", "msgs"))
    import numpy
    site, packages = Path(numpy.__file__).parents[1], lib / "site-packages"
    skip = shutil.ignore_patterns("tests", "__pycache__", "*.lib", "*.a", "*.pyi", "f2py", "include", "_pyinstaller")
    shutil.copytree(site / "numpy", packages / "numpy", ignore=skip)
    if (site / "numpy.libs").is_dir():
        shutil.copytree(site / "numpy.libs", packages / "numpy.libs")
    # only these folders: neither the registry nor the variables of another Python
    (out / f"python{TAG}._pth").write_text("Lib\nDLLs\nLib\\site-packages\n..\\app\n", encoding="ascii")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--cuda", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from gartymoe import __version__ as version
    work, top = args.out / "work", args.out / "GartyMoE"
    for d in (work, top):
        shutil.rmtree(d, ignore_errors=True)
    work.mkdir(parents=True)
    v = top / "versions" / version
    vars_file = vcvars()
    compile_launchers(work, version, vars_file)
    python_runtime(v / "runtime")
    for name in ("gartymoe-ui.exe", "gartymoe-cli.exe"):
        shutil.copyfile(work / name, v / "runtime" / name)
    shutil.copytree(ROOT / "gartymoe", v / "app/gartymoe", ignore=shutil.ignore_patterns("__pycache__"))
    # the paths of this machine do not go into the compiled files
    if not compileall.compile_dir(v, quiet=1, stripdir=str(v), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH, workers=0):
        raise SystemExit("compilation Python incomplete")
    engine = v / "engine"
    engine.mkdir()
    for p in [args.engine / n for n in ENGINE] + sorted(q for q in args.engine.glob("*.dll") if "perplexity" not in q.name):
        shutil.copyfile(p, engine / p.name)
    for name in ("cublas64_13.dll", "cublasLt64_13.dll"):
        shutil.copyfile(args.cuda / name, engine / name)
    for p in redist(vars_file):
        shutil.copyfile(p, engine / p.name)
    licenses = v / "licenses"
    shutil.copytree(ROOT / "licenses", licenses)
    shutil.copyfile(ROOT / "LICENSE", licenses / "GartyMoE.txt")
    shutil.copyfile(ROOT / "THIRD-PARTY.md", licenses / "THIRD-PARTY.md")
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", licenses / "Python.txt")
    for i, f in enumerate(f for f in importlib.metadata.files("numpy") or [] if ".dist-info/licenses/" in f.as_posix() or f.name == "LICENSE.txt"):
        shutil.copyfile(f.locate(), licenses / f"numpy-{i}.txt")
    shutil.copyfile(args.cuda.parents[1] / "EULA.txt", licenses / "NVIDIA-CUDA-EULA.txt")
    # every program must start without the tools of this machine: a missing DLL stops the build here
    system = os.environ["SystemRoot"]
    clean = {"SystemRoot": system, "TEMP": os.environ["TEMP"], "PATH": f"{system}\\System32"}
    for command in [[engine / n, "--list-devices" if n == "llama-server.exe" else "--help"] for n in ENGINE] + [[v / "runtime/gartymoe-cli.exe", "-m", "gartymoe", "--version"]]:
        r = subprocess.run(list(map(str, command)), env=clean, capture_output=True, timeout=120)
        if r.returncode:
            raise SystemExit(f"{command[0].name} ne demarre pas dans le paquet : code {r.returncode & 0xffffffff:#x}")
    files = sorted(p for p in v.rglob("*") if p.is_file())
    with open(v / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as f:
        for p in files:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(v).as_posix()}\n")
    shutil.copyfile(work / "GartyMoE.exe", top / "GartyMoE.exe")
    (top / "current.txt").write_text(version + "\n", encoding="ascii")
    for name in ("README.txt", "LISEZMOI.txt"):
        shutil.copyfile(HERE / name, top / name)
    (top / "gartymoe.cmd").write_text('@echo off\r\nsetlocal\r\nset /p V=<"%~dp0current.txt"\r\n"%~dp0versions\\%V%\\runtime\\gartymoe-cli.exe" -m gartymoe %*\r\n', encoding="ascii", newline="")
    print(f"{sum(p.stat().st_size for p in top.rglob('*') if p.is_file()) / 2**20:.0f} Mio, {len(files)} fichiers dans {top}")
    if not args.no_zip:
        path = args.out / f"GartyMoE-{version}-windows-x64-cuda.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in sorted(top.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(args.out))
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        path.with_name(path.name + ".sha256").write_text(f"{h.hexdigest()}  {path.name}\n", encoding="ascii", newline="\n")
        print(f"{path.name} : {path.stat().st_size / 2**20:.0f} Mio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
