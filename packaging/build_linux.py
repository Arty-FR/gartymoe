"""Builds the AppImage of GartyMoE for Linux. Nothing is downloaded.

  <python>/bin/python3 packaging/build_linux.py --engine <folder of llama-server> --cuda <CUDA toolkit> --tool <appimagetool> --runtime <type2 runtime>

Run it with the Python that goes into the package: a python-build-standalone "install_only_stripped", with numpy installed in it.
The AppImage needs a glibc at least as recent as the one of the system that compiled the engine.
"""
from __future__ import annotations

import argparse
import compileall
import hashlib
import importlib.metadata
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAG = f"python{sys.version_info.major}.{sys.version_info.minor}"
ENGINE = ["llama-server", "llama-fit-params", "llama-gguf-split"]
NO_LIB = {"test", "idlelib", "lib2to3", "ensurepip", "turtledemo", "site-packages", "__pycache__", "pydoc_data", "distutils", "venv", "sqlite3"}
APPRUN = '''#!/bin/sh
here=$(dirname "$(readlink -f "$0")")
for v in "$here"/versions/*; do :; done
exec "$v/runtime/bin/python3" -I -m gartymoe.appimage "$here" "$@"
'''


def python_runtime(out: Path) -> None:
    base = Path(sys.base_prefix)
    lib, packages = out / "lib", out / "lib" / TAG / "site-packages"
    shutil.copytree(base / "lib" / TAG, lib / TAG, ignore=lambda d, names: [n for n in names if n in NO_LIB or n.endswith(".pyc") or n.startswith("config-")])
    for p in (base / "lib").iterdir():
        if p.is_file() and ".so" in p.name:
            shutil.copy2(p, lib / p.name, follow_symlinks=False)
        elif p.is_dir() and p.name[:3] in ("tcl", "tk8", "tk9"):
            shutil.copytree(p, lib / p.name, ignore=shutil.ignore_patterns("demos", "tzdata", "msgs"))
    (out / "bin").mkdir()
    shutil.copy2(base / "bin" / TAG, out / "bin/python3")
    import numpy
    site = Path(numpy.__file__).parents[1]
    shutil.copytree(site / "numpy", packages / "numpy", ignore=shutil.ignore_patterns("tests", "__pycache__", "*.a", "*.pyi", "f2py", "include", "_pyinstaller"))
    if (site / "numpy.libs").is_dir():
        shutil.copytree(site / "numpy.libs", packages / "numpy.libs")
    (packages / "gartymoe.pth").write_text("../../../../app\n", encoding="ascii")  # with -I, the only folder outside of the runtime


def libraries(path: Path) -> dict[str, str]:
    """name -> file, as the dynamic loader finds them."""
    text = subprocess.run(["ldd", str(path)], capture_output=True, text=True).stdout
    return {name.strip(): found.split(" (")[0].strip() for name, sep, found in (line.partition("=>") for line in text.splitlines()) if sep}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--engine", "--cuda", "--tool", "--runtime"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from gartymoe import __version__ as version
    from build_windows import icon
    top = args.out / "GartyMoE.AppDir"
    shutil.rmtree(top, ignore_errors=True)
    v = top / "versions" / version
    python_runtime(v / "runtime")
    shutil.copytree(ROOT / "gartymoe", v / "app/gartymoe", ignore=shutil.ignore_patterns("__pycache__"))
    if not compileall.compile_dir(v, quiet=1, stripdir=str(v), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH, workers=0):
        raise SystemExit("compilation Python incomplete")
    engine = v / "engine"
    engine.mkdir()
    for name in ENGINE:
        shutil.copy2(args.engine / name, engine / name)
    # one file for each library, under the name that the loader asks for
    for p in sorted(args.engine.glob("lib*.so")):
        text = subprocess.run(["readelf", "-d", str(p)], capture_output=True, text=True, check=True).stdout
        soname = text.partition("soname: [")[2].partition("]")[0] or p.name
        shutil.copy2(p.resolve(), engine / soname)
    for pattern in ("libcublas.so.*", "libcublasLt.so.*", "libcudart.so.*"):
        p = min((args.cuda / "lib").glob(pattern), key=lambda p: len(p.name))
        shutil.copy2(p.resolve(), engine / p.name)
    gomp = subprocess.run(["gcc", "-print-file-name=libgomp.so.1"], capture_output=True, text=True, check=True).stdout.strip()
    shutil.copy2(Path(gomp).resolve(), engine / "libgomp.so.1")
    for p in engine.glob("libcu*"):
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", str(p)], check=True)
    licenses = v / "licenses"
    shutil.copytree(ROOT / "licenses", licenses)
    shutil.copyfile(ROOT / "LICENSE", licenses / "GartyMoE.txt")
    shutil.copyfile(ROOT / "THIRD-PARTY.md", licenses / "THIRD-PARTY.md")
    shutil.copyfile(Path(sys.base_prefix) / "lib" / TAG / "LICENSE.txt", licenses / "Python.txt")
    for i, f in enumerate(f for f in importlib.metadata.files("numpy") or [] if ".dist-info/licenses/" in f.as_posix() or f.name == "LICENSE.txt"):
        shutil.copyfile(f.locate(), licenses / f"numpy-{i}.txt")
    shutil.copyfile(args.cuda / "LICENSE", licenses / "NVIDIA-CUDA-EULA.txt")
    for p in v.rglob("*"):  # a drive of Windows gives every right to every file
        if p.is_file() and not p.is_symlink():
            p.chmod(0o755 if p.parent in (engine, v / "runtime/bin") else 0o644)
    # every program must start without the tools of this machine
    clean = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/"), "LD_LIBRARY_PATH": "/usr/lib/wsl/lib"}
    for command in [[engine / n, "--list-devices" if n == "llama-server" else "--help"] for n in ENGINE] + [[v / "runtime/bin/python3", "-I", "-m", "gartymoe", "--version"]]:
        r = subprocess.run(list(map(str, command)), env=clean, capture_output=True, timeout=120)
        if r.returncode:
            raise SystemExit(f"{command[0].name} ne demarre pas dans le paquet : code {r.returncode}\n{r.stderr.decode()[-800:]}")
    for p in sorted(engine.iterdir()):
        for name, found in libraries(p).items():
            if (engine / name).exists() and not found.startswith(str(engine)):
                raise SystemExit(f"{p.name} prend {name} hors du paquet : {found}")
    files = sorted(p for p in v.rglob("*") if p.is_file())
    with open(v / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as f:
        for p in files:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(v).as_posix()}\n")
    icon(top / "gartymoe.ico")
    data = (top / "gartymoe.ico").read_bytes()
    (top / "gartymoe.png").write_bytes(data[data.rindex(b"\x89PNG"):])  # the last one is the largest
    (top / "gartymoe.ico").unlink()
    (top / "AppRun").write_text(APPRUN, encoding="ascii", newline="\n")
    (top / "AppRun").chmod(0o755)
    (top / "gartymoe.desktop").write_text("[Desktop Entry]\nType=Application\nName=GartyMoE\nComment=Smarter expert placement. Faster local AI.\nExec=gartymoe\nIcon=gartymoe\nCategories=Utility;\n", encoding="ascii", newline="\n")
    print(f"{sum(p.stat().st_size for p in files) / 2**20:.0f} Mio, {len(files)} fichiers")
    path = args.out / f"GartyMoE-{version}-linux-x64-cuda.AppImage"
    path.unlink(missing_ok=True)
    env = {**os.environ, "ARCH": "x86_64", "APPIMAGE_EXTRACT_AND_RUN": "1"}
    subprocess.run([str(args.tool), "--no-appstream", "--comp", "zstd", "--runtime-file", str(args.runtime), str(top), str(path)], env=env, check=True)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    path.with_name(path.name + ".sha256").write_text(f"{h.hexdigest()}  {path.name}\n", encoding="ascii", newline="\n")
    print(f"{path.name} : {path.stat().st_size / 2**20:.0f} Mio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
