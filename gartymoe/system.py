"""What depends on the operating system or on the installation: folders, engine, and the reasons why the engine cannot run."""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

MIN_DRIVER = 580  # first NVIDIA driver branch for CUDA 13
WINDOWS = os.name == "nt"
FLAGS = subprocess.CREATE_NO_WINDOW if WINDOWS else 0


def data_folder() -> Path:
    """Profiles, results and settings of the user. An update never touches it."""
    if os.environ.get("GARTYMOE_DATA"):
        return Path(os.environ["GARTYMOE_DATA"])
    if WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") / "GartyMoE"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "gartymoe"


def engine_path(path: str | Path) -> str:
    """Path given to the engine in a variable: on Windows it reads them in the character set of the system, a name outside of it needs its short form."""
    path = Path(path).resolve()
    if not WINDOWS:
        return str(path)
    try:
        str(path).encode("mbcs", "strict")
        return str(path)
    except UnicodeEncodeError:
        buffer = ctypes.create_unicode_buffer(1024)
        size = ctypes.windll.kernel32.GetShortPathNameW(str(path.parent), buffer, len(buffer))
        short = Path(buffer.value if 0 < size < len(buffer) else path.parent) / path.name
        try:
            str(short).encode("mbcs", "strict")
        except UnicodeEncodeError:
            raise OSError(f"le moteur ne sait pas lire ce dossier, choisissez-en un sans caractères spéciaux : {path.parent}") from None
        return str(short)


def default_server() -> str:
    """The engine delivered with the application, or the one compiled beside it."""
    here, exe = Path(__file__).resolve(), "llama-server.exe" if WINDOWS else "llama-server"
    beside, checkout = here.parents[2], here.parents[1]
    for folder in (beside / "engine", checkout / "engine/llama.cpp/build/bin/Release", checkout / "engine/llama.cpp/build/bin", beside / "engine/build/bin/Release", beside / "engine/build/bin"):
        if (folder / exe).is_file():
            return str(folder / exe)
    return ""


def nvidia_driver() -> str | None:
    """Version of the driver, None without an NVIDIA driver."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], stdin=subprocess.DEVNULL, capture_output=True, timeout=15, creationflags=FLAGS)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(rb"^(\d+[\d.]*)", r.stdout, re.M)
    return m[1].decode() if m and r.returncode == 0 else None


def has_avx2() -> bool:
    try:
        if WINDOWS:
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        return sys.platform != "linux" or " avx2 " in Path("/proc/cpuinfo").read_text()
    except (OSError, AttributeError):
        return True  # unknown: let the engine try


def why_no_gpu(driver: str | None) -> str:
    """For the user, when the engine finds no GPU."""
    if driver is None:
        return ("Aucun pilote NVIDIA trouvé. GartyMoE a besoin d'une carte NVIDIA GeForce GTX 16, RTX 20 ou plus récente, "
                f"avec le pilote {MIN_DRIVER} ou plus récent (à télécharger sur nvidia.com).")
    if int(driver.split(".")[0]) < MIN_DRIVER:
        return f"Le pilote NVIDIA {driver} est trop ancien. Installez la version {MIN_DRIVER} ou une plus récente depuis nvidia.com, puis redémarrez le PC."
    return "Le pilote NVIDIA est présent, mais aucune carte compatible n'a été trouvée. Il faut une GeForce GTX 16, RTX 20 ou plus récente."


def why_engine_failed(code: int | None) -> str:
    """For the user, when the engine does not even start. Windows gives the reason in the exit code."""
    if not has_avx2():
        return "Le processeur ne gère pas AVX2, nécessaire au moteur (processeurs d'environ 2013 et après)."
    code = None if code is None else code & 0xFFFFFFFF
    if code == 0xC0000135:
        return "Il manque un fichier du moteur, peut-être retiré par l'antivirus. Extrayez de nouveau GartyMoE en entier."
    if code == 0xC000001D or code == (-4 & 0xFFFFFFFF):
        return "Le moteur utilise une instruction que ce processeur ne connaît pas."
    return "Le moteur ne démarre pas" + ("." if code is None else f" (code {code:#x}).")
