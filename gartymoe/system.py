"""What depends on the operating system or on the installation: folders, engine, and the reasons why the engine cannot run."""
from __future__ import annotations

import ctypes
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

from .i18n import tr

MIN_DRIVER = 580  # first NVIDIA driver branch for CUDA 13
WINDOWS = os.name == "nt"
FLAGS = subprocess.CREATE_NO_WINDOW if WINDOWS else 0


def lan_address() -> str:
    """Address of this machine on its local network, empty without a network. A UDP socket sends nothing when it connects."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # reserved for documentation: only the route is looked up
            address = s.getsockname()[0]
        except OSError:
            return ""
    return "" if address.startswith(("127.", "0.")) else address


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
            raise OSError(tr(f"le moteur ne sait pas lire ce dossier, choisissez-en un sans caractères spéciaux : {path.parent}", f"the engine cannot read this folder, choose one without special characters: {path.parent}")) from None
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
        return (tr("Aucun pilote NVIDIA trouvé. GartyMoE a besoin d'une carte NVIDIA GeForce GTX 16, RTX 20 ou plus récente, "
                f"avec le pilote {MIN_DRIVER} ou plus récent (à télécharger sur nvidia.com).", "No NVIDIA driver found. GartyMoE needs an NVIDIA GeForce GTX 16, RTX 20 or newer, "
                f"with driver {MIN_DRIVER} or newer (download it from nvidia.com)."))
    if int(driver.split(".")[0]) < MIN_DRIVER:
        return tr(f"Le pilote NVIDIA {driver} est trop ancien. Installez la version {MIN_DRIVER} ou une plus récente depuis nvidia.com, puis redémarrez le PC.", f"The NVIDIA driver {driver} is too old. Install version {MIN_DRIVER} or a newer one from nvidia.com, then restart the PC.")
    return tr("Le pilote NVIDIA est présent, mais aucune carte compatible n'a été trouvée. Il faut une GeForce GTX 16, RTX 20 ou plus récente.", "The NVIDIA driver is present, but no compatible card was found. A GeForce GTX 16, RTX 20 or newer is needed.")


def why_engine_failed(code: int | None) -> str:
    """For the user, when the engine does not even start. Windows gives the reason in the exit code."""
    if not has_avx2():
        return tr("Le processeur ne gère pas AVX2, nécessaire au moteur (processeurs d'environ 2013 et après).", "The processor does not support AVX2, which the engine needs (processors from about 2013 and later).")
    code = None if code is None else code & 0xFFFFFFFF
    if code == 0xC0000135:
        return tr("Il manque un fichier du moteur, peut-être retiré par l'antivirus. Extrayez de nouveau GartyMoE en entier.", "A file of the engine is missing, perhaps removed by the antivirus. Extract all of GartyMoE again.")
    if code == 0xC000001D or code == (-4 & 0xFFFFFFFF):
        return tr("Le moteur utilise une instruction que ce processeur ne connaît pas.", "The engine uses an instruction that this processor does not know.")
    return tr("Le moteur ne démarre pas", "The engine does not start") + ("." if code is None else f" (code {code:#x}).")
