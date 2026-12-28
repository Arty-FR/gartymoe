"""What depends on the operating system or on the installation: folders, engine, and the reasons why the engine cannot run."""
from __future__ import annotations

import ctypes
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

from .i18n import tr

WINDOWS = os.name == "nt"
MIN_DRIVER = 580 if WINDOWS else 570  # first NVIDIA driver branch for CUDA 13, for CUDA 12.8 in the Linux package
CARDS = "GTX 16, RTX 20" if WINDOWS else "GTX 10"
MIN_GLIBC = (2, 35)  # system on which the Linux package is compiled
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
        m = re.search(rb"^(\d+[\d.]*)", r.stdout, re.M) if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        m = None
    if not m and not WINDOWS:  # nvidia-smi is a separate package on some systems
        try:
            m = re.search(rb"Kernel Module.*?\s(\d+[\d.]+)\s", Path("/proc/driver/nvidia/version").read_bytes())
        except OSError:
            return None
    return m[1].decode() if m else None


def has_avx2() -> bool:
    try:
        if WINDOWS:
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        return sys.platform != "linux" or " avx2 " in Path("/proc/cpuinfo").read_text()
    except (OSError, AttributeError):
        return True  # unknown: let the engine try


def why_no_gpu(driver: str | None) -> str:
    """For the user, when the engine finds no GPU."""
    where = tr("à télécharger sur nvidia.com", "download it from nvidia.com") if WINDOWS else tr("à installer avec les outils de votre distribution", "install it with the tools of your distribution")
    if driver is None:
        return tr(f"Aucun pilote NVIDIA trouvé. GartyMoE a besoin d'une carte NVIDIA GeForce {CARDS} ou plus récente, avec le pilote {MIN_DRIVER} ou plus récent ({where}).",
                  f"No NVIDIA driver found. GartyMoE needs an NVIDIA GeForce {CARDS} or newer, with driver {MIN_DRIVER} or newer ({where}).")
    if int(driver.split(".")[0]) < MIN_DRIVER:
        return tr(f"Le pilote NVIDIA {driver} est trop ancien. Il faut la version {MIN_DRIVER} ou une plus récente ({where}), puis redémarrer le PC.", f"The NVIDIA driver {driver} is too old. Version {MIN_DRIVER} or a newer one is needed ({where}), then restart the PC.")
    return tr(f"Le pilote NVIDIA est présent, mais aucune carte compatible n'a été trouvée. Il faut une GeForce {CARDS} ou plus récente.", f"The NVIDIA driver is present, but no compatible card was found. A GeForce {CARDS} or newer is needed.")


def why_engine_failed(code: int | None) -> str:
    """For the user, when the engine does not even start. Windows gives the reason in the exit code."""
    if not has_avx2():
        return tr("Le processeur ne gère pas AVX2, nécessaire au moteur (processeurs d'environ 2013 et après).", "The processor does not support AVX2, which the engine needs (processors from about 2013 and later).")
    if code == 127 and not WINDOWS:  # a library is missing or too old
        if nvidia_driver() is None:
            return why_no_gpu(None)
        glibc = re.search(r"(\d+)\.(\d+)", os.confstr("CS_GNU_LIBC_VERSION") or "")
        if glibc and tuple(map(int, glibc.groups())) < MIN_GLIBC:
            return tr("Ce système Linux est trop ancien pour le moteur. Il faut Ubuntu 22.04, Debian 12 ou plus récent.", "This Linux system is too old for the engine. Ubuntu 22.04, Debian 12 or newer is needed.")
    code = None if code is None else code & 0xFFFFFFFF
    if code == 0xC0000135:
        return tr("Il manque un fichier du moteur, peut-être retiré par l'antivirus. Extrayez de nouveau GartyMoE en entier.", "A file of the engine is missing, perhaps removed by the antivirus. Extract all of GartyMoE again.")
    if code == 0xC000001D or code == (-4 & 0xFFFFFFFF):
        return tr("Le moteur utilise une instruction que ce processeur ne connaît pas.", "The engine uses an instruction that this processor does not know.")
    return tr("Le moteur ne démarre pas", "The engine does not start") + ("." if code is None else f" (code {code:#x}).")


TERMINALS = (("xdg-terminal-exec",), ("x-terminal-emulator", "-e"), ("gnome-terminal", "--"), ("ptyxis", "--new-window", "--"), ("kgx", "--"), ("konsole", "-e"), ("xfce4-terminal", "-x"),
             ("mate-terminal", "-x"), ("tilix", "-e"), ("terminator", "-x"), ("kitty",), ("alacritty", "-e"), ("foot",), ("xterm", "-e"))


class Launched:
    """A server started from its launcher, it outlives the application."""
    def __init__(self, process: subprocess.Popen, window: bool = True, pid_file: Path | None = None):
        self.process, self.window, self.pid_file = process, window, pid_file

    def stop(self) -> None:
        """Stops this server only, and closes its window."""
        if WINDOWS:  # cmd, then the server that it started
            if self.process.poll() is None:
                subprocess.run([str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe"), "/T", "/F", "/PID", str(self.process.pid)],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=FLAGS)
            return
        if not self.pid_file:
            self.process.terminate()
        elif pid := self._pid():
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    def running(self) -> bool:
        """Its memory is free only when this is False."""
        return bool(self._pid()) if self.pid_file else self.process.poll() is None

    def _pid(self) -> int:
        """Number of the server opened in a terminal, 0 if it is gone."""
        try:
            pid = int(self.pid_file.read_text())
            return pid if b"llama-server" in Path(f"/proc/{pid}/cmdline").read_bytes() else 0  # the number can belong to another program by now
        except (OSError, ValueError):
            return 0


def open_script(path: str | Path, log: str | Path) -> Launched:
    """Runs a launcher in its own window, closing it stops the server. On Linux without a terminal, there is no window and the output goes to log."""
    if WINDOWS:
        return Launched(subprocess.Popen(f'"{Path(os.environ.get("SystemRoot", r"C:/Windows")) / "System32/cmd.exe"}" /d /c ""{path}""', creationflags=subprocess.CREATE_NEW_CONSOLE))
    pid_file = Path(path).with_suffix(".pid")
    pid_file.unlink(missing_ok=True)
    # the launcher ends with exec: this number becomes the one of the server. After an error, the message stays on the screen until a key is pressed
    script = (f"sh -c 'echo $$ > \"$1\"; exec sh \"$0\"' {shlex.quote(str(path))} {shlex.quote(str(pid_file))} || "
              f"{{ echo; echo {shlex.quote(tr('Le serveur est arrêté. Appuyez sur Entrée pour fermer.', 'The server has stopped. Press Enter to close.'))}; read -r _; }}")
    for name, *option in TERMINALS:
        if shutil.which(name):
            return Launched(subprocess.Popen([name, *option, "sh", "-c", script], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True), True, pid_file)
    with open(log, "wb") as f:
        return Launched(subprocess.Popen(["sh", str(path)], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True), False)
