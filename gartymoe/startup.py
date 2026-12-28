"""Opens GartyMoE with the Windows session, only if the user asks: a value of the registry of this user, no administrator rights."""
from __future__ import annotations

from pathlib import Path

from . import versions
from .system import WINDOWS

try:
    import winreg
except ImportError:  # not Windows
    winreg = None

NAME = "GartyMoE"
RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"
APPROVED = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"  # choices made in the task manager
MINIMIZED_SINCE = "0.1.15"


def program() -> Path | None:
    """None when the application does not come from a Windows package."""
    base = versions.root() if WINDOWS else None
    return base / "GartyMoE.exe" if base and (base / "GartyMoE.exe").is_file() else None


def _read(key: str):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            return winreg.QueryValueEx(k, NAME)[0]
    except OSError:
        return None


def _delete(key: str) -> None:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_SET_VALUE) as k:
            winreg.DeleteValue(k, NAME)
    except FileNotFoundError:
        pass


def enabled() -> bool:
    """True for this copy of GartyMoE, unless it was turned off in the task manager."""
    exe, value, choice = program(), _read(RUN), _read(APPROVED)
    ours = bool(exe and isinstance(value, str) and value.lower().startswith(f'"{exe}"'.lower()))
    return ours and not (isinstance(choice, bytes) and choice[:1] and choice[0] & 1)


def switch(on: bool, version: str = "") -> None:
    """version: the one that will open, if it is not this one. An older one does not know --minimized and would not open."""
    if not on:
        _delete(RUN)
        return
    old = version and versions.order(version) < versions.order(MINIMIZED_SINCE)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN) as k:
        winreg.SetValueEx(k, NAME, 0, winreg.REG_SZ, f'"{program()}"' + ("" if old else " --minimized"))
    _delete(APPROVED)
