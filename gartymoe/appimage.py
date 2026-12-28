"""First start on Linux. The AppImage is a read-only folder that disappears when it closes, but the server outlives the application:
the content is copied once into the folder of the user, with an entry in the menu.

<data>/gartymoe-app/gartymoe      starts the active version
<data>/gartymoe-app/versions      as on Windows, see versions.py
"""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from . import i18n, versions
from .i18n import tr
from .system import data_folder

LAUNCHER = '''#!/bin/sh
# Starts the active version of GartyMoE. With arguments: the command line.
here=$(dirname "$(readlink -f "$0")")
GARTYMOE_ROOT=$here
export GARTYMOE_ROOT
read -r version < "$here/current.txt"
[ $# -gt 0 ] || set -- ui
exec "$here/versions/$version/runtime/bin/python3" -I -m gartymoe "$@"
'''


def share() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")


def install(source: Path, base: Path, progress=lambda done, total: None) -> str:
    """Copies the version of the opened file beside the others and activates it. Does nothing when it is already there."""
    folders = [p for p in (source / "versions").iterdir() if versions.NAME.fullmatch(p.name)]
    if len(folders) != 1:
        raise versions.VersionError(tr("fichier incomplet", "incomplete file"))
    new, name = folders[0], folders[0].name
    (base / "versions").mkdir(parents=True, exist_ok=True)
    if name not in versions.installed(base):
        files = [p for p in new.rglob("*") if p.is_file() or p.is_symlink()]
        total, done = sum(p.lstat().st_size for p in files), 0
        if shutil.disk_usage(base).free < total * 1.1:
            raise versions.VersionError(tr(f"il faut {total / 2**30:.1f} Gio libres dans votre dossier personnel", f"{total / 2**30:.1f} GiB must be free in your home folder"))
        tmp = base / "versions" / (name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            for p in files:
                target = tmp / p.relative_to(new)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target, follow_symlinks=False)
                done += p.lstat().st_size
                progress(done, 2 * total)
            versions.check(tmp, lambda size: progress(total + size, 2 * total))
            os.replace(tmp, base / "versions" / name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        versions.activate(base, name)
    if versions.current(base) not in versions.installed(base):
        versions.activate(base, name)
    return name


def quoted(path: Path) -> str:
    """For the Exec line of a menu entry."""
    text = str(path)
    for c in '\\"`$':
        text = text.replace(c, "\\" + c)
    return '"' + text.replace("\\", "\\\\").replace("%", "%%") + '"'


def add_to_menu(source: Path, base: Path) -> None:
    launcher = base / "gartymoe"
    launcher.write_text(LAUNCHER, encoding="ascii", newline="\n")
    launcher.chmod(0o755)
    shutil.copyfile(source / "gartymoe.png", base / "gartymoe.png")
    entry = share() / "applications/gartymoe.desktop"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(f"""[Desktop Entry]
Type=Application
Name=GartyMoE
Comment=Smarter expert placement. Faster local AI.
Comment[fr]=Règle llama.cpp pour votre matériel
Exec={quoted(launcher)}
Icon={base / 'gartymoe.png'}
Categories=Utility;
StartupWMClass=Gartymoe
Actions=remove;

[Desktop Action remove]
Name=Uninstall GartyMoE
Name[fr]=Désinstaller GartyMoE
Exec={quoted(launcher)} remove
""", encoding="utf-8", newline="\n")
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", str(entry.parent)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def remove(base: Path, data: Path | None = None) -> None:
    """data: also erase the profiles and settings. A folder that contains a model is kept."""
    (share() / "applications/gartymoe.desktop").unlink(missing_ok=True)
    for name in ("versions", "current.txt", "current.tmp", "gartymoe", "gartymoe.png"):
        path = base / name
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    if not any(base.iterdir()):
        base.rmdir()
    if data and data.is_dir() and not any(p.suffix.lower() == ".gguf" for p in data.rglob("*")):
        shutil.rmtree(data)


def ask_remove() -> int:
    base = versions.root()
    root = tk.Tk(className="gartymoe")
    root.withdraw()
    i18n.load(data_folder())
    if not base:
        messagebox.showerror("GartyMoE", tr("Cette copie n'a pas été installée par l'AppImage.", "This copy was not installed by the AppImage."))
        return 1
    if not messagebox.askyesno("GartyMoE", tr("Désinstaller GartyMoE ? Vos modèles ne sont pas touchés.\n\nFermez d'abord GartyMoE et son serveur.", "Uninstall GartyMoE? Your models are not touched.\n\nClose GartyMoE and its server first.")):
        return 0
    data = data_folder()
    erase = data.is_dir() and messagebox.askyesno("GartyMoE", tr(f"Effacer aussi vos profils, réglages et résultats ?\n\n{data}", f"Erase your profiles, settings and results too?\n\n{data}"), default="no")
    remove(base, data if erase else None)
    messagebox.showinfo("GartyMoE", tr("GartyMoE est désinstallé.", "GartyMoE is uninstalled."))
    return 0


def main() -> int:
    """Called by the AppRun of the AppImage, with its folder."""
    source, base = Path(sys.argv[1]), share() / "gartymoe-app"
    i18n.load(data_folder())
    name = next((p.name for p in (source / "versions").iterdir()), "")
    if name not in (versions.installed(base) if (base / "versions").is_dir() else []):
        root = tk.Tk(className="gartymoe")
        root.title("GartyMoE")
        root.resizable(False, False)
        ttk.Label(root, padding=(24, 20, 24, 8), text=tr(f"Installation de GartyMoE {name} dans votre dossier personnel...\nCela n'arrive qu'une fois.", f"Installing GartyMoE {name} in your home folder...\nThis happens only once.")).pack()
        bar = ttk.Progressbar(root, length=420, maximum=1.0)
        bar.pack(padx=24, pady=(0, 24))
        events: queue.Queue = queue.Queue()
        failed = []

        def work():
            try:
                install(source, base, lambda done, total: events.put(done / total))
            except (versions.VersionError, OSError) as e:
                failed.append(str(e))
            events.put(None)

        def tick():
            while not events.empty():
                value = events.get()
                if value is None:
                    root.destroy()
                    return
                bar["value"] = value
            root.after(100, tick)
        root.protocol("WM_DELETE_WINDOW", lambda: None)
        threading.Thread(target=work, daemon=True).start()
        tick()
        root.mainloop()
        if failed:
            root = tk.Tk(className="gartymoe")
            root.withdraw()
            messagebox.showerror("GartyMoE", tr(f"Installation impossible : {failed[0]}", f"The installation failed: {failed[0]}"))
            return 1
    else:
        install(source, base)
    add_to_menu(source, base)
    # the installed copy, not this one: this folder disappears with the AppImage
    env = {k: v for k, v in os.environ.items() if k not in ("APPDIR", "APPIMAGE", "ARGV0", "OWD")}
    os.chdir(Path.home())
    launcher = str(base / "gartymoe")
    os.execve(launcher, [launcher, *sys.argv[2:]], env)


if __name__ == "__main__":
    raise SystemExit(main())
