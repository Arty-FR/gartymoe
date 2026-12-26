"""Versions installed side by side. An update adds a folder, going back only changes the active one, the data of the user is elsewhere.

<root>/GartyMoE.exe        starts the active version
<root>/current.txt         its name
<root>/versions/<name>/    application, engine and Python, with SHA256SUMS
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath

NAME = re.compile(r"\d+\.\d+\.\d+[0-9A-Za-z.-]*")


class VersionError(ValueError):
    pass


def root() -> Path | None:
    """None when the application does not come from a package."""
    value = os.environ.get("GARTYMOE_ROOT")
    return Path(value) if value and (Path(value) / "versions").is_dir() else None


def order(name: str) -> tuple:
    """0.2.0-beta1 comes before 0.2.0."""
    number, _, rest = name.partition("-")
    return tuple(int(x) for x in re.findall(r"\d+", number)), rest == "", rest


def installed(base: Path) -> list[str]:
    return sorted((p.name for p in (base / "versions").iterdir() if p.is_dir() and NAME.fullmatch(p.name) and (p / "SHA256SUMS").is_file()), key=order)


def current(base: Path) -> str:
    try:
        return (base / "current.txt").read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return ""


def activate(base: Path, name: str) -> None:
    if name not in installed(base):
        raise VersionError(f"la version {name} n'est pas installée")
    tmp = base / "current.tmp"
    tmp.write_text(name + "\n", encoding="ascii")
    os.replace(tmp, base / "current.txt")


def check(folder: Path) -> None:
    """Every file of a version, against its list."""
    listed = set()
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        path = folder / name
        if not path.is_file():
            raise VersionError(f"fichier manquant : {name}")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        if h.hexdigest() != digest:
            raise VersionError(f"fichier abîmé : {name}")
        listed.add(name)
    if not listed:
        raise VersionError("liste de contrôle vide")


def add(base: Path, archive: Path, progress=lambda text: None) -> str:
    """Installs the version of a GartyMoE archive beside the others, without activating it. Returns its name."""
    try:
        with zipfile.ZipFile(archive) as z:
            members, names = [], set()
            for info in z.infolist():
                parts = PurePosixPath(info.filename.replace("\\", "/")).parts
                if "versions" not in parts or info.is_dir():
                    continue
                i = parts.index("versions")
                if len(parts) < i + 3:
                    continue
                if any(p in ("..", "") or ":" in p for p in parts) or parts[0] == "/":
                    raise VersionError("archive refusée : chemin interdit")
                names.add(parts[i + 1])
                members.append((info, parts[i + 2:]))
            if len(names) != 1 or not NAME.fullmatch(name := names.pop()):
                raise VersionError("ce fichier n'est pas une archive de GartyMoE")
            if name in installed(base):
                raise VersionError(f"la version {name} est déjà installée")
            need = sum(i.file_size for i, _ in members)
            if shutil.disk_usage(base).free < need * 1.1:
                raise VersionError(f"il faut {need / 2**30:.1f} Gio libres sur le disque")
            tmp = base / "versions" / (name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                for info, parts in members:
                    target = tmp.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                progress("contrôle des fichiers")
                if not (tmp / "SHA256SUMS").is_file():
                    raise VersionError("archive incomplète")
                check(tmp)
                os.replace(tmp, base / "versions" / name)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            return name
    except (zipfile.BadZipFile, OSError) as e:
        raise VersionError(f"mise à jour impossible : {e}") from e


def remove(base: Path, name: str) -> None:
    if name == current(base):
        raise VersionError("la version active ne peut pas être supprimée")
    if name not in installed(base):
        raise VersionError(f"la version {name} n'est pas installée")
    shutil.rmtree(base / "versions" / name)
