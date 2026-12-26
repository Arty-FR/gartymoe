import hashlib
import os
import shutil
import subprocess
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from gartymoe import hardware, system, versions
from gartymoe.config import Config

from .test_core import TempCase


def package(path, name, files, listed=None, prefix="GartyMoE/"):
    """Archive like the one of packaging/build_windows.py."""
    sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {n}\n" for n, data in (listed or files).items())
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(prefix + "GartyMoE.exe", b"launcher")
        for n, data in {**files, "SHA256SUMS": sums.encode()}.items():
            z.writestr(f"{prefix}versions/{name}/{n}", data)
    return path


class Versions(TempCase):
    def setUp(self):
        super().setUp()
        self.base = self.dir / "GartyMoE"
        (self.base / "versions").mkdir(parents=True)

    @unittest.skipUnless(system.WINDOWS, "cmd")
    def test_launcher_in_a_folder_with_accents(self):
        folder = self.dir / "Hélène 中文"
        folder.mkdir()
        shutil.copyfile(Path(os.environ["SystemRoot"]) / "System32/where.exe", folder / "llama-server.exe")
        c = Config(str(folder / "llama-server.exe"), ["cmd.exe"], {"LLAMA_X": str(folder)}, str(folder))
        (folder / "o.bat").write_text(c.to_bat(), encoding="utf-8", newline="")
        r = subprocess.run(["cmd", "/c", str(folder / "o.bat")], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        self.assertEqual((r.returncode, b"cmd.exe" in r.stdout), (0, True), r.stdout + r.stderr)
        self.assertEqual(Config.load(folder / "o.bat").server, c.server)

    @unittest.skipUnless(system.WINDOWS, "character set of Windows")
    def test_engine_path(self):
        self.assertTrue(system.engine_path(self.dir / "é.csv").endswith("é.csv"))
        folder = self.dir / "中文"
        folder.mkdir()
        try:
            path = system.engine_path(folder / "a.csv")
        except OSError as e:  # this disk has no short names
            self.assertIn("caractères spéciaux", str(e))
        else:
            path.encode("mbcs", "strict")
            self.assertTrue(Path(path).parent.samefile(folder))

    def test_update_and_return(self):
        for name in ("0.9.0", "0.10.0-beta1", "0.10.0"):
            self.assertEqual(versions.add(self.base, package(self.dir / f"{name}.zip", name, {"app/a.txt": name.encode()})), name)
        self.assertEqual(versions.installed(self.base), ["0.9.0", "0.10.0-beta1", "0.10.0"])
        self.assertEqual(versions.current(self.base), "")  # never activated without the user
        versions.activate(self.base, "0.10.0")
        versions.activate(self.base, "0.9.0")
        self.assertEqual(versions.current(self.base), "0.9.0")
        with self.assertRaises(versions.VersionError):
            versions.remove(self.base, "0.9.0")
        versions.remove(self.base, "0.10.0-beta1")
        self.assertEqual(versions.installed(self.base), ["0.9.0", "0.10.0"])
        with mock.patch.dict(os.environ, {"GARTYMOE_ROOT": str(self.base)}):
            self.assertEqual(versions.root(), self.base)

    def test_bad_archives(self):
        good = {"app/a.txt": b"a"}
        bad = [package(self.dir / "1.zip", "0.1.0", {"app/a.txt": b"changed"}, good), package(self.dir / "2.zip", "0.1.0", {"../../evil.txt": b"x"}),
               package(self.dir / "3.zip", "0.1.0", {}, good), package(self.dir / "4.zip", "nope", good)]
        (self.dir / "5.zip").write_bytes(b"not a zip")
        for path in [*bad, self.dir / "5.zip"]:
            with self.assertRaises(versions.VersionError, msg=path.name):
                versions.add(self.base, path)
        self.assertEqual(list((self.base / "versions").iterdir()), [])
        self.assertFalse((self.dir / "evil.txt").exists())


class Messages(unittest.TestCase):
    def test_reasons(self):
        self.assertIn("Aucun pilote", system.why_no_gpu(None))
        self.assertIn("561.09", system.why_no_gpu("561.09"))
        self.assertIn("aucune carte compatible", system.why_no_gpu("621.01"))
        with mock.patch.object(system, "has_avx2", return_value=True):
            self.assertIn("antivirus", system.why_engine_failed(-1073741515))  # 0xC0000135, as Python gives it
            self.assertIn("instruction", system.why_engine_failed(0xC000001D))
        with mock.patch.object(system, "has_avx2", return_value=False):
            self.assertIn("AVX2", system.why_engine_failed(1))

    def test_detect(self):
        with mock.patch.object(hardware, "_run", return_value="Available devices:\n"), mock.patch.object(hardware, "nvidia_driver", return_value="500.1"):
            with self.assertRaisesRegex(RuntimeError, "trop ancien"):
                hardware.detect("server")

    def test_data_folder(self):
        with mock.patch.dict(os.environ, {"GARTYMOE_DATA": "somewhere"}):
            self.assertEqual(system.data_folder(), Path("somewhere"))


if __name__ == "__main__":
    unittest.main()
