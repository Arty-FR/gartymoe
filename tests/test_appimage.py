"""Installation on Linux, tried on every system: only the files matter here."""
import hashlib
import os
import tempfile
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from gartymoe import appimage, system, versions


class Install(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patch = mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.dir / "share")})
        patch.start()
        self.addCleanup(patch.stop)
        self.base = self.dir / "share/gartymoe-app"

    def package(self, name: str, content: bytes = b"a", listed: bytes = b"a") -> Path:
        source = self.dir / name
        folder = source / "versions" / name
        (folder / "app").mkdir(parents=True)
        (folder / "app/a.txt").write_bytes(content)
        (folder / "SHA256SUMS").write_text(f"{hashlib.sha256(listed).hexdigest()}  app/a.txt\n")
        (source / "gartymoe.png").write_bytes(b"png")
        return source

    def test_install(self):
        steps = []
        source = self.package("0.1.13")
        appimage.install(source, self.base, lambda done, total: steps.append(done / total))
        appimage.add_to_menu(source, self.base)
        self.assertEqual((versions.installed(self.base), versions.current(self.base), steps[-1] <= 1), (["0.1.13"], "0.1.13", True))
        self.assertIn(f"{self.base.name}", (self.dir / "share/applications/gartymoe.desktop").read_text(encoding="utf-8"))
        appimage.install(self.package("0.1.14"), self.base)
        self.assertEqual(versions.current(self.base), "0.1.14")
        versions.activate(self.base, "0.1.13")  # the choice of the user stays when the same file is opened again
        appimage.install(self.dir / "0.1.14", self.base)
        self.assertEqual(versions.current(self.base), "0.1.13")

    def test_damaged(self):
        with self.assertRaises(versions.VersionError):
            appimage.install(self.package("0.1.13", b"changed"), self.base)
        self.assertEqual((list((self.base / "versions").iterdir()), versions.current(self.base)), ([], ""))

    def test_remove(self):
        source = self.package("0.1.13")
        appimage.install(source, self.base)
        appimage.add_to_menu(source, self.base)
        data = self.dir / "data"
        data.mkdir()
        (data / "model.gguf").write_bytes(b"model")
        appimage.remove(self.base, data)
        self.assertEqual((self.base.exists(), (data / "model.gguf").exists(), (self.dir / "share/applications/gartymoe.desktop").exists()), (False, True, False))
        (data / "model.gguf").unlink()
        appimage.remove(self.dir, data)
        self.assertFalse(data.exists())

    def test_quoted(self):
        self.assertEqual(appimage.quoted(Path("a b%$")), '"a b%%\\\\$"')


class Terminal(unittest.TestCase):
    def test_choice(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(system, "WINDOWS", False), mock.patch.object(system.shutil, "which", lambda name: name == "konsole"), \
                mock.patch.object(system.subprocess, "Popen") as run:
            launched = system.open_script(Path(d) / "a b.sh", "x.log")
        self.assertTrue(launched.window)
        command = run.call_args[0][0]
        self.assertEqual(command[:4], ["konsole", "-e", "sh", "-c"])
        self.assertIn("a b.sh' ", command[4])
        self.assertIn(" || ", command[4])

    @unittest.skipIf(os.name == "nt", "Linux")
    def test_stop(self):
        """The number written by the launcher is the one of the server, which stops alone."""
        with tempfile.TemporaryDirectory() as d:
            server, script = Path(d) / "llama-server", Path(d) / "a b.sh"
            server.write_text("#!/bin/sh\nexec -a llama-server sleep 60\n".replace("exec -a llama-server sleep 60", "while true; do sleep 0.1; done"))
            server.chmod(0o755)
            script.write_text(f"#!/bin/sh\nset -e\nexec {server}\n")
            shell = Path(d) / "terminal"
            shell.write_text('#!/bin/sh\nexec "$@" < /dev/null\n')
            shell.chmod(0o755)
            with mock.patch.object(system, "TERMINALS", [(str(shell),)]):
                launched = system.open_script(script, Path(d) / "x.log")
                end = time.time() + 10
                while not (launched.pid_file.exists() and launched.pid_file.read_text().strip()) and time.time() < end:
                    time.sleep(0.05)
                time.sleep(0.3)
                self.assertIsNone(launched.process.poll())
                self.assertTrue(launched.running())
                launched.stop()
                launched.process.wait(10)
                self.assertFalse(launched.running())

    @unittest.skipUnless(os.name == "nt", "Windows")
    def test_stop_windows(self):
        """Stops the launcher with the program that it started."""
        with tempfile.TemporaryDirectory() as d:
            script, mark = Path(d) / "a b.bat", Path(d) / "m.txt"
            script.write_text(f'@echo off\r\n"{sys.executable}" -c "import os,time;open(r\'{mark}\',\'w\').write(str(os.getpid()));time.sleep(60)"\r\n')
            real = subprocess.Popen
            with mock.patch.object(system.subprocess, "Popen", lambda c, creationflags=0: real(c, creationflags=0x08000000)):  # without a window during the tests
                launched = system.open_script(script, "")
            end = time.time() + 15
            while not (mark.exists() and mark.read_text()) and time.time() < end:
                time.sleep(0.05)
            pid = mark.read_text()
            self.assertTrue(launched.running())
            launched.stop()
            launched.process.wait(10)
            self.assertFalse(launched.running())
            self.assertNotIn(pid, subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout.split())


if __name__ == "__main__":
    unittest.main()
