import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gartymoe import startup

TEST = r"Software\GartyMoE-test"  # never the real list of programs of this machine


@unittest.skipUnless(os.name == "nt", "Windows")
class Startup(unittest.TestCase):
    def setUp(self):
        import winreg
        self.reg = winreg
        tmp = tempfile.TemporaryDirectory(prefix="Garty é ")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        (self.base / "versions").mkdir()
        (self.base / "GartyMoE.exe").write_bytes(b"")
        self.run_key, approved = f"{TEST}-run-{os.getpid()}", f"{TEST}-approved-{os.getpid()}"
        for p in (mock.patch.object(startup, "RUN", self.run_key), mock.patch.object(startup, "APPROVED", approved), mock.patch.dict(os.environ, {"GARTYMOE_ROOT": str(self.base)})):
            p.start()
            self.addCleanup(p.stop)
        for key in (self.run_key, approved):
            winreg.CreateKey(winreg.HKEY_CURRENT_USER, key).Close()
            self.addCleanup(winreg.DeleteKey, winreg.HKEY_CURRENT_USER, key)
        self.approved = approved

    def write(self, key, kind, value):
        with self.reg.CreateKey(self.reg.HKEY_CURRENT_USER, key) as k:
            self.reg.SetValueEx(k, startup.NAME, 0, kind, value)

    def test_switch(self):
        self.assertFalse(startup.enabled())
        startup.switch(False)  # nothing to remove
        startup.switch(True)
        self.assertTrue(startup.enabled())
        self.assertEqual(startup._read(self.run_key), f'"{self.base / "GartyMoE.exe"}" --minimized')
        startup.switch(True, "0.1.14")  # it would not understand the option
        self.assertEqual((startup._read(self.run_key), startup.enabled()), (f'"{self.base / "GartyMoE.exe"}"', True))
        startup.switch(False)
        self.assertEqual((startup._read(self.run_key), startup.enabled()), (None, False))

    def test_task_manager(self):
        startup.switch(True)
        self.write(self.approved, self.reg.REG_BINARY, bytes([3]) + bytes(11))
        self.assertFalse(startup.enabled())
        startup.switch(True)
        self.assertTrue(startup.enabled())

    def test_other_copy(self):
        self.write(self.run_key, self.reg.REG_SZ, r'"C:\other\GartyMoE.exe" --minimized')
        self.assertFalse(startup.enabled())
        with mock.patch.dict(os.environ, {"GARTYMOE_ROOT": ""}):
            self.assertIsNone(startup.program())

    def test_option(self):
        """The window opens in the task bar, and the command line knows the option."""
        with mock.patch("tkinter.Tk") as tk, mock.patch("gartymoe.ui.App"):
            from gartymoe import ui
            ui.main(minimized=True)
            tk.return_value.iconify.assert_called_once()
        self.assertIn("--minimized", subprocess.run([os.sys.executable, "-m", "gartymoe", "ui", "--help"], capture_output=True, text=True, cwd=Path(__file__).parents[1]).stdout)


if __name__ == "__main__":
    unittest.main()
