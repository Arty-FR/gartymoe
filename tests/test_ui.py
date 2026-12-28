import gc
import json
import socket
import struct
import tempfile
import threading
import time
import tkinter as tk
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

from gartymoe import autotune, hardware, i18n, remote, session
from gartymoe.system import WINDOWS
from gartymoe.activity import DECODE, Activity
from gartymoe.config import Config
from gartymoe.gguf import read_model
from gartymoe.memory import Usage
from gartymoe.ui import App
from gartymoe.views import grid, rank_order, to_ppm

from .test_core import moe_tensors, write_gguf, write_split


class Views(unittest.TestCase):
    def test_grid(self):
        counts = np.array([[1, 5, 3], [0, 0, 9]])
        device = np.array([[0, 1, 0], [1, 1, 0]])
        plain = grid((2, 3), device, counts)
        self.assertFalse(np.array_equal(plain[0, 0], plain[0, 1]))
        ranked = grid((2, 3), device, counts, order=rank_order(counts))
        np.testing.assert_array_equal(ranked[0, 0], plain[0, 1])
        only = grid((2, 3), device, counts, only=0)
        self.assertLess(only[0, 1].sum(), plain[0, 1].sum())
        self.assertTrue(to_ppm(plain, 4, 5).startswith(b"P6 12 10 255\n"))
        self.assertEqual(len(to_ppm(plain, 4, 5)), 13 + 12 * 10 * 3)


class Window(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as e:
            self.skipTest(str(e))
        gc.disable()  # see close()
        self.addCleanup(gc.enable)
        self.root.withdraw()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.errors = []
        self.root.report_callback_exception = lambda *e: self.errors.append(e)
        for name in ("showerror", "showinfo", "showwarning"):
            p = mock.patch(f"tkinter.messagebox.{name}", side_effect=lambda *a, **k: self.errors.append(a))
            p.start()
            self.addCleanup(p.stop)
        self.allow = mock.patch("gartymoe.firewall.allow", return_value=True).start()  # never the firewall of this machine
        self.driver = mock.patch("gartymoe.ui.nvidia_driver", return_value="621.01").start()  # the same on a machine without a GPU
        mock.patch("gartymoe.firewall.public_network", return_value=False).start()
        self.addCleanup(mock.patch.stopall)
        write_gguf(self.dir / "m.gguf", "qwen4exp", moe_tensors([0, 1, 2], 16), {"block_count": 3, "nextn_predict_layers": 1, "expert_count": 16, "expert_used_count": 2})
        (self.dir / "llama-server.exe").write_bytes(b"")
        Config(str(self.dir / "llama-server.exe"), ["-m", str(self.dir / "m.gguf"), "--device", "CUDA0"]).save(self.dir / "c.json")
        self.app = App(self.root, self.dir / "data")
        self.addCleanup(self.close)

    def close(self):
        """Images belong to the first window that exists: none may stay open for the next test."""
        try:
            self.root.destroy()
        except tk.TclError:  # already closed by the test
            pass
        # Tk variables freed by a worker thread wait one second each for a main loop that the tests do not have
        self.app = self.root = None
        gc.collect()

    def wait(self, condition):
        end = time.time() + 20
        while not condition() and time.time() < end and not self.errors:
            self.root.update()
            time.sleep(0.02)
        self.assertEqual(self.errors, [])
        self.assertTrue(condition())

    def test_plan_and_live(self):
        app = self.app
        devices = [hardware.Device("CUDA0", "G", "gpu", 100, 100), hardware.Device("CPU", "C", "cpu", 1000, 1000)]
        with mock.patch("gartymoe.ui.hardware.detect", return_value=devices):
            app.load_config(self.dir / "c.json")
            self.wait(lambda: app.targets)
        model = read_model(self.dir / "m.gguf").to_dict()
        used = np.zeros((40, 2, 16), bool)
        used[:, :, 3] = used[:, :, 9] = True
        counts = np.zeros((2, 2, 16), np.uint64)
        counts[DECODE] = used.sum(0)
        a = Activity(model, counts, np.packbits(used, axis=2, bitorder="little"), np.ones(40, np.uint8), np.ones(40, np.uint16), np.zeros(40, np.uint32), {"passes": 40, "name": "x"})
        a.save(app.folder / "agent.npz")
        app.refresh_activities()
        app.targets[0]["mib"].set(4 * a.model["n_expert"] and 0.03)
        app.compute()
        self.wait(lambda: app.plan is not None)
        self.assertTrue((app.plan.device[:, [3, 9]] == 0).all())
        self.assertIn("LLAMA_EXPERT_PLACEMENT", app.planned_config().env)

        trace = self.dir / "t.bin"
        body = struct.pack("<4HiI", 0, 1, 1, 1, 0, 0) + struct.pack("<5H", 1, 1, 2, 4, 5)
        record = struct.pack("<I", len(body)) + body
        trace.write_bytes(b"MOETRACE" + struct.pack("<4I", 1, 3, 16, 0) + record + record[:7])
        process = mock.Mock()
        process.poll.return_value = None
        app.live = [process, mock.Mock(), trace, 0]
        app.read_live()
        self.assertEqual(app.counts[1, 4], 1)
        with open(trace, "ab") as f:
            f.write(record[7:])
        app.read_live()
        self.assertEqual(app.counts[1, 4], 2)
        self.assertGreater(app.glow[1, 5], 0)
        app.show_mix()
        app.search.insert(0, "1:9")
        app.find()
        app.draw()
        app.stop_live()
        self.assertIn("expert 9", app.detail.get())
        process.kill.assert_called_once()
        self.assertEqual(self.errors, [])
        app.close()

    def test_remote(self):
        """This window controls itself: allow, code, list, start, watch, stop."""
        app, tab = self.app, self.app.remote
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        folder = app.folder / "recherche"
        folder.mkdir(parents=True)
        saved = folder / "x.config.json"
        Config(str(self.dir / "llama-server.exe"), ["-m", str(self.dir / "m.gguf"), "-c", "4096", "--port", "1"], {}).save(saved)
        good = {"key": "k", "candidate": {"context": 4096}, "status": "ok", "speed": 50.0, "prompt_speed": 700.0, "launcher": str(saved.with_name("x.bat"))}
        (folder / f"{read_model(self.dir / 'm.gguf').fingerprint[:12]}-0.json").write_text(json.dumps({"format": autotune.FORMAT, "version": autotune.VERSION, "results": [good, {**good, "status": "crash", "speed": 90.0}]}), encoding="utf-8")
        app.start.settings["port"] = free = autotune.free_port(18080)
        load = {"cpu": 5, "ram_total": 32000, "ram_used": 8000, "gpus": [{"name": "G", "used": 1024, "total": 2048, "load": 7, "temperature": 40, "watts": None}]}
        launched = mock.Mock(window=True)
        launched.running.return_value = False

        class Local(remote.Listener):  # not on the network: the firewall of this machine would ask
            def __init__(self, address, handler):
                super().__init__(("127.0.0.1", address[1]), handler)
        with mock.patch("gartymoe.remote.Listener", Local), mock.patch("gartymoe.remote.PORT", port), mock.patch("gartymoe.remote_tab.simpledialog.askstring", side_effect=lambda *a, **k: tab.code.get()), \
                mock.patch("tkinter.messagebox.askyesno", return_value=True), mock.patch.object(tab.here.monitor, "read", return_value=load), \
                mock.patch("gartymoe.simple.autotune.open_launcher", return_value=launched) as opened, mock.patch("gartymoe.remote_tab.default_server", return_value=None), \
                mock.patch("gartymoe.remote_tab.firewall.state", return_value=(True, False)), mock.patch("gartymoe.simple.lan_address", return_value="192.0.2.7"):
            tab.enabled.set(True)
            tab.switch()
            self.assertEqual(self.allow.call_args[0][0], port)
            self.assertEqual(self.allow.call_args[0][2][0], free)
            self.assertRegex(tab.code.get(), r"^\d{3} \d{3}$")
            tab.vpn.set(True)
            tab.switch_vpn()
            self.assertEqual((self.allow.call_args[1], remote.Settings(tab.settings.path).vpn), ({"vpn": True}, True))
            self.allow.return_value = False
            tab.vpn.set(False)
            tab.switch_vpn()  # refused: nothing changes
            self.assertEqual((tab.vpn.get(), tab.settings.vpn, len(self.errors)), (True, True, 1))
            self.errors.clear()
            self.allow.return_value = True
            tab.address.set("127.0.0.1")
            tab.connect()
            self.wait(lambda: tab.client)
            self.assertEqual((tab.code.get(), len(tab.settings.peers), len(tab.settings.hosts)), ("", 1, 1))
            tab.shown = True
            self.wait(lambda: tab.models.get_children())
            self.assertEqual(tab.models.item(tab.models.get_children()[0], "values")[0], "m")
            self.assertIn("G   1,0 / 2,0 Gio   7 %   40 °C\n", tab.detail.get() + "\n")
            self.assertIn("aucun modèle lancé", tab.title.get())
            self.assertEqual((str(tab.start_button["state"]), str(tab.stop_button["state"])), ("disabled", "disabled"))
            tab.models.selection_set(tab.models.get_children()[0])
            self.root.update()
            tab.start()
            self.wait(lambda: app.server and app.server.about)
            text = Path(opened.call_args[0][0]).read_text(encoding="utf-8")
            for part in ("0.0.0.0", str(free), "LLAMA_API_KEY", "m.gguf"):
                self.assertIn(part, text)
            self.assertFalse(app.start.lan.get())  # the choice for this PC does not change
            self.assertEqual(app.server.shared, f"http://192.0.2.7:{free}/v1")
            app.server.state = "ready"
            with mock.patch.object(tab.here, "slot", return_value={"context": 4096, "used": 1000, "working": True, "reading": False, "speed": 51.5}):
                self.wait(lambda: "51,5 t/s" in tab.detail.get())
            self.assertEqual({str(b["state"]) for b in (tab.stop_button, tab.web_button, tab.copy_button, tab.key_button)}, {"normal"})
            # the experts of the server light up here too
            trace = next(Path(line.split("=", 1)[1].strip('"\r\'')) for line in text.split("\n") if "LLAMA_EXPERT_TRACE=" in line)
            body = struct.pack("<4HiI", 0, 1, 1, 1, 0, 0) + struct.pack("<5H", 1, 1, 2, 4, 5)
            record = struct.pack("<I", len(body)) + body
            trace.write_bytes(b"MOETRACE" + struct.pack("<4I", 1, 3, 16, 0) + record)
            self.wait(lambda: tab.picture.total == 2)
            with open(trace, "ab") as f:
                f.write(record + record[:5])
            self.wait(lambda: tab.picture.total == 4 and tab.picture.glow[1, 5] == 1)
            self.assertEqual((tab.picture.glow.shape, int((tab.picture.glow > 0).sum())), ((2, 16), 2))
            self.assertIn("4 activations", tab.grid_text.get())
            tab.stop()
            self.wait(lambda: launched.stop.called)
            self.wait(lambda: not app.server.alive and not trace.exists())
            app.switch_language()  # built again: still allowed, still paired
            tab = app.remote
            self.addCleanup(i18n.set_language, "fr")
            self.assertTrue(tab.host.server and tab.client)
            tab.client.do = mock.Mock(side_effect=remote.RemoteError("unreachable"))
            self.root.update()  # the selection of the tab hides it first
            tab.shown = True
            with mock.patch("gartymoe.remote.find", return_value=[]):
                self.wait(lambda: "not connected" in tab.title.get())
            tab.close()

    def test_remote_refused(self):
        """Windows said no: the box is not left checked."""
        tab = self.app.remote
        self.allow.return_value = False
        tab.enabled.set(True)
        tab.switch()
        self.assertEqual((tab.enabled.get(), tab.settings.enabled, tab.host.server, len(self.errors)), (False, False, None, 1))
        self.errors.clear()

    def test_dense(self):
        """A dense model: the same first tab, and an explanation in the tabs of the experts."""
        app, tab = self.app, self.app.start
        devices = [hardware.Device("CUDA0", "G", "gpu", 12000, 11000), hardware.Device("CPU", "C", "cpu", 32000, 30000)]
        write_gguf(self.dir / "dense.gguf", "qwen35", [("token_embd.weight", (64, 32), 0), ("blk.0.ffn_up.weight", (64, 32), 0)], {"block_count": 1, "context_length": 131072})
        tab.settings["server"] = str(self.dir / "llama-server.exe")

        def run(tuner, k, r, log):
            r.speed = 40.0
        with mock.patch("gartymoe.simple.hardware.detect", return_value=devices), mock.patch.object(autotune.Tuner, "run", run), \
                mock.patch("gartymoe.dense.estimate", return_value={"CUDA0": Usage(100, 100, 100)}):
            tab.open_model(self.dir / "dense.gguf")
            self.wait(lambda: app.model)
            self.assertIn("sans experts", app.info.get())
            self.assertTrue(all(label.winfo_manager() == "place" for label in app.no_experts))
            self.assertEqual({str(b["state"]) for b in (*tab.use_boxes, tab.learn_box, tab.import_button)}, {"disabled"})
            for _, var in tab.uses:
                var.set(False)  # they do not count here
            tab.optimize()
            self.wait(lambda: not app.worker.is_alive() and "terminé" in app.status.get())
        self.assertIn("couches : CUDA0 1", tab.table.item(tab.table.get_children()[0], "values")[3])
        tab.learn.set(True)
        with mock.patch("gartymoe.simple.autotune.open_launcher") as opened:
            tab.launch()
        text = Path(opened.call_args[0][0]).read_text(encoding="utf-8")
        self.assertIn("--tensor-split", text)
        self.assertNotIn("LLAMA_EXPERT", text)
        app.server = None
        app.draw()
        self.assertEqual(self.errors, [])
        for action in (app.toggle_live, app.compute, app.compare):
            action()
            self.assertIn("dense", self.errors.pop()[1])
        app.switch_language()
        self.assertIn("layers: CUDA0 1", app.start.table.item(app.start.table.get_children()[0], "values")[3])
        self.assertTrue(all(label.winfo_manager() == "place" for label in app.no_experts))
        app.switch_language()
        # a MoE model afterwards: everything comes back
        with mock.patch("gartymoe.ui.hardware.detect", return_value=devices):
            app.load_config(self.dir / "c.json")
            self.wait(lambda: not app.model.dense)
        self.assertFalse(any(label.winfo_manager() for label in app.no_experts))
        self.assertEqual({str(b["state"]) for b in (*app.start.use_boxes, app.start.learn_box)}, {"normal"})
        app.draw()

    def test_start(self):
        app, tab = self.app, self.app.start
        devices = [hardware.Device("CUDA0", "G", "gpu", 12000, 11000), hardware.Device("CPU", "C", "cpu", 32000, 30000)]
        paths = write_split(self.dir, "big", [moe_tensors([0], 16), moe_tensors([1], 16), moe_tensors([2], 16)], {"block_count": 3, "nextn_predict_layers": 1, "expert_count": 16, "expert_used_count": 2, "context_length": 1 << 20})
        tab.settings["server"] = str(self.dir / "llama-server.exe")
        with mock.patch("gartymoe.simple.hardware.detect", return_value=devices):
            tab.open_model(paths[2])  # any part of the model
            self.wait(lambda: app.model)
        self.assertEqual(app.config.get("-m"), str(paths[0]))
        self.assertEqual(app.config.get("-ctk"), "q8_0")
        self.assertIn("3 fichiers", tab.model_text.get())
        self.assertIn("^blk[.]2[.]", app.config.get("-ot"))  # the auxiliary layer stays on the first GPU

        speeds = {32768: 80.0, 262144: 60.0, 1 << 20: 30.0}

        def run(tuner, k, r, log):
            if r.candidate.context not in speeds:
                raise session.SessionError("serveur arrete")
            r.speed = speeds[r.candidate.context] - (10 if r.candidate.draft != 2 else 0)
        collected = []

        def collect(config, model, rows, *_):
            collected.extend(k for k, _ in rows)
            return {k: autotune.neutral_activity(app.model) for k, _ in rows}
        with mock.patch.object(autotune.Tuner, "run", run), mock.patch("gartymoe.autotune.estimate", return_value={}), mock.patch("gartymoe.simple.session.collect", collect):
            tab.optimize()
            self.assertEqual(str(tab.go["state"]), "disabled")
            app.show_banner()
            self.assertIn("En cours : Optimisation", app.banner_title.cget("text"))
            self.assertTrue(app.banner.winfo_manager())
            self.wait(lambda: not app.worker.is_alive() and "terminé" in app.status.get())
            self.assertIn("Lancer le serveur", app.banner_detail.cget("text"))
            self.assertEqual((str(tab.go["state"]), str(tab.buttons[0]["state"])), ("normal", "normal"))
            n = len(collected)
            tab.optimize()
            self.wait(lambda: not app.worker.is_alive() and "terminé" in app.status.get())
        self.assertEqual((n, len(collected)), (len(tab.uses), n))  # recorded once
        self.assertTrue(any(not r.ok for r in tab.results))
        self.assertEqual(len(tab.table.get_children()), len(tab.results))

        tab.balance.set(1)
        tab.choose()
        self.assertEqual(tab.chosen.candidate.context, 1 << 20)
        tab.min_speed.set("70,5")
        tab.choose()
        self.assertEqual(tab.chosen.candidate.context, 32768)
        tab.min_speed.set("500")
        tab.choose()
        self.assertIsNone(tab.chosen)
        self.assertEqual(str(tab.buttons[0]["state"]), "disabled")

        # the chart: hover and click on a point
        self.root.deiconify()
        self.root.update()
        x, y, r = next(p for p in tab.chart.points if p[2].ok and p[2].candidate.context == 1 << 20 and p[2].speed == 30)
        event = mock.Mock(x=x + 9, y=y - 9)
        tab.chart.hover(event)
        self.assertTrue(tab.chart.find_withtag("tip"))
        tab.chart.click(event)
        self.assertIs(tab.chosen, r)
        self.assertIsNotNone(app.plan)  # shown in the tab of the experts
        self.assertGreater(app.counts.sum(), 0)
        self.observe(app, tab)
        with mock.patch("gartymoe.simple.autotune.open_launcher") as opened:
            tab.launch()
            text = Path(opened.call_args[0][0]).read_text(encoding="utf-8")
            self.assertIn(paths[0].name, text)
            self.assertNotIn("LLAMA_EXPERT_TRACE", text)  # nothing is recorded unless the user asks for it
            self.assertTrue(app.server.alive)
            app.server = None
            tab.learn.set(True)
            tab.launch()
            app.server = None
        self.assertIn("LLAMA_EXPERT_TRACE_EVERY", Path(opened.call_args[0][0]).read_text(encoding="utf-8"))
        self.access(app, tab)
        self.assertEqual(str(tab.mine_box["state"]), "disabled")
        for i in range(5):
            autotune.neutral_activity(app.model).save(tab.sessions_folder() / f"{i}-1.npz")
        tab.count_sessions()
        self.assertIn("(5)", tab.mine_text.get())
        (self.dir / "h.json").write_text(json.dumps({"id": "a", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "r" * 900}]}), encoding="utf-8")

        def replay(config, model, sessions, folder, progress):
            self.assertFalse(config.get("--rpc"))
            autotune.neutral_activity(app.model).save(folder / f"9-{sessions[0].key}.npz")
            return 1
        with mock.patch("tkinter.filedialog.askopenfilenames", return_value=[str(self.dir / "h.json")]), mock.patch("tkinter.messagebox.askyesno", return_value=True), \
                mock.patch("gartymoe.autotune.estimate", return_value={}), mock.patch("gartymoe.simple.history.replay", replay):
            tab.import_history()
            self.wait(lambda: "(6)" in tab.mine_text.get())
        with mock.patch("tkinter.messagebox.askyesno", return_value=True):
            tab.forget()
        self.assertEqual(list(tab.sessions_folder().iterdir()), [])
        self.assertEqual(self.errors, [])
        self.switch(app)

    def observe(self, app, tab):
        """The observed server gets the settings that were measured, and the same access as the other one."""
        def run(process):
            with mock.patch("gartymoe.ui.start", return_value=process) as started, mock.patch.object(app, "watch_server") as watched, mock.patch("gartymoe.simple.lan_address", return_value="192.0.2.7"):
                app.toggle_live()
            return (started.call_args[0][0] if started.called else None), watched, started
        for saved in (True, False):  # with the settings kept since 0.1.2, then from the BAT alone
            if not saved:
                if autotune.LAUNCHER == ".sh":
                    break
                Path(tab.chosen.launcher).with_suffix(".config.json").unlink()
            tab.lan.set(not saved)
            tab.save_settings()
            process = mock.Mock()
            process.poll.return_value = None
            config, watched, started = run(process)
            self.assertEqual(config.get("--ctx-size"), str(tab.chosen.candidate.context))
            self.assertEqual(config.get("--ubatch-size"), str(tab.chosen.candidate.ubatch))
            self.assertIn("LLAMA_EXPERT_TRACE", config.env)
            self.assertEqual((config.get("--host"), "LLAMA_API_KEY" in config.env), ("127.0.0.1", False) if saved else ("0.0.0.0", True))
            self.assertEqual(bool(watched.call_args[0][2]), not saved)
            (app.folder / "serveur.log").write_bytes(b"cudaMalloc failed: out of memory")
            process.poll.return_value = 1
            app.read_live()
            self.assertIn("mémoire des cartes", self.errors.pop()[1])
            self.assertIsNone(app.live)
            if WINDOWS:  # the server has its own window, closing it is not an error
                self.assertIsNone(started.call_args[0][1])
                self.assertTrue(config.get("--log-file"))
                self.assertTrue(watched.call_args[0][1])
                process.poll.return_value = None
                run(process)
                process.poll.return_value = process.returncode = 0xC000013A
                app.read_live()
                self.assertIsNone(app.live)
                self.assertEqual(self.errors, [])
        tab.lan.set(False)
        chosen, tab.chosen = tab.chosen, None
        self.assertIsNone(run(mock.Mock())[0])  # a model that was only picked: explained, not started
        self.assertIn("optimisation", self.errors.pop()[1])
        tab.chosen = chosen

    def access(self, app, tab):
        """This PC only, then the local network: the launcher, the key and what the window shows."""
        def launch():
            with mock.patch("gartymoe.simple.autotune.open_launcher") as opened, mock.patch("gartymoe.simple.lan_address", return_value="192.0.2.7"):
                tab.launch()
            server, app.server = app.server, None
            return server, Path(opened.call_args[0][0]).read_text(encoding="utf-8")
        self.allow.reset_mock()
        server, text = launch()
        self.assertRegex(text, r"--host[\s\\^]+127\.0\.0\.1\s")
        self.assertRegex(text, r"LLAMA_ARG_ALIAS=.?big\b")
        self.assertNotIn("LLAMA_API_KEY", text)
        self.assertEqual((server.shared, server.key), ("", ""))
        self.allow.assert_not_called()
        self.assertFalse(tab.lan_frame.winfo_manager())

        with mock.patch("gartymoe.simple.lan_address", return_value="192.0.2.7"):
            tab.lan.set(True)
            tab.set_access()
        key = json.loads(tab.settings_path.read_text(encoding="utf-8"))["key"]
        self.assertGreaterEqual(len(key), 32)
        self.assertIn(f"http://192.0.2.7:{tab.port()}/v1", tab.lan_text.get())
        self.assertIn(key, tab.lan_text.get())
        self.assertTrue(tab.lan_frame.winfo_manager())
        server, text = launch()
        self.assertRegex(text, r"--host[\s\\^]+0\.0\.0\.0\s")
        self.assertIn(f"LLAMA_API_KEY={key}", text)
        self.assertEqual((server.shared, server.key), (f"http://192.0.2.7:{tab.port()}/v1", key))
        app.server, server.state = server, "ready"
        app.show_banner()
        self.assertIn("192.0.2.7", app.banner_detail.cget("text"))
        self.assertTrue(app.key_button.winfo_manager())
        app.copy_address()
        self.assertEqual(self.root.clipboard_get(), server.shared)
        app.server = None

        with mock.patch("gartymoe.simple.lan_address", return_value="192.0.2.7"):
            tab.ask_key.set(False)
            tab.set_access()
        self.assertNotIn(key, tab.lan_text.get())
        self.assertIn("Sans clé", tab.lan_note.cget("text"))
        self.assertIs(json.loads(tab.settings_path.read_text(encoding="utf-8"))["ask_key"], False)
        server, text = launch()
        self.assertRegex(text, r"--host[\s\\^]+0\.0\.0\.0\s")
        self.assertNotIn("LLAMA_API_KEY", text)
        self.assertEqual((server.shared, server.key), (f"http://192.0.2.7:{tab.port()}/v1", ""))
        app.server, server.state = server, "ready"
        app.show_banner()
        self.assertIn("sans clé", app.banner_detail.cget("text"))
        self.assertFalse(app.key_button.winfo_manager())
        app.server = None

        with socket.socket() as busy, mock.patch("gartymoe.simple.lan_address", return_value="192.0.2.7"), mock.patch("gartymoe.simple.messagebox") as box:
            before = tab.port()
            for wrong in ("", "80", "70000", "abcd"):
                tab.port_text.set(wrong)
                tab.set_port()
                self.assertEqual(tab.port(), 0)
                self.assertIn("1024", tab.lan_text.get())
                self.assertFalse(tab.port_ready())
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            tab.port_text.set(str(busy.getsockname()[1]))
            self.assertFalse(tab.port_ready())
            self.assertIn("déjà utilisé", box.showinfo.call_args[0][1])
            port = autotune.free_port(18200)
            tab.port_text.set(str(port))
            tab.set_port()
            self.assertIn(f"192.0.2.7:{port}/v1", tab.lan_text.get())
            self.assertEqual(json.loads(tab.settings_path.read_text(encoding="utf-8"))["port"], port)
            server, text = launch()
            self.assertRegex(text, rf"--port[\s\\^]+{port}\s")
            self.assertEqual((server.port, server.shared), (port, f"http://192.0.2.7:{port}/v1"))
            self.assertEqual(self.allow.call_args[0], (port, app.config.server))
            self.allow.return_value = False
            launch()  # the user said no: the server starts for this PC, with an explanation
            self.assertIn("autorisation", box.showwarning.call_args[0][1])
            self.allow.return_value = True
            tab.port_text.set(str(before))
            tab.set_port()

        with mock.patch("gartymoe.simple.lan_address", return_value="192.0.2.7"):
            tab.ask_key.set(True)
            tab.set_access()
            self.assertIn(key, tab.lan_text.get())  # the same key comes back
        tab.lan.set(False)
        tab.set_access()
        self.assertEqual(json.loads(tab.settings_path.read_text(encoding="utf-8"))["key"], key)  # kept for the next time

    def test_server_banner(self):
        """Loading, ready, then closed by the user; a second server is refused meanwhile."""
        app, code = self.app, [503]

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(code[0])
                self.end_headers()

            def log_message(self, *_):
                pass
        web = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=web.serve_forever, daemon=True).start()
        app.watch_server(web.server_port)
        self.wait(lambda: "démarre" in app.banner_title.cget("text"))
        self.assertFalse(app.banner_buttons.winfo_manager())
        self.assertFalse(app.server_closed())
        self.assertEqual(len(self.errors), 1)
        self.errors.clear()
        code[0] = 200
        self.wait(lambda: f"prêt : http://127.0.0.1:{web.server_port}" in app.banner_title.cget("text"))
        self.assertTrue(app.banner_buttons.winfo_manager())
        app.copy_address()
        self.assertEqual(self.root.clipboard_get(), app.server.url)
        web.shutdown()
        web.server_close()
        self.wait(lambda: "arrêté" in app.banner_title.cget("text"))
        self.assertTrue(app.server_closed())

    def test_task_banner(self):
        app, step = self.app, threading.Event()

        def work():
            app.phase("mesure", 0.5, 1.0)
            app.progress("[1/2] essai")
            step.wait(10)
            app.progress("suite")
        app.run("Essai", work)
        self.wait(lambda: "mesure : 75 %" in app.banner_title.cget("text"))
        self.assertIn("[1/2] essai", app.banner_detail.cget("text"))
        app.stop_task()
        step.set()
        self.wait(lambda: "annulé" in app.banner_title.cget("text"))
        app.run("Essai", lambda: 1 / 0)
        with self.assertRaises(AssertionError):  # the message box of the failure
            self.wait(lambda: False)
        app.show_banner()
        self.assertIn("échec", app.banner_title.cget("text"))

    def switch(self, app):
        """English and back: what was chosen and measured stays."""
        def texts(w):
            out = [str(w.cget("text"))] if "text" in w.keys() else []
            return out + [t for c in w.winfo_children() for t in texts(c)]
        self.addCleanup(i18n.set_language, "fr")
        tab = app.start
        tab.min_speed.set("")
        tab.min_context.set("32K")
        tab.level.set("approfondi")
        tab.uses[0][1].set(False)
        tab.select(next(r for r in tab.results if r.ok))
        app.targets[0]["mib"].set(123.0)
        app.activities[1]["weight"].set(2.5)
        app.log_text.insert("end", "journal gardé")
        results, chosen, plan = tab.results, tab.chosen, app.plan
        with mock.patch.object(app, "live", [1]):
            app.switch_language()
        self.assertEqual((len(self.errors), i18n.language()), (1, "fr"))  # refused while a server runs
        self.errors.clear()
        app.switch_language()
        self.root.update()
        tab = app.start
        self.assertEqual(self.errors, [])
        shown = texts(self.root)
        self.assertIn("Start the optimization", shown)
        self.assertIn("Français", shown)
        self.assertEqual([t for t in shown if any(c in t for c in "éèêàçù") and t != "Français"], [])
        self.assertEqual([app.tabs.tab(i, "text") for i in range(3)], ["Start", "Experts", "Activities"])
        self.assertEqual((tab.results, tab.chosen, app.plan), (results, chosen, plan))
        self.assertEqual((tab.level.get(), tab.min_context.get(), tab.uses[0][1].get(), app.targets[0]["mib"].get(), app.activities[1]["weight"].get()), ("thorough", "32K", False, 123.0, 2.5))
        self.assertEqual(tab.goals().level, "approfondi")
        self.assertTrue(tab.summary.get().startswith("Choice"))
        self.assertIn("journal gardé", app.log_text.get("1.0", "end"))
        self.assertEqual(json.loads((app.folder / i18n.SETTINGS).read_text(encoding="utf-8"))["language"], "en")
        app.mode.set("Frequency")
        app.order.set("Rank")
        app.draw()
        app.switch_language()
        self.root.update()
        self.assertEqual((app.start.level.get(), self.errors), ("approfondi", []))
        self.assertIn("Lancer l'optimisation", texts(self.root))


if __name__ == "__main__":
    unittest.main()
