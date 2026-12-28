"""Tab that controls another PC, and lets another PC control this one."""
from __future__ import annotations

import json
import queue
import socket
import sys
import threading
import time
import tkinter as tk
import urllib.request
import webbrowser
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

from . import autotune, firewall, hardware, remote, startup
from .config import Config
from .gguf import read_model
from .i18n import number, thousands, tr
from .lights import Lights, Picture
from .placement import Plan, PlacementError
from .remote import RemoteError
from .system import WINDOWS, default_server, engine_path, lan_address
from .views import grid, to_ppm

FILE = "distance.json"
PERIOD = 2.0


def explain(e: RemoteError) -> str:
    return {
        "unreachable": tr("L'autre PC ne répond pas. Vérifiez qu'il est allumé, que GartyMoE y est ouvert et que « Autoriser le contrôle de ce PC » y est coché. Si vous passez par un VPN, cochez-y aussi « Autoriser aussi mon VPN ».",
                          "The other PC does not answer. Check that it is on, that GartyMoE is open there and that \"Allow the control of this PC\" is checked there. If you go through a VPN, also check \"Also allow my VPN\" there."),
        "code": tr("Ce code n'est pas le bon. Regardez celui affiché sur l'autre PC et recommencez.", "This code is wrong. Look at the one shown on the other PC and try again."),
        "closed": tr("L'autre PC n'affiche plus de code. Cliquez dessus sur « Afficher un code », puis recommencez.", "The other PC no longer shows a code. Click \"Show a code\" there, then try again."),
        "forgotten": tr("L'autre PC ne reconnaît plus celui-ci. Associez-les de nouveau avec un code.", "The other PC no longer knows this one. Pair them again with a code."),
        "busy": tr("L'autre PC est occupé, une optimisation ou une mesure est en cours.", "The other PC is busy, an optimization or a measurement is running."),
        "port": tr("Un serveur que GartyMoE ne peut pas arrêter tourne déjà sur l'autre PC. Fermez sa fenêtre là-bas.", "A server that GartyMoE cannot stop is already running on the other PC. Close its window there."),
        "missing": tr("Cette configuration n'existe plus sur l'autre PC.", "This configuration no longer exists on the other PC."),
    }.get(e.kind, tr(f"L'autre PC a refusé : {e.detail or e.kind}", f"The other PC refused: {e.detail or e.kind}"))


class Here:
    """What the other PC sees of this one, and what it can do here. Called by the threads of the network."""
    def __init__(self, app):
        self.app, self.monitor, self.count = app, hardware.Monitor(), None
        self.lock = threading.Lock()

    def on_window(self, action):
        """Runs in the thread of the window and waits for its answer."""
        answer: queue.Queue = queue.Queue()

        def body():
            try:
                answer.put((action(), None))
            except (RemoteError, OSError, ValueError, tk.TclError) as e:
                answer.put((None, e if isinstance(e, RemoteError) else RemoteError("failed", str(e))))
        self.app.events.put(("call", body))
        try:
            value, error = answer.get(timeout=30)
        except queue.Empty:
            raise RemoteError("busy") from None
        if error:
            raise error
        return value

    def act(self, action: str, arguments: dict) -> dict:
        if action == "status":
            return self.status()
        if action == "list":
            return {"list": [{k: v for k, v in x.items() if k != "saved"} for x in self.known()]}
        if action == "experts":
            server = self.app.server
            if not (server and server.lights and server.alive):
                raise RemoteError("missing")
            return server.lights.since(int(arguments.get("since", 0)))
        with self.lock:  # one change at a time
            if action == "stop":
                self.stop()
            else:
                return self.start(str(arguments.get("id")), bool(arguments.get("experts")))
        return {}

    def known(self) -> list[dict]:
        return autotune.known(self.app.folder / "recherche")

    def status(self) -> dict:
        task, server, live = self.app.task, self.app.server, self.app.live
        out = {"task": None, "server": None, "load": self.monitor.read()}
        if task:
            out["task"] = {"name": task.name, "detail": task.detail, "fraction": task.fraction}
        if server:
            out["server"] = {"state": server.state, "address": server.shared, "key": server.key, "stop": bool(server.launched or live), "experts": bool(server.lights), **server.about}
            if server.state == "ready":
                out["server"].update(self.slot(server))
        return out

    def slot(self, server) -> dict:
        """Numbers only: the text of the conversation never leaves."""
        try:
            request = urllib.request.Request(server.url + "/slots", headers={"Authorization": f"Bearer {server.key}"} if server.key else {})
            with urllib.request.urlopen(request, timeout=3) as r:
                s = json.load(r)[0]
            done, now = int((s.get("next_token") or [{}])[0].get("n_decoded", 0)), time.monotonic()
            before, self.count = self.count, (s.get("id_task"), done, now)
            speed = (done - before[1]) / (now - before[2]) if before and before[0] == s.get("id_task") and done > before[1] and now > before[2] else None
            return {"context": int(s["n_ctx"]), "used": int(s.get("n_prompt_tokens", 0)), "working": bool(s["is_processing"]), "reading": bool(s["is_processing"]) and not done, "speed": speed}
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            return {}

    def stop(self) -> bool:
        """True if there was a server."""
        old = self.app.server.launched if self.app.server else None

        def body():
            app = self.app
            if app.live:
                app.stop_live()
            elif app.server and app.server.alive:
                if not app.server.launched:
                    raise RemoteError("port")
                app.server.stop()
            else:
                return False
            return True
        stopped, limit = self.on_window(body), time.monotonic() + 20
        while stopped and old and old.running() and time.monotonic() < limit:  # two models do not fit in the memory
            time.sleep(0.2)
        return stopped

    def start(self, ident: str, experts: bool = False) -> dict:
        item = next((x for x in self.known() if x["id"] == ident), None)
        if not item:
            raise RemoteError("missing")
        if self.app.task:
            raise RemoteError("busy")
        try:
            model = read_model(Config.load(item["saved"]).get("-m")).to_dict() if experts else None
        except (OSError, ValueError) as e:
            raise RemoteError("failed", str(e)) from None
        stopped = self.stop()
        port = self.on_window(self.app.start.port_for_others)
        limit = time.monotonic() + (20 if stopped else 0)
        while True:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)):
                    break
            if time.monotonic() > limit:
                raise RemoteError("port")
            time.sleep(0.5)
        return self.on_window(lambda: self.launch(item, port, model if model and model["n_expert"] else None))

    def launch(self, item: dict, port: int, model: dict | None = None) -> dict:
        if self.app.task:
            raise RemoteError("busy")
        config = Config.load(item["saved"])
        server = default_server()
        if server and server != config.server:  # measured by an older version with the same engine
            config.server, config.cwd = server, str(Path(server).parent) if config.cwd else ""
        errors = [str(p) for p in (config.server, config.env.get("LLAMA_EXPERT_PLACEMENT")) if p and not Path(p).is_file()]
        if errors:
            raise RemoteError("missing", errors[0])
        self.count = None
        trace = self.app.folder / f"distance-{time.time_ns()}.bin"
        if model:
            config.env.update({"LLAMA_EXPERT_TRACE": engine_path(trace), "LLAMA_EXPERT_TRACE_MAX_MIB": "2048"})
        self.app.start.launch_for_others(config, port, {"model": item["model"], "context": item["context"]})
        if model:
            server, plan = self.app.server, None
            try:
                plan = Plan.load(Path(item["saved"].removesuffix(".config.json") + ".json"))
            except (OSError, ValueError, PlacementError):
                pass  # without the colors of the cards
            server.lights = Lights(plan.device.shape if plan else (model["n_layer"] - model["n_auxiliary"], model["n_expert"]), plan.devices if plan else None, plan.device if plan else None)
            server.lights.follow(trace, model, lambda: server.alive and self.app.server is server)
        self.app.log(tr(f"lancé à distance : {item['model']}, {item['context']} tokens", f"started remotely: {item['model']}, {item['context']} tokens"))
        return {"closed": firewall.state(port, config.server, self.app.remote.settings.vpn) != (True, False)}


class RemoteTab:
    def __init__(self, app, frame: ttk.Frame):
        self.app, self.frame = app, frame
        self.settings = remote.Settings(app.folder / FILE)
        self.here = Here(app)
        self.host = remote.Host(self.settings, self.here.act, lambda: app.events.put(("call", self.paired)))
        self.client: remote.Client | None = None
        self.state: dict = {}
        self.items: list[dict] = []
        self.picture, self.photo = Picture(), None
        self.closed, self.watcher, self.timer, self.retry = threading.Event(), None, None, None
        self.build_other(frame)
        self.build_here(frame)
        self.show_peers()
        self.show_state()
        if self.settings.enabled:
            self.listen()
        if self.settings.hosts:
            self.use(next(iter(self.settings.hosts)))

    # this PC controls another one

    def build_other(self, frame):
        box = ttk.LabelFrame(frame, text=tr("Contrôler un autre PC", "Control another PC"), padding=10)
        box.pack(fill="both", expand=True)
        row = ttk.Frame(box)
        row.pack(fill="x")
        self.search_button = ttk.Button(row, text=tr("Chercher sur mon réseau", "Search my network"), command=self.search)
        self.search_button.pack(side="left")
        ttk.Label(row, text=tr("ou adresse :", "or address:")).pack(side="left", padx=(12, 4))
        self.address = tk.StringVar()
        entry = ttk.Combobox(row, textvariable=self.address, width=34)
        entry.pack(side="left")
        entry.bind("<Return>", lambda _: self.connect())
        self.entry = entry
        ttk.Button(row, text=tr("Connecter", "Connect"), command=self.connect).pack(side="left", padx=8)
        self.forget_button = ttk.Button(row, text=tr("Oublier ce PC", "Forget this PC"), command=self.forget_host)
        self.title = tk.StringVar()
        self.detail = tk.StringVar()
        ttk.Label(box, textvariable=self.title, font=("TkDefaultFont", 13, "bold")).pack(anchor="w", pady=(10, 0))
        ttk.Label(box, textvariable=self.detail, justify="left", wraplength=1100).pack(anchor="w", pady=(2, 8))
        self.panel = ttk.Frame(box)
        bar = ttk.Frame(self.panel)
        bar.pack(fill="x", side="bottom", pady=(8, 0))
        self.experts = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text=tr("Voir les experts s'allumer (peut ralentir un peu)", "See the experts light up (can be a little slower)"), variable=self.experts).pack(side="right")
        self.grid = ttk.Frame(self.panel)
        self.grid_text = tk.StringVar()
        ttk.Label(self.grid, textvariable=self.grid_text).pack(anchor="w", pady=(8, 2))
        self.canvas = tk.Canvas(self.grid, background="#1a1d24", highlightthickness=0, height=170)
        self.canvas.pack(fill="x")
        self.start_button = ttk.Button(bar, text=tr("Lancer sur l'autre PC", "Start on the other PC"), command=self.start)
        self.stop_button = ttk.Button(bar, text=tr("Arrêter le serveur", "Stop the server"), command=self.stop)
        self.web_button = ttk.Button(bar, text=tr("Ouvrir la discussion", "Open the chat"), command=lambda: webbrowser.open(self.server()["address"].removesuffix("/v1")))
        self.copy_button = ttk.Button(bar, text=tr("Copier l'adresse", "Copy the address"), command=lambda: self.app.copy(self.server()["address"]))
        self.key_button = ttk.Button(bar, text=tr("Copier la clé", "Copy the key"), command=lambda: self.app.copy(self.server()["key"]))
        for b in (self.start_button, self.stop_button, self.web_button, self.copy_button, self.key_button):
            b.pack(side="left", padx=(0, 8))
        self.list_text = ttk.Label(self.panel, text=tr("Modèles déjà réglés sur l'autre PC : choisissez une ligne, puis lancez.", "Models already tuned on the other PC: choose a line, then start."))
        self.list_text.pack(anchor="w", pady=(8, 4))
        self.models = self.table(self.panel, {"name": (tr("Modèle", "Model"), 420), "context": (tr("Contexte", "Context"), 120), "speed": (tr("Écriture", "Writing"), 110), "reading": (tr("Lecture", "Reading"), 110)}, 6)
        self.models.pack(fill="both", expand=True)
        self.models.bind("<<TreeviewSelect>>", lambda _: self.show_buttons())
        self.models.bind("<Double-1>", lambda _: self.start())

    @staticmethod
    def table(parent, columns: dict, height: int) -> ttk.Treeview:
        t = ttk.Treeview(parent, columns=list(columns), show="headings", height=height, selectmode="browse")
        for key, (title, width) in columns.items():
            t.heading(key, text=title)
            t.column(key, width=width, anchor="w" if key == "name" else "e", stretch=key == "name")
        return t

    def background(self, work, done, failed=None):
        """Network work, then done in the thread of the window."""
        def body():
            try:
                value = work()
            except RemoteError as e:
                self.app.events.put(("call", lambda e=e: (failed or self.fail)(e)))
            else:
                self.app.events.put(("call", lambda: done(value)))
        threading.Thread(target=body, daemon=True).start()

    def fail(self, e: RemoteError):
        messagebox.showerror(tr("Autre PC", "Other PC"), explain(e))

    def search(self):
        self.search_button.configure(state="disabled", text=tr("Recherche...", "Searching..."))

        def done(found):
            self.search_button.configure(state="normal", text=tr("Chercher sur mon réseau", "Search my network"))
            self.entry["values"] = [f"{address}  {name}" for address, name in found]
            if not found:
                messagebox.showinfo(tr("Autre PC", "Other PC"), tr("Aucun autre GartyMoE trouvé. Sur l'autre PC : ouvrez GartyMoE, onglet « À distance », et cochez « Autoriser le contrôle de ce PC ». Les deux PC doivent être sur la même box. Par un VPN, écrivez plutôt l'adresse affichée sur l'autre PC.",
                                                                  "No other GartyMoE was found. On the other PC: open GartyMoE, \"Remote\" tab, and check \"Allow the control of this PC\". Both PCs must be on the same router. Through a VPN, write the address shown on the other PC instead."))
                return
            self.address.set(self.entry["values"][0])
            if len(found) == 1:
                self.connect()
        self.background(remote.find, done)

    def connect(self):
        address = (self.address.get().split() or [""])[0]
        if not address:
            self.search()
            return
        for ident, h in self.settings.hosts.items():
            if h["address"] == address:
                self.use(ident)
                return
        code = simpledialog.askstring(tr("Associer les deux PC", "Pair the two PCs"), tr("Sur l'autre PC, cliquez sur « Afficher un code »,\npuis tapez ici les 6 chiffres. Une seule fois suffit.", "On the other PC, click \"Show a code\",\nthen type the 6 digits here. Once is enough."), parent=self.frame)
        if code:
            self.background(lambda: remote.pair(self.settings, address, code), self.use)

    def use(self, ident: str):
        self.client, self.state, self.items, self.picture = remote.Client(ident, self.settings.hosts[ident]), {}, [], Picture()
        self.address.set(f"{self.client.address}  {self.client.name}")
        self.show_state()
        if self.app.notice is not None and self.app.notice is self.app.no_card:
            self.app.notice = None  # this PC is used to control another one
        if not self.watcher:
            self.watcher = threading.Thread(target=self.watch, daemon=True)
            self.watcher.start()

    def forget_host(self):
        if self.client and messagebox.askyesno(tr("Autre PC", "Other PC"), tr(f"Oublier {self.client.name} ? Il faudra un nouveau code pour s'y reconnecter.", f"Forget {self.client.name}? A new code will be needed to connect again.")):
            self.settings.hosts.pop(self.client.id, None)
            self.settings.save()
            self.client, self.state = None, {}
            self.address.set("")
            self.show_state()

    shown = False  # set by the window, a hidden tab asks nothing

    def watch(self):
        """Follows the other PC while its tab is open."""
        lost, turn, listed, asked, after = 0, 0, None, None, 0.0
        while not self.closed.wait(0.3):
            client = self.client
            if client and self.shown and self.server().get("experts") and self.server().get("state") == "ready":
                try:
                    lit = client.do("experts", since=self.picture.when)
                    self.app.events.put(("call", lambda c=client, d=lit: self.light(c, d)))
                except RemoteError:
                    pass  # the next state will tell why
            if client and self.shown and (client is not asked or time.monotonic() >= after):
                turn, asked = turn + 1, client
                try:
                    state = client.do("status")
                    if lost or listed is not client or turn % 15 == 0:  # a search there can add some
                        state["list"], listed = client.do("list")["list"], client
                    lost = 0
                except RemoteError as e:
                    lost += 1
                    state = {"error": explain(e)}
                    if e.kind == "unreachable" and lost == 2:
                        self.look_again(client)
                after = time.monotonic() + PERIOD
                if not self.closed.is_set():
                    self.app.events.put(("call", lambda c=client, s=state: self.receive(c, s)))

    def look_again(self, client):
        """The router can give another address to the same PC: only the right one can sign."""
        for address, name in remote.find():
            if name == client.name and address != client.address:
                other = remote.Client(client.id, {**self.settings.hosts.get(client.id, {}), "name": name, "address": address, "key": client.key.hex()})
                try:
                    other.do("status")
                except RemoteError:
                    continue
                if client.id in self.settings.hosts:
                    self.settings.hosts[client.id]["address"] = client.address = address
                    self.settings.save()
                return

    def receive(self, client, state: dict):
        if client is not self.client:
            return
        self.state = state
        if "list" in state and state["list"] != self.items:
            self.items = state["list"]
            picked = self.models.selection()
            self.models.delete(*self.models.get_children())
            for x in self.items:
                self.models.insert("", "end", iid=x["id"], values=(x["model"], thousands(x["context"]), f"{number(x['speed'])} t/s", f"{number(x['prompt_speed'], 0)} t/s" if x["prompt_speed"] else ""))
            self.models.selection_set([i for i in picked if self.models.exists(i)])
        self.show_state()

    def light(self, client, d: dict):
        """Draws the experts of the other PC."""
        if client is not self.client or not self.server().get("experts"):
            return
        try:
            self.picture.receive(d)
        except (ValueError, KeyError, TypeError):
            return
        p = self.picture
        rows, columns = p.glow.shape
        w, h = max(1, (self.canvas.winfo_width() - 8) // columns), max(2, min(8, (120 if self.frame.winfo_height() < 640 else 200) // rows))
        rgb = grid(p.glow.shape, p.device, p.use, p.glow, "heat" if p.device is None else "device")
        self.photo = tk.PhotoImage(master=self.canvas, data=to_ppm(rgb, w, h), format="PPM")
        self.canvas.configure(height=rows * h + 4)
        self.canvas.delete("all")
        self.canvas.create_image(4, 2, image=self.photo, anchor="nw")
        where = ""
        if p.device is not None and p.glow.any():
            lit = [(p.glow[p.device == i] == 1).sum() for i in range(len(p.devices))]
            where = "   " + "   ".join(f"{name} {100 * n / max(1, sum(lit)):.0f} %" for name, n in zip(p.devices, lit))
        self.grid_text.set(tr(f"Experts en direct : une ligne par couche, une case par expert. {thousands(p.total)} activations{where}", f"Live experts: one row per layer, one cell per expert. {thousands(p.total)} activations{where}"))

    def server(self) -> dict:
        return self.state.get("server") or {}

    def show_state(self):
        if not self.client:
            self.title.set(tr("Aucun PC associé", "No paired PC"))
            self.detail.set(tr("Sur l'autre PC, ouvrez GartyMoE et cochez « Autoriser le contrôle de ce PC » dans ce même onglet. Puis cliquez ici sur « Chercher sur mon réseau ».",
                               "On the other PC, open GartyMoE and check \"Allow the control of this PC\" in this same tab. Then click \"Search my network\" here."))
            self.panel.pack_forget()
            self.forget_button.pack_forget()
            return
        self.forget_button.pack(side="left")
        name, s, task = self.client.name, self.server(), self.state.get("task")
        if "error" in self.state or not self.state:
            self.title.set(tr(f"{name} : non connecté", f"{name}: not connected") if self.state else tr(f"Connexion à {name}...", f"Connecting to {name}..."))
            self.detail.set(self.state.get("error", ""))
            self.panel.pack_forget()
            return
        lines = []
        if task:
            share = "" if task["fraction"] is None else f" {100 * task['fraction']:.0f} %"
            title = tr(f"{name} : {task['name']}{share}", f"{name}: {task['name']}{share}")
            lines.append(task["detail"])
        else:
            title = {"loading": tr(f"{name} : le modèle se charge...", f"{name}: the model is loading..."), "ready": tr(f"{name} : le modèle est prêt", f"{name}: the model is ready"),
                     "failed": tr(f"{name} : le serveur n'a pas démarré", f"{name}: the server did not start")}.get(s.get("state"), tr(f"{name} : aucun modèle lancé", f"{name}: no model is running"))
        if s.get("state") in ("loading", "ready"):
            text = s.get("model", "")
            if s.get("used") is not None and s.get("context"):
                text += tr(f"   {thousands(s['used'])} tokens utilisés sur {thousands(s['context'])}", f"   {thousands(s['used'])} tokens used out of {thousands(s['context'])}")
            elif s.get("context"):
                text += tr(f"   contexte de {thousands(s['context'])} tokens", f"   context of {thousands(s['context'])} tokens")
            if s.get("speed"):
                text += f"   {number(s['speed'])} t/s"
            elif "working" in s:
                text += tr("   lit un texte", "   reads a text") if s.get("reading") else tr("   écrit", "   writes") if s.get("working") else tr("   en attente", "   idle")
            lines.append(text)
            if s.get("state") == "ready" and not s.get("address"):
                lines.append(tr("Ce serveur n'est ouvert qu'à l'autre PC : relancez-le d'ici pour l'utiliser sur le réseau.", "This server is only open to the other PC: start it again from here to use it on the network."))
        load = self.state["load"]
        lines.append(tr(f"Processeur {load['cpu']} %   Mémoire vive {number(load['ram_used'] / 1024)} / {number(load['ram_total'] / 1024)} Gio", f"Processor {load['cpu']}%   System memory {number(load['ram_used'] / 1024)} / {number(load['ram_total'] / 1024)} GiB"))
        for g in load["gpus"]:
            memory = tr(f"{number(g['used'] / 1024)} / {number(g['total'] / 1024)} Gio", f"{number(g['used'] / 1024)} / {number(g['total'] / 1024)} GiB") if g["used"] is not None and g["total"] else ""
            lines.append("   ".join([g["name"], memory, *(f"{g[k]} {unit}" for k, unit in (("load", "%"), ("temperature", "°C"), ("watts", "W")) if g[k] is not None)]))
        self.title.set(title)
        self.detail.set("\n".join(x for x in lines if x))
        if s.get("experts") and s.get("state") == "ready":
            self.models.configure(height=3)
            self.grid.pack(fill="x", before=self.list_text)
        else:
            self.models.configure(height=6)
            self.grid.pack_forget()
            self.picture = Picture()
        self.panel.pack(fill="both", expand=True)
        self.show_buttons()

    def show_buttons(self):
        s, busy = self.server(), bool(self.state.get("task"))
        running = s.get("state") in ("loading", "ready")
        for b, ok in ((self.start_button, self.models.selection() and not busy), (self.stop_button, running and s.get("stop")), (self.web_button, s.get("state") == "ready" and s.get("address")),
                      (self.copy_button, running and s.get("address")), (self.key_button, running and s.get("key"))):
            b["state"] = "normal" if ok else "disabled"

    def start(self):
        picked = self.models.selection()
        if not picked or not self.client or self.state.get("task"):
            return
        if self.server().get("state") in ("loading", "ready") and not messagebox.askyesno(tr("Autre PC", "Other PC"), tr("Un modèle tourne déjà sur l'autre PC. L'arrêter et lancer celui-ci ?", "A model is already running on the other PC. Stop it and start this one?")):
            return
        client, experts = self.client, self.experts.get()
        self.title.set(tr(f"{client.name} : lancement...", f"{client.name}: starting..."))
        self.start_button["state"] = "disabled"

        def done(r):
            if r.get("closed"):
                messagebox.showwarning(tr("Autre PC", "Other PC"), tr("Le modèle démarre, mais le pare-feu de l'autre PC bloque ce port. Sur l'autre PC, décochez puis recochez « Autoriser le contrôle de ce PC » et répondez Oui.",
                                                                     "The model is starting, but the firewall of the other PC blocks this port. On the other PC, uncheck then check \"Allow the control of this PC\" and answer Yes."))
        self.background(lambda: client.do("start", id=picked[0], experts=experts), done)

    def stop(self):
        client = self.client
        if client and messagebox.askyesno(tr("Autre PC", "Other PC"), tr("Arrêter le modèle qui tourne sur l'autre PC ?", "Stop the model that runs on the other PC?")):
            self.background(lambda: client.do("stop"), lambda _: None)

    # another PC controls this one

    def build_here(self, frame):
        box = ttk.LabelFrame(frame, text=tr("Ce PC", "This PC"), padding=10)
        box.pack(fill="x", pady=(10, 0), side="bottom", before=frame.winfo_children()[0])
        self.enabled = tk.BooleanVar(value=self.settings.enabled)
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Checkbutton(row, text=tr("Autoriser le contrôle de ce PC", "Allow the control of this PC"), variable=self.enabled, command=self.switch).pack(side="left")
        self.startup = tk.BooleanVar(value=startup.enabled() if startup.program() else False)
        if startup.program():
            ttk.Checkbutton(row, text=tr("Ouvrir avec Windows", "Open with Windows"), variable=self.startup, command=self.switch_startup).pack(side="left", padx=(16, 0))
        self.code_button = ttk.Button(row, text=tr("Afficher un code", "Show a code"), command=self.show_code)
        self.code = tk.StringVar()
        self.code_label = ttk.Label(row, textvariable=self.code, font=("TkDefaultFont", 16, "bold"))
        self.vpn = tk.BooleanVar(value=self.settings.vpn)
        self.vpn_box = ttk.Checkbutton(row, text=tr("Autoriser aussi mon VPN", "Also allow my VPN"), variable=self.vpn, command=self.switch_vpn)
        self.here_text = ttk.Label(box)
        self.peers = ttk.Frame(box)
        self.note = ttk.Label(box, foreground="#666666", justify="left", wraplength=1100, text=tr(
            "Un PC associé peut surveiller celui-ci, lancer un modèle déjà réglé et l'arrêter, rien d'autre. Un modèle lancé à distance est ouvert au réseau local. GartyMoE doit rester ouvert ici.\nLes ordres sont signés, mais les échanges ne sont pas chiffrés : seulement sur un réseau de confiance.",
            "A paired PC can watch this one, start a model that is already tuned and stop it, nothing else. A model started remotely is open to the local network. GartyMoE must stay open here.\nThe orders are signed, but the exchanges are not encrypted: only on a network that you trust."))

    def switch_startup(self):
        try:
            startup.switch(self.startup.get())
        except OSError as e:
            self.startup.set(not self.startup.get())
            messagebox.showerror(tr("À distance", "Remote"), tr(f"Windows a refusé ce réglage : {e}", f"Windows refused this setting: {e}"))

    def listen(self) -> bool:
        try:
            self.host.start()
            return True
        except OSError as e:
            self.app.log(tr(f"contrôle à distance impossible : {e}", f"remote control failed: {e}"))
            return False

    def open_ports(self) -> bool:
        return firewall.allow(remote.PORT, sys.executable, (self.app.start.port_for_others(), default_server() or sys.executable), vpn=self.vpn.get())

    def switch_vpn(self):
        """The devices of a VPN do not have an address of the local network: the firewall stops them otherwise."""
        if not self.open_ports():
            self.vpn.set(not self.vpn.get())
            messagebox.showwarning(tr("À distance", "Remote"), tr("Windows n'a pas donné l'autorisation : rien n'a changé. Pour recommencer, cliquez de nouveau sur la case et répondez Oui.",
                                                                "Windows did not give the authorization: nothing has changed. To try again, click the box again and answer Yes."))
        self.settings.vpn = self.vpn.get()
        self.settings.save()

    def switch(self):
        if self.enabled.get():
            if not self.open_ports():
                messagebox.showwarning(tr("À distance", "Remote"), tr("Windows n'a pas donné l'autorisation : les autres PC ne pourront pas se connecter. Pour recommencer, cochez de nouveau la case et répondez Oui.",
                                                                    "Windows did not give the authorization: the other PCs will not be able to connect. To try again, check the box again and answer Yes."))
                self.enabled.set(False)
            elif not self.listen():
                messagebox.showerror(tr("À distance", "Remote"), tr("Un autre GartyMoE utilise déjà le contrôle à distance sur ce PC. Fermez-le, puis recommencez.", "Another GartyMoE already uses the remote control on this PC. Close it, then try again."))
                self.enabled.set(False)
        else:
            self.host.close_code()
            self.host.stop()
        self.settings.enabled = self.enabled.get()
        self.settings.save()
        self.code.set("")
        self.show_peers()
        if self.settings.enabled and not self.settings.peers:
            self.show_code()

    def show_code(self):
        code = self.host.new_code()
        self.code.set(f"{code[:3]} {code[3:]}")
        self.show_peers()

        def end():
            if self.code.get() == f"{code[:3]} {code[3:]}":
                self.host.close_code()
                self.code.set("")
        if self.timer:
            self.frame.after_cancel(self.timer)
        self.timer = self.frame.after(remote.CODE_SECONDS * 1000, end)

    def paired(self):
        self.code.set("")
        self.show_peers()
        name = list(self.settings.peers.values())[-1]["name"]
        self.app.status.set(tr(f"{name} peut maintenant contrôler ce PC", f"{name} can now control this PC"))

    def show_peers(self):
        for w in self.peers.winfo_children():
            w.destroy()
        if not self.settings.enabled:
            for w in (self.code_button, self.code_label, self.vpn_box, self.here_text, self.peers, self.note):
                w.pack_forget()
            if self.retry:
                self.frame.after_cancel(self.retry)
                self.retry = None
            return
        if WINDOWS:
            self.vpn_box.pack(side="left", padx=(16, 0))
        self.code_button.pack(side="left", padx=(16, 12))
        self.code_label.pack(side="left")
        self.show_address()
        for ident, p in self.settings.peers.items():
            row = ttk.Frame(self.peers)
            row.pack(anchor="w", pady=2)
            ttk.Label(row, text=tr(f"PC associé : {p['name']}", f"Paired PC: {p['name']}")).pack(side="left")
            ttk.Button(row, text=tr("Retirer", "Remove"), command=lambda i=ident: (self.host.forget(i), self.show_peers())).pack(side="left", padx=8)
        self.peers.pack(fill="x", pady=(6, 0)) if self.settings.peers else self.peers.pack_forget()
        self.note.pack(anchor="w", pady=(6, 0))

    def show_address(self):
        if self.retry:
            self.frame.after_cancel(self.retry)
            self.retry = None
        address = lan_address()
        if not address:  # just after the start of Windows, the network is not ready
            self.here_text.pack_forget()
            self.retry = self.frame.after(5000, self.show_address)
            return
        self.here_text.configure(text=tr(f"Adresse de ce PC : {address}   (à écrire sur l'autre PC s'il passe par un VPN, la recherche ne voit que le réseau local)",
                                         f"Address of this PC: {address}   (to write on the other PC if it goes through a VPN, the search only sees the local network)"))
        self.here_text.pack(anchor="w", pady=(6, 0), after=self.code_button.master)

    def close(self):
        if self.timer:
            self.frame.after_cancel(self.timer)
            self.timer = None
        if self.retry:
            self.frame.after_cancel(self.retry)
            self.retry = None
        self.client = None
        self.closed.set()
        self.host.stop()
        if self.watcher:
            self.watcher.join(1)
