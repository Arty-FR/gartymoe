"""Tab for beginners: a model, a use, a goal. The choice is made on a chart of the measured configurations."""
from __future__ import annotations

import json
import math
import re
import secrets
import socket
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import autotune, firewall, hardware, history, learn, remote, session
from .activity import Activity, ActivityError, merge
from .config import Config
from .dense import DenseTuner
from .autotune import LAUNCHER, LEVELS, Goals, Result, Tuner, choose, pareto
from .gguf import read_model, short_name
from .i18n import SETTINGS, number, thousands, tr
from .placement import Plan, PlacementError
from .system import default_server, lan_address

INK, MUTED, GRID, SURFACE, BLUE, GRAY, RED = "#191919", "#666666", "#e6e6e6", "#ffffff", "#257de0", "#a6a6a6", "#c62f2f"

OBSERVE = 0.33  # share of the time of a quick search spent to discover the uses


def status(r: Result) -> str:
    return tr({"memory": "mémoire insuffisante", "crash": "arrêt du serveur", "unstable": "résultats instables"}.get(r.status, r.status), {"memory": "not enough memory", "crash": "server stopped", "unstable": "unstable results"}.get(r.status, r.status))


def port_error() -> str:
    return tr("Port non valable : un nombre entre 1024 et 65535", "Not a valid port: a number between 1024 and 65535")


def level_name(key: str) -> str:
    return tr({"rapide": "rapide", "approfondi": "approfondi", "exhaustif": "exhaustif"}[key], {"rapide": "quick", "approfondi": "thorough", "exhaustif": "exhaustive"}[key])


def tokens(n: int) -> str:
    return "1M" if n == 1 << 20 else f"{n / 1024:.0f}K"


class Chart(tk.Canvas):
    """Speed against context. A click chooses a configuration."""
    LEFT, RIGHT, TOP, BOTTOM = 52, 24, 34, 44

    def __init__(self, parent, on_choose):
        super().__init__(parent, bg=SURFACE, highlightthickness=0, height=220)
        self.on_choose, self.results, self.chosen, self.points = on_choose, [], None, []
        self.bind("<Configure>", lambda _: self.draw())
        self.bind("<Motion>", self.hover)
        self.bind("<Leave>", lambda _: self.delete("tip"))
        self.bind("<Button-1>", self.click)

    def show(self, results: list[Result], chosen: Result | None):
        self.results, self.chosen = list(results), chosen
        self.draw()

    def scales(self):
        w, h = max(self.winfo_width(), 200), max(self.winfo_height(), 150)
        contexts = [r.candidate.context for r in self.results]
        lo, hi = math.log2(min(contexts)), math.log2(max(contexts))
        if hi - lo < 1:
            lo, hi = lo - 0.5, hi + 0.5
        top = max([r.speed for r in self.results if r.ok] or [1]) * 1.1
        step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 10**9) if top / s <= 5)
        top = math.ceil(top / step) * step
        x = lambda n: self.LEFT + 12 + (math.log2(n) - lo) / (hi - lo) * (w - self.LEFT - self.RIGHT - 24)
        y = lambda v: h - self.BOTTOM - v / top * (h - self.TOP - self.BOTTOM)
        return x, y, [i * step for i in range(round(top / step) + 1)], w, h

    def dot(self, x, y, r, color):
        self.create_oval(x - r, y - r, x + r, y + r, fill=color, outline=SURFACE, width=2)

    def draw(self):
        self.delete("all")
        self.points = []
        if not self.results:
            self.create_text(max(self.winfo_width(), 200) / 2, max(self.winfo_height(), 150) / 2, fill=MUTED, text=tr("Les configurations mesurées apparaîtront ici.", "The measured configurations will appear here."))
            return
        x, y, ticks, w, h = self.scales()
        for v in ticks:
            self.create_line(self.LEFT, y(v), w - self.RIGHT, y(v), fill=GRID)
            self.create_text(self.LEFT - 8, y(v), text=f"{v:g}", anchor="e", fill=MUTED)
        last = -99
        for n in sorted({r.candidate.context for r in self.results}):
            if x(n) - last >= 40:
                self.create_text(x(n), h - self.BOTTOM + 14, text=tokens(n), fill=MUTED)
                last = x(n)
        self.create_text(self.LEFT - 8, 12, text=tr("Tokens par seconde", "Tokens per second"), anchor="w", fill=MUTED)
        self.create_text(w - self.RIGHT, h - 10, text=tr("Contexte (tokens)", "Context (tokens)"), anchor="e", fill=MUTED)
        front = pareto(self.results)
        others = [r for r in self.results if r.ok and r not in front]
        failed = [r for r in self.results if not r.ok]
        if len(front) > 1:
            self.create_line(*[c for r in front for c in (x(r.candidate.context), y(r.speed))], fill=BLUE, width=2)
        for r in others:
            self.dot(x(r.candidate.context), y(r.speed), 5, GRAY)
        for r in front:
            self.dot(x(r.candidate.context), y(r.speed), 6, BLUE)
        for r in failed:
            self.create_text(x(r.candidate.context), y(0) - 9, text="✕", fill=RED, font=("TkDefaultFont", 11, "bold"))
        self.points = [(x(r.candidate.context), y(r.speed) if r.ok else y(0) - 9, r) for r in others + front + failed]
        right = w - self.RIGHT
        for show, mark, color, text in ((failed, "✕", RED, tr("Rejeté", "Rejected")), (others, "●", GRAY, tr("Autre essai", "Other trial")), (front, "●", BLUE, tr("Meilleur compromis", "Best compromise"))):
            if show:
                label = self.create_text(right, 12, text=text, anchor="e", fill=INK)
                left = self.bbox(label)[0]
                right = self.bbox(self.create_text(left - 4, 12, text=mark, anchor="e", fill=color))[0] - 14
        if self.chosen in self.results:
            cx, cy = x(self.chosen.candidate.context), y(self.chosen.speed)
            self.create_oval(cx - 11, cy - 11, cx + 11, cy + 11, outline=INK, width=2)
            side = "e" if cx > w * 0.6 else "w"
            # the front goes down to the right: above on the right side and below on the left side, the label stays off the line
            self.create_text(cx + (-16 if side == "e" else 16), cy + (16 if side == "e" else -14), anchor=side, fill=INK, font=("TkDefaultFont", 10, "bold"),
                             text=f"{number(self.chosen.speed)} t/s, {tokens(self.chosen.candidate.context)}")

    def nearest(self, e) -> tuple | None:
        near = min(self.points, key=lambda p: math.dist(p[:2], (e.x, e.y)), default=None)
        return near if near and math.dist(near[:2], (e.x, e.y)) <= 24 else None

    def hover(self, e):
        self.delete("tip")
        near = self.nearest(e)
        self.configure(cursor="hand2" if near and near[2].ok else "")
        if not near:
            return
        r = near[2]
        head = f"{number(r.speed)} tokens/s" if r.ok else tr("Rejeté : ", "Rejected: ") + status(r)
        rest = [tr(f"contexte {thousands(r.candidate.context)} tokens", f"context {thousands(r.candidate.context)} tokens")] + describe(r)
        side = "e" if near[0] > self.winfo_width() / 2 else "w"
        px = near[0] + (-20 if side == "e" else 20)
        a = self.create_text(px, near[1] + 6, text=head, anchor="n" + side, fill=INK, font=("TkDefaultFont", 10, "bold"), tags="tip")
        b = self.create_text(px, self.bbox(a)[3] + 2, text="\n".join(rest), anchor="n" + side, fill=MUTED, tags="tip")
        box = self.bbox(a, b)
        shift = min(0, self.winfo_height() - 8 - box[3])  # keep the box inside the canvas
        frame = self.create_rectangle(box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6, fill=SURFACE, outline="#bdbdbd", tags="tip")
        self.tag_raise(a, frame)
        self.tag_raise(b, frame)
        self.move("tip", 0, shift)

    def click(self, e):
        near = self.nearest(e)
        if near and near[2].ok:
            self.on_choose(near[2])


def describe(r: Result) -> list[str]:
    out, memory = [], tr("mémoire vive", "system memory")
    if r.experts_mib:
        out.append(tr("experts : ", "experts: ") + ", ".join(tr(f"{memory if k == 'CPU' else k} {number(v / 1024)} Gio", f"{memory if k == 'CPU' else k} {number(v / 1024)} GiB") for k, v in r.experts_mib.items()))
    elif r.layers_used:  # dense model
        out.append(tr("couches : ", "layers: ") + ", ".join(f"{memory if k == 'CPU' else k} {v}" for k, v in r.layers_used.items()))
    out.append(tr(f"microlot {r.candidate.ubatch}, MTP {r.candidate.draft or 'non'}, {r.candidate.threads} fils", f"micro-batch {r.candidate.ubatch}, MTP {r.candidate.draft or 'no'}, {r.candidate.threads} threads"))
    return out


def use_note(dense: bool) -> str:
    if dense:
        return tr("Ce modèle n'a pas d'experts : son réglage est le même\npour toutes les utilisations.", "This model has no experts: its settings are the same\nfor all the uses.")
    return tr("Ne gardez que vos usages : avec un très grand contexte,\nle modèle répond alors plus vite.", "Keep only what you do: with a very large context,\nthe model then answers faster.")


def scrolled(parent: ttk.Frame) -> ttk.Frame:
    """A column that can be scrolled when the window is too short for it, on a small laptop for example."""
    canvas = tk.Canvas(parent, highlightthickness=0, borderwidth=0, background=ttk.Style(parent).lookup("TFrame", "background") or parent.winfo_toplevel()["bg"])
    bar = ttk.Scrollbar(parent, command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    canvas.pack(side="left", fill="both", expand=True)
    inner = ttk.Frame(canvas)
    canvas.create_window(0, 0, window=inner, anchor="nw")

    def fit(_=None):
        canvas.configure(width=inner.winfo_reqwidth(), scrollregion=(0, 0, inner.winfo_reqwidth(), inner.winfo_reqheight()))
        if inner.winfo_reqheight() > canvas.winfo_height() > 1:
            bar.pack(side="right", fill="y", before=canvas)
        else:
            bar.pack_forget()
            canvas.yview_moveto(0)

    def wheel(delta):
        if bar.winfo_ismapped():
            canvas.yview_scroll(delta, "units")
    canvas.configure(yscrollincrement=20)
    for w in (inner, canvas):
        w.bind("<Configure>", fit)
    events = (("<MouseWheel>", lambda e: wheel(-2 if e.delta > 0 else 2)), ("<Button-4>", lambda e: wheel(-2)), ("<Button-5>", lambda e: wheel(2)))
    canvas.bind("<Enter>", lambda _: [canvas.bind_all(name, action) for name, action in events])
    canvas.bind("<Leave>", lambda _: [canvas.unbind_all(name) for name, _ in events])
    return inner


class StartTab:
    def __init__(self, app, frame: ttk.Frame):
        self.app = app
        self.results: list[Result] = []
        self.chosen: Result | None = None
        self.settings_path = app.folder / SETTINGS
        try:
            self.settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.settings = {}
        left = ttk.Frame(frame, padding=(0, 0, 14, 0))
        left.pack(side="left", fill="y")
        self.go = ttk.Button(left, text=tr("Lancer l'optimisation", "Start the optimization"), command=self.optimize)
        self.go.pack(side="bottom", anchor="w", pady=6)  # first, so that a small window never hides it
        left = scrolled(left)
        right = ttk.Frame(frame)
        right.pack(side="left", fill="both", expand=True)

        def title(text):
            ttk.Label(left, text=text, font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(10, 4))

        def line(text, var, values=None, width=10, unit=""):
            row = ttk.Frame(self.more if text.startswith(" ") else left)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=text.strip(), width=27).pack(side="left")
            w = ttk.Combobox(row, textvariable=var, values=values, state="readonly", width=width) if values else ttk.Entry(row, textvariable=var, width=width)
            w.pack(side="left")
            ttk.Label(row, text=unit).pack(side="left", padx=4)

        title(tr("1. Modèle", "1. Model"))
        self.model_text = tk.StringVar(value=tr("Choisissez un fichier GGUF. Pour un modèle en plusieurs parties,\nn'importe laquelle convient.", "Choose a GGUF file. For a model in several parts,\nany of them will do."))
        ttk.Button(left, text=tr("Choisir le modèle...", "Choose the model..."), command=self.pick_model).pack(anchor="w")
        ttk.Label(left, textvariable=self.model_text, justify="left", wraplength=360).pack(anchor="w", pady=4)
        title(tr("2. Utilisation", "2. Use"))
        self.uses, self.use_boxes = [], []
        for path in sorted(session.ACTIVITIES.glob("*.json")):
            var = tk.BooleanVar(value=True)
            box = ttk.Checkbutton(left, text=session.display_name(session.read_prompts(path.stem)), variable=var)
            box.pack(anchor="w")
            self.use_boxes.append(box)
            self.uses.append((path.stem, var))
        self.mine, self.mine_text = tk.BooleanVar(value=False), tk.StringVar(value=tr("Mes sessions réelles (aucune)", "My real sessions (none)"))
        self.mine_box = ttk.Checkbutton(left, textvariable=self.mine_text, variable=self.mine, state="disabled")
        self.mine_box.pack(anchor="w")
        self.use_note = ttk.Label(left, text=use_note(False), foreground=MUTED, justify="left")
        self.use_note.pack(anchor="w", pady=(4, 0))
        title(tr("3. Objectif", "3. Goal"))
        self.balance = tk.DoubleVar(value=0.3)
        ends = ttk.Frame(left)
        ends.pack(fill="x")
        ttk.Label(ends, text=tr("Vitesse maximale", "Maximum speed")).pack(side="left")
        ttk.Label(ends, text=tr("Contexte maximal", "Maximum context")).pack(side="right")
        ttk.Scale(left, from_=0, to=1, variable=self.balance, command=lambda _: self.choose()).pack(fill="x")
        self.min_context, self.min_speed = tk.StringVar(value=tr("aucun", "none")), tk.StringVar()
        line(tr("Contexte minimum", "Minimum context"), self.min_context, [tr("aucun", "none")] + [tokens(n) for n in autotune.CONTEXTS])
        line(tr("Vitesse minimale", "Minimum speed"), self.min_speed, unit="tokens/s")
        self.level_names = {k: level_name(k) for k in LEVELS}
        self.level = tk.StringVar(value=level_name("rapide"))
        line(tr("Recherche", "Search"), self.level, list(self.level_names.values()), 12)
        self.more = ttk.LabelFrame(left, text=tr("Limites (facultatif)", "Limits (optional)"), padding=6)
        self.more.pack(fill="x", pady=8)
        self.ram, self.rpc = tk.StringVar(), tk.StringVar(value=self.settings.get("rpc", ""))
        self.vram = tk.StringVar()
        line(tr(" Mémoire vive", " System memory"), self.ram, unit=tr("Gio", "GiB"))
        line(tr(" Mémoire de chaque GPU", " Memory of each GPU"), self.vram, unit=tr("Gio", "GiB"))
        line(tr(" GPU d'un autre PC (IP:port)", " GPU of another PC (IP:port)"), self.rpc, width=20)

        self.chart = Chart(right, self.select)
        self.chart.pack(fill="both", expand=True)
        self.summary = tk.StringVar(value=tr("Le modèle, sa quantification et le type de cache ne sont jamais modifiés.", "The model, its quantization and the type of the cache are never changed."))
        ttk.Label(right, textvariable=self.summary, justify="left", wraplength=780, padding=(0, 8)).pack(anchor="w")
        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=(0, 8))
        self.buttons = [ttk.Button(bar, text=tr("Lancer le serveur", "Start the server"), command=self.launch, state="disabled"), ttk.Button(bar, text=tr("Enregistrer le lanceur...", "Save the launcher..."), command=self.export, state="disabled")]
        for b in self.buttons:
            b.pack(side="left", padx=(0, 8))
        network = ttk.Frame(right)
        network.pack(fill="x", pady=(0, 8))
        self.lan = tk.BooleanVar(value=bool(self.settings.get("lan")))
        ttk.Label(network, text=tr("Qui peut utiliser le serveur :", "Who can use the server:")).pack(side="left")
        for text, value in ((tr("Ce PC seulement", "This PC only"), False), (tr("Réseau local", "Local network"), True)):
            ttk.Radiobutton(network, text=text, variable=self.lan, value=value, command=self.set_access).pack(side="left", padx=(10, 0))
        ttk.Label(network, text=tr("Port :", "Port:")).pack(side="left", padx=(18, 4))
        self.port_text = tk.StringVar()
        entry = ttk.Entry(network, textvariable=self.port_text, width=7)
        entry.pack(side="left")
        for event in ("<KeyRelease>", "<FocusOut>"):
            entry.bind(event, lambda _: self.set_port())
        self.lan_frame = ttk.Frame(right)
        self.lan_text = tk.StringVar()
        self.ask_key = tk.BooleanVar(value=self.settings.get("ask_key", True))
        self.key_check = ttk.Checkbutton(network, text=tr("Demander une clé", "Ask for a key"), variable=self.ask_key, command=self.set_access)
        self.lan_entry = ttk.Entry(self.lan_frame, textvariable=self.lan_text, state="readonly")
        self.lan_entry.pack(side="left")
        self.lan_note = ttk.Label(right, foreground=MUTED, justify="left", wraplength=780)
        self.learn = tk.BooleanVar(value=bool(self.settings.get("learn")))
        self.learn_box = ttk.Checkbutton(bar, text=tr("Apprendre de mes sessions", "Learn from my sessions"), variable=self.learn, command=self.save_settings)
        self.learn_box.pack(side="left", padx=(12, 8))
        self.forget_button = ttk.Button(bar, text=tr("Effacer mes sessions", "Erase my sessions"), command=self.forget, state="disabled")
        self.forget_button.pack(side="left")
        self.import_button = ttk.Button(bar, text=tr("Importer des sessions...", "Import sessions..."), command=self.import_history, state="disabled")
        self.import_button.pack(side="left", padx=8)
        ttk.Label(right, text=tr("L'apprentissage garde sur ce PC les numéros des experts utilisés, jamais le texte de vos conversations.", "Learning keeps the numbers of the experts used on this PC, never the text of your conversations."), foreground=MUTED).pack(anchor="w", pady=(0, 8))
        columns = {"context": tr("Contexte", "Context"), "speed": "Tokens/s", "prompt": tr("Lecture t/s", "Reading t/s"), "experts": tr("Réglages", "Settings"), "status": tr("Résultat", "Result")}
        self.table = ttk.Treeview(right, columns=list(columns), show="headings", height=8)
        for key, text in columns.items():
            self.table.heading(key, text=text)
            self.table.column(key, width={"experts": 390, "status": 135}.get(key, 95), stretch=key == "experts", anchor="w" if key in ("experts", "status") else "e")
        self.table.pack(fill="x")
        self.table.bind("<<TreeviewSelect>>", self.pick_row)
        self.network_row = network
        self.show_access()

    # change of language

    def state(self) -> dict:
        """What the user chose and measured, without any text of the current language."""
        plain = {k: getattr(self, k).get() for k in ("balance", "min_speed", "ram", "vram", "rpc", "mine", "learn", "port_text")}
        contexts = {tokens(n): n for n in autotune.CONTEXTS}
        return {"plain": plain, "context": contexts.get(self.min_context.get()), "level": next(k for k, name in self.level_names.items() if name == self.level.get()),
                "uses": [var.get() for _, var in self.uses], "results": self.results, "chosen": self.chosen}

    def restore(self, old: dict):
        for k, v in old["plain"].items():
            getattr(self, k).set(v)
        if old["context"]:
            self.min_context.set(tokens(old["context"]))
        self.level.set(level_name(old["level"]))
        for (_, var), v in zip(self.uses, old["uses"]):
            var.set(v)
        self.results, self.chosen = old["results"], old["chosen"]
        self.refresh(self.chosen)

    # model

    def pick_model(self):
        path = filedialog.askopenfilename(filetypes=[(tr("Modèles GGUF", "GGUF models"), "*.gguf")])
        if path:
            self.open_model(path)

    def open_model(self, path):
        # the engine of this version first, or an update would keep the old one
        server = default_server() or self.settings.get("server") or ""
        if not Path(server).is_file():
            server = filedialog.askopenfilename(title=tr("Où est llama-server ?", "Where is llama-server?"), filetypes=[(tr("Moteur", "Engine"), "llama-server*")])
            if not server:
                return
            self.settings.update(server=server)
        self.save_settings()
        rpc = self.settings["rpc"]

        def work():
            model = read_model(path)
            devices = hardware.detect(server, rpc)
            return autotune.base_config(server, model, devices, rpc), model, devices
        self.app.run(tr("Lecture du modèle", "Reading the model"), work, self.app.set_config)

    def set_model(self, model, devices):
        """Called by the application for a model chosen here and for an opened BAT."""
        parts = tr(f" en {len(model.files)} fichiers", f" in {len(model.files)} files") if len(model.files) > 1 else ""
        gpus = ", ".join(tr(f"{d.name} ({number(d.free_mib / 1024)} Gio libres)", f"{d.name} ({number(d.free_mib / 1024)} GiB free)") for d in devices)
        self.model_text.set(tr(f"{model.name}\n{number(model.size / 2**30)} Gio{parts}, contexte jusqu'à {tokens(model.n_ctx_train)}\n{gpus}", f"{model.name}\n{number(model.size / 2**30)} GiB{parts}, context up to {tokens(model.n_ctx_train)}\n{gpus}"))
        self.devices, self.results = devices, []
        self.port_text.set(str(self.settings.get("port") or self.app.config.get("--port") or 8080))
        self.show_access()
        self.count_sessions()
        self.refresh(None)

    def save_settings(self):
        self.settings.update(rpc=self.rpc.get().strip(), learn=self.learn.get(), lan=self.lan.get(), ask_key=self.ask_key.get())
        if self.lan.get() and not self.settings.get("key"):
            self.settings["key"] = secrets.token_hex(16)  # the same one afterwards, the other programs keep it
        self.settings_path.write_text(json.dumps(self.settings), encoding="utf-8")

    # access from other machines

    def port(self) -> int:
        """Port of the server, 0 without a model or if what is written is not a port."""
        text = self.port_text.get().strip()
        return int(text) if self.app.config and re.fullmatch(r"[0-9]{4,5}", text) and 1024 <= int(text) <= 65535 else 0

    def set_port(self):
        if self.port() and self.port() != self.settings.get("port"):
            self.settings["port"] = self.port()  # the same one afterwards, the other programs keep it
            self.save_settings()
        self.show_access()

    def port_ready(self) -> bool:
        """The port is valid and free; tells the user otherwise."""
        port = self.port()
        if not port:
            messagebox.showerror("Port", port_error())
            return False
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                messagebox.showinfo(tr("Serveur", "Server"), tr(f"Le port {port} est déjà utilisé, par un serveur ou un autre programme. Fermez-le ou choisissez un autre port.", f"Port {port} is already in use, by a server or another program. Close it or choose another port."))
                return False
        self.set_port()
        return True

    def shared(self) -> tuple[str, str]:
        """(address, key) for the other machines, empty when the server stays on this PC. No key if the user does not want one."""
        address = lan_address() if self.lan.get() else ""
        return (f"http://{address}:{self.port()}/v1", self.settings["key"] if self.ask_key.get() else "") if address else ("", "")

    def set_access(self):
        self.save_settings()
        self.show_access()

    def open_access(self):
        """Lets the other devices in, before the server starts: Windows blocks them otherwise."""
        if not self.lan.get():
            return
        remote_control = ((remote.PORT, sys.executable),) if self.app.remote.settings.enabled else ()  # one rule holds both ports
        if not firewall.allow(self.port(), self.app.config.server, *remote_control, vpn=bool(remote_control) and self.app.remote.settings.vpn):
            messagebox.showwarning(tr("Réseau local", "Local network"), tr("Windows n'a pas donné l'autorisation : le serveur marchera sur ce PC, mais pas depuis les autres appareils. Pour recommencer, relancez le serveur et répondez Oui.",
                                                                          "Windows did not give the authorization: the server will work on this PC, but not from the other devices. To try again, start the server again and answer Yes."))
            return

        def check(address=lan_address()):
            if firewall.public_network(address):
                self.app.events.put(("call", lambda: messagebox.showwarning(tr("Réseau local", "Local network"), tr(
                    "Windows considère votre réseau comme public et bloque les autres appareils. Si c'est votre réseau à la maison : Paramètres, Réseau et Internet, Propriétés, puis « Réseau privé ».",
                    "Windows treats your network as public and blocks the other devices. If this is your home network: Settings, Network & internet, Properties, then \"Private network\"."))))
        threading.Thread(target=check, daemon=True).start()

    def show_access(self):
        if not self.lan.get():
            self.lan_frame.pack_forget()
            self.key_check.pack_forget()
            self.lan_note.pack_forget()
            return
        if self.app.config and not self.port():
            text = port_error()
        elif not lan_address():
            text = tr("Aucun réseau local trouvé", "No local network found")
        elif not self.port():
            text = tr("L'adresse s'affiche après le choix du modèle", "The address is shown once the model is chosen")
        else:
            address, key = self.shared()
            text = tr(f"{address}   clé : {key}", f"{address}   key: {key}") if key else address
        self.lan_text.set(text)
        self.lan_entry.configure(width=max(34, len(text) + 1))
        self.lan_note.configure(text=(tr("Donnez l'adresse et la clé au programme de l'autre appareil.", "Give the address and the key to the program of the other device.") if self.ask_key.get() else
                                      tr("Sans clé : tous les appareils de votre réseau peuvent utiliser le modèle. Donnez seulement l'adresse à l'autre programme.", "No key: every device of your network can use the model. Only give the address to the other program."))
                                + tr(" Au premier lancement, Windows demande une autorisation : répondez Oui.\nLes échanges ne sont pas chiffrés : seulement sur un réseau de confiance, jamais depuis internet.",
                                     " At the first start, Windows asks for an authorization: answer Yes.\nThe exchanges are not encrypted: only on a network that you trust, never from the internet."))
        self.key_check.pack(side="left", padx=(18, 0))
        self.lan_frame.pack(anchor="w", pady=(0, 6), after=self.network_row)
        self.lan_note.pack(anchor="w", pady=(0, 8), after=self.lan_frame)

    def measured(self) -> Config | None:
        """Every setting of the chosen configuration, as it was measured."""
        if not self.chosen or not self.chosen.launcher:
            return None
        launcher = Path(self.chosen.launcher)
        saved = launcher.with_suffix(".config.json")
        return Config.load(saved if saved.is_file() or launcher.suffix == ".sh" else launcher)  # up to 0.1.1 only the BAT was kept

    def access(self) -> tuple[str, dict[str, str]]:
        """(address to listen on, variables of the server) for the access chosen here."""
        config, env = self.app.config, {}
        if not config.get("--alias") and not config.get("-a"):
            env["LLAMA_ARG_ALIAS"] = short_name(self.app.model.path)
        if self.lan.get() and self.ask_key.get():
            env["LLAMA_API_KEY"] = self.settings["key"]
        return "0.0.0.0" if self.lan.get() else "127.0.0.1", env

    def write(self, path) -> Path:
        """Launcher of the chosen configuration, with the access and the learning chosen here."""
        host, env = self.access()
        return autotune.write_launcher(self.chosen, path, {**(self.recording() or {}), **env}, host, self.port())

    # sessions of the user

    def sessions_folder(self) -> Path:
        return learn.folder_of(self.app.folder, self.app.model.to_dict())

    def count_sessions(self):
        dense = self.app.model.dense
        for box in (*self.use_boxes, self.learn_box):
            box["state"] = "disabled" if dense else "normal"
        self.use_note.configure(text=use_note(dense))
        if dense:  # nothing to learn: every part of the model is always used
            self.mine.set(False)
            for box in (self.mine_box, self.forget_button, self.import_button):
                box["state"] = "disabled"
            return
        folder = self.sessions_folder()
        learn.gather(folder, self.app.model.to_dict(), self.app.log)
        n = len(list(folder.glob("*.npz")))
        self.mine_text.set(tr(f"Mes sessions réelles ({n or 'aucune'})", f"My real sessions ({n or 'none'})"))
        self.mine_box["state"] = self.forget_button["state"] = "normal" if n else "disabled"
        self.import_button["state"] = "normal"
        if not n:
            self.mine.set(False)

    def import_history(self):
        """Hermes exports and others. The files are chosen by the user, their text is never written."""
        paths = filedialog.askopenfilenames(title=tr("Historiques de sessions (export Hermes, messages OpenAI, ShareGPT)", "Session histories (Hermes export, OpenAI messages, ShareGPT)"), filetypes=[("JSON", "*.jsonl *.json"), (tr("Tous", "All"), "*")])
        if not paths or not self.app.ready():
            return
        try:
            found = {s.key: s for p in paths for s in history.read_history(p)}
        except (history.HistoryError, OSError) as e:
            messagebox.showerror(tr("Historique", "History"), str(e))
            return
        folder, model, app = self.sessions_folder(), self.app.model, self.app
        picked, total = history.select(sorted(found.values(), key=lambda s: s.started), folder)
        if not picked:
            messagebox.showinfo(tr("Historique", "History"), tr("Ces sessions ont déjà été apprises.", "These sessions were already learned."))
            return
        if not messagebox.askyesno(tr("Historique", "History"), tr(f"{len(found)} session(s) lue(s), {len(picked)} à relire par le modèle : environ {thousands(total)} tokens et {max(1, round(total / 350 / 60))} minute(s).\n\n"
                                   "Tout reste sur ce PC. Aucun outil n'est exécuté, et seuls les numéros des experts utilisés sont gardés. Continuer ?", f"{len(found)} session(s) read, {len(picked)} for the model to read again: about {thousands(total)} tokens and {max(1, round(total / 350 / 60))} minute(s).\n\n"
                                   "Everything stays on this PC. No tool is run, and only the numbers of the experts used are kept. Continue?")):
            return
        devices = [d for d in self.devices if d.kind != "rpc"]  # the sessions do not leave this machine
        config = autotune.base_config(app.config.server, model, devices)

        def work():
            tuner = Tuner(config, model, devices, autotune.neutral_activity(model), Goals(use_rpc=False), app.folder / "recherche", app.progress)
            return history.replay(tuner.prepare(autotune.Candidate(32768, autotune.SMALL_UBATCH))[0], model.to_dict(), picked, folder, progress=app.progress)

        def done(n):
            self.count_sessions()
            app.log(tr(f"{n} session(s) apprise(s)", f"{n} session(s) learned"))
        app.run(tr("Lecture des sessions", "Reading the sessions"), work, done)

    def forget(self):
        if messagebox.askyesno(tr("Mes sessions", "My sessions"), tr("Effacer définitivement ce que l'application a appris de vos sessions avec ce modèle ?", "Erase for good what the application learned from your sessions with this model?")):
            try:
                learn.forget(self.sessions_folder())
            except PermissionError:
                messagebox.showinfo(tr("Mes sessions", "My sessions"), tr("Le serveur enregistre encore une session. Fermez-le puis recommencez.", "The server is still recording a session. Close it, then try again."))
            self.count_sessions()

    # search

    def goals(self) -> Goals:
        def value(var):
            text = var.get().strip().replace(",", ".")
            try:
                x = float(text) if text else 0.0
            except ValueError:
                raise ValueError(tr(f"nombre invalide : {var.get()}", f"invalid number: {var.get()}")) from None
            if x < 0:
                raise ValueError(tr(f"nombre negatif : {var.get()}", f"negative number: {var.get()}"))
            return x
        names = {tokens(n): n for n in autotune.CONTEXTS}
        gpu = value(self.vram)
        return Goals(balance=self.balance.get(), min_context=names.get(self.min_context.get(), 0), min_speed=value(self.min_speed), ram_limit_mib=int(value(self.ram) * 1024),
                     vram_limit_mib={d.id: int(gpu * 1024) for d in self.devices if d.kind == "gpu"} if gpu else {}, level=next(k for k, name in self.level_names.items() if name == self.level.get()))

    def refresh_buttons(self):
        """A button that cannot work now is gray."""
        busy = self.app.task is not None
        self.go["state"] = "disabled" if busy else "normal"
        for b in self.buttons:
            b["state"] = "normal" if self.chosen and not busy else "disabled"

    def optimize(self):
        if not self.app.ready(experts=False) or not self.app.server_closed():
            return
        uses = [key for key, var in self.uses if var.get()]
        try:
            goals = self.goals()
        except ValueError as e:
            messagebox.showerror(tr("Objectif", "Goal"), str(e))
            return
        self.count_sessions()
        dense = self.app.model.dense
        mine = learn.sessions(self.sessions_folder(), self.app.model.to_dict()) if self.mine.get() else []
        if not uses and not mine and not dense:
            messagebox.showinfo(tr("Utilisation", "Use"), tr("Cochez au moins une utilisation.", "Check at least one use."))
            return
        config, model, devices, folder = self.app.config.copy(), self.app.model, self.devices, self.app.folder
        config.close_access()  # chosen again when the launcher is written
        self.results = []
        self.refresh(None)

        self.observed = False  # uses discovered in this search

        def tune_dense():
            tuner = DenseTuner(config, model, devices, goals, folder / "recherche", progress=self.app.progress)
            tuner.on_result = lambda r: self.app.events.put(("call", lambda: self.add(r)))
            self.app.phase(tr("optimisation, mesure des configurations", "optimization, measuring the configurations"), 0.0, 1.0)
            return tuner.search()

        def work():
            activity = self.activity(config, model, devices, goals, uses, folder) if uses else learn.mix(mine)
            if uses and mine and len(mine) < learn.MIN_SESSIONS:
                self.app.progress(tr(f"{len(mine)} session(s) : il en faut au moins {learn.MIN_SESSIONS} pour vérifier leur placement, elles sont ignorées cette fois", f"{len(mine)} session(s): at least {learn.MIN_SESSIONS} are needed to check their placement, they are ignored this time"))
            self.app.events.put(("call", lambda: self.app.set_activity(activity)))
            tuner = Tuner(config, model, devices, activity, goals, folder / "recherche", self.app.progress, sessions=mine if uses else None)
            tuner.on_result = lambda r: self.app.events.put(("call", lambda: self.add(r)))
            if self.observed:
                self.app.phase(tr("optimisation, étape 2 sur 2, mesure des configurations", "optimization, step 2 of 2, measuring the configurations"), OBSERVE, 1.0)
            else:
                self.app.phase(tr("optimisation, mesure des configurations", "optimization, measuring the configurations"), 0.0, 1.0)
            return tuner.search()
        self.app.run(tr("Optimisation", "Optimization"), tune_dense if dense else work, lambda _: self.choose(),
                     tr("Le meilleur choix est entouré sur le graphique. Cliquez maintenant sur « Lancer le serveur ».", "The best choice is circled on the chart. Now click \"Start the server\"."))

    def activity(self, config, model, devices, goals, uses, folder) -> Activity:
        """The recorded activities; the missing ones are recorded first."""
        def load(key):
            try:
                a = Activity.load(folder / f"{key}.npz")
                return a if a.model["fingerprint"] == model.fingerprint else None
            except (OSError, ActivityError):
                return None
        found = {key: load(key) for key in uses}
        missing = [key for key, a in found.items() if a is None]
        if missing:
            self.observed = True
            self.app.progress(tr(f"Observation du modèle : {len(missing)} utilisation(s) à découvrir", f"Observing the model: {len(missing)} use(s) to discover"))
            self.app.phase(tr("optimisation, étape 1 sur 2, observation du modèle", "optimization, step 1 of 2, observing the model"), 0.0, OBSERVE)
            neutral = Tuner(config, model, devices, autotune.neutral_activity(model), goals, folder / "recherche", self.app.progress)
            first = neutral.prepare(autotune.Candidate(max(goals.min_context, 32768), autotune.SMALL_UBATCH))[0]
            for key, a in zip(missing, session.collect(first, model.to_dict(), [(key, 1.0) for key in missing], folder / "serveur.log", 256, "train", self.app.progress).values()):
                a.save(folder / f"{key}.npz")
                found[key] = a
        return merge([(a, 1.0) for a in found.values()])

    def add(self, r: Result):
        if r not in self.results:
            self.results.append(r)
        self.app.advance(len(self.results), LEVELS[self.goals().level][0])
        self.choose()

    # choice

    def choose(self):
        try:
            best = choose(self.results, self.goals())
        except ValueError:
            best = None
        self.refresh(best)

    def select(self, r: Result):
        self.refresh(r)

    def refresh(self, chosen: Result | None):
        if chosen and chosen is not self.chosen and not self.app.model.dense:
            try:
                self.app.set_plan(Plan.load(Path(chosen.launcher).with_suffix(".json")))  # for the tab of the experts
            except PlacementError as e:
                self.app.log(str(e))
        self.chosen = chosen
        self.chart.show(self.results, chosen)
        self.table.delete(*self.table.get_children())
        for i, r in enumerate(self.results):
            state = (tr("choisi", "chosen") if r is chosen else tr("correct", "good")) if r.ok else status(r)
            self.table.insert("", "end", iid=str(i), values=(tokens(r.candidate.context), number(r.speed) if r.ok else "", number(r.prompt_speed, 0) if r.prompt_speed else "", " | ".join(describe(r)), state))
        self.refresh_buttons()
        if chosen:
            context = thousands(chosen.candidate.context)
            self.summary.set(tr(f"Choix : {number(chosen.speed)} tokens par seconde avec un contexte de {context} tokens.\n", f"Choice: {number(chosen.speed)} tokens per second with a context of {context} tokens.\n")
                             + (tr(f"Lecture d'un long texte : {number(chosen.prompt_speed, 0)} tokens par seconde.\n", f"Reading of a long text: {number(chosen.prompt_speed, 0)} tokens per second.\n") if chosen.prompt_speed else "")
                             + tr("Vitesse mesurée avec des conversations courtes : elle baisse quand le contexte se remplit.", "Speed measured with short conversations: it goes down as the context fills up."))
        elif any(r.ok for r in self.results):
            self.summary.set(tr("Aucune configuration mesurée ne respecte le contexte ou la vitesse minimum. Assouplissez l'objectif.", "No measured configuration reaches the minimum context or speed. Relax the goal."))
        elif self.results:
            self.summary.set(tr("Aucune configuration n'a fonctionné pour l'instant. Le détail est dans le journal.", "No configuration has worked so far. The details are in the log."))

    def pick_row(self, _):
        picked = self.table.selection()
        if picked and int(picked[0]) < len(self.results):
            r = self.results[int(picked[0])]
            if r.ok and r is not self.chosen:
                self.refresh(r)

    def export(self):
        if not self.port():
            messagebox.showerror("Port", port_error())
            return
        path = filedialog.asksaveasfilename(defaultextension=LAUNCHER, filetypes=[(tr("Lanceur", "Launcher"), "*" + LAUNCHER)])
        if path and self.chosen:
            self.open_access()
            self.write(path)
            self.app.log(tr(f"lanceur créé : {path}", f"launcher created: {path}"))

    def recording(self) -> dict[str, str] | None:
        return learn.recording(self.sessions_folder()) if self.learn.get() and not self.app.model.dense else None

    def launch(self):
        if self.app.task:
            messagebox.showinfo(tr("Tâche en cours", "Task in progress"), tr("Attendez la fin de la tâche en cours ou annulez-la.", "Wait for the end of the current task or cancel it."))
            return
        if not self.app.server_closed() or not self.port_ready():
            return
        port = self.port()
        self.open_access()
        self.started(autotune.open_launcher(self.write(self.app.folder / f"serveur{LAUNCHER}")), port)

    def port_for_others(self) -> int:
        """The port that another PC will use, also before the choice of a model."""
        port = self.port() or self.settings.get("port")
        if not port:
            port = self.settings["port"] = autotune.free_port()
            self.save_settings()
        return port

    def launch_for_others(self, config: Config, port: int, about: dict):
        """Asked by a paired PC: a measured configuration, open to the local network. The access chosen here for this PC does not change."""
        if self.ask_key.get() and not self.settings.get("key"):
            self.settings["key"] = secrets.token_hex(16)
            self.save_settings()
        config.close_access()
        config.set("--host", "0.0.0.0")
        config.set("--port", str(port))
        key = self.settings["key"] if self.ask_key.get() else ""
        config.env["LLAMA_ARG_ALIAS"] = short_name(Path(config.get("-m")))
        if key:
            config.env["LLAMA_API_KEY"] = key
        path = self.app.folder / f"serveur{LAUNCHER}"
        path.write_text(config.to_shell() if LAUNCHER == ".sh" else config.to_bat(), encoding="utf-8", newline="")
        address = lan_address()
        self.started(autotune.open_launcher(path), port, about, (f"http://{address}:{port}/v1" if address else "", key))

    def started(self, launched, port: int, about: dict | None = None, shared: tuple[str, str] | None = None):
        self.app.watch_server(port, launched.window, *(self.shared() if shared is None else shared))
        self.app.server.launched = launched
        self.app.server.about = about or {"model": self.app.model.name, "context": self.chosen.candidate.context}
        if launched.window:
            self.app.status.set(tr(f"Serveur lancé dans sa propre fenêtre : http://127.0.0.1:{port}", f"Server started in its own window: http://127.0.0.1:{port}"))
