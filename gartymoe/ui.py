"""Desktop application: python -m gartymoe ui"""
from __future__ import annotations

import http.client
import json
import queue
import re
import sys
import threading
import time
import tkinter as tk
import traceback
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np

from . import __version__, hardware, i18n, session, startup, versions
from .activity import DECODE, TRACE_HEADER, Activity, ActivityError, merge, trace_header, trace_records
from .config import Config, start
from .gguf import read_model
from .i18n import thousands, tr
from .placement import DEFAULT_COSTS, Plan, Target, build_plan, device_mib, evaluate
from .lights import Lights
from .remote_tab import RemoteTab
from .simple import StartTab
from .system import WINDOWS, data_folder, engine_path, nvidia_driver, why_no_gpu
from .views import PALETTE, grid, rank_order, to_ppm


COLORS = {"work": ("#dcebff", "#0b3d78"), "good": ("#d9f2df", "#14532d"), "bad": ("#fde0e0", "#7f1d1d"), "off": ("#e8e8e8", "#333333")}  # background, text
WINDOW_CLOSED = (0, 0xC000013A)  # exit codes of a server stopped with Ctrl+C or by closing its window


class Cancelled(Exception):
    pass


class Task:
    """Work shown in the banner."""
    def __init__(self, name: str):
        self.name, self.detail, self.started = name, "", time.monotonic()
        self.low, self.high, self.fraction = 0.0, 1.0, None  # part of the bar of the current phase, None: unknown length


class Server:
    """Server started by the application, followed through its port."""
    def __init__(self, port: int, own_window: bool, shared: str = "", key: str = ""):
        """shared: address for the other machines of the local network, with its key, empty if the server asks for none."""
        self.port, self.own_window, self.state = port, own_window, "loading"  # loading, ready, stopped or failed
        self.shared, self.key = shared, key
        self.launched = None  # to stop it from here
        self.about: dict = {}  # model and context, for a PC that watches this one
        self.lights: Lights | None = None  # the experts that light up, for the same PC

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self.state in ("loading", "ready")

    def stop(self) -> None:
        self.launched.stop()
        self.state = "stopped"


class App:
    def __init__(self, root: tk.Tk, folder: Path):
        self.root, self.folder = root, folder
        folder.mkdir(parents=True, exist_ok=True)
        i18n.load(folder)
        self.config: Config | None = None
        self.model = None
        self.plan: Plan | None = None
        self.activity: Activity | None = None
        self.counts = self.glow = None
        self.devices: list = []
        self.live = None        # (process, log, trace path, read position)
        self.worker = None
        self.task: Task | None = None
        self.server: Server | None = None
        self.notice = None      # (color, title, detail) of the last task that ended
        self.no_card = None     # the same, when there is no card here
        self.cancel = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.photo = None
        self.dirty = True
        root.title(f"GartyMoE {__version__}")
        root.geometry(f"1320x{min(960, root.winfo_screenheight() - 90)}")  # room for the banner
        if versions.root() and WINDOWS:
            root.iconbitmap(default=sys.executable)  # the icon of the package
        if not WINDOWS:
            style = ttk.Style(root)
            style.theme_use("clam")
            style.configure(".", background="#f0f0f0")
            style.map("TCheckbutton", background=[("disabled", "#f0f0f0")])
            root.configure(bg="#f0f0f0")
            for font in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont"):
                tkfont.nametofont(font, root).configure(size=9)
            if versions.root() and (versions.root() / "gartymoe.png").is_file():
                root.iconphoto(True, tk.PhotoImage(master=root, file=versions.root() / "gartymoe.png"))
        root.minsize(900, 600)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.tick()
        threading.Thread(target=self.look_for_driver, daemon=True).start()

    def look_for_driver(self):
        """Says at once that the server cannot run here, instead of after the choice of a model."""
        if nvidia_driver() is None:
            def show():
                if self.remote.settings.hosts:
                    self.tabs.select(self.remote_frame)
                elif not (self.notice or self.server or self.task):
                    self.notice = self.no_card = ("off", tr("Pas de carte NVIDIA prête sur ce PC", "No NVIDIA card is ready on this PC"), why_no_gpu(None) + tr("\nCe PC peut quand même en piloter un autre : onglet « À distance ».", "\nThis PC can still control another one: \"Remote\" tab."))
            self.events.put(("call", show))

    # widgets

    def build(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text=tr("Ouvrir un BAT ou une configuration...", "Open a BAT or a configuration..."), command=self.open_config).pack(side="left")
        self.stop_button = ttk.Button(top, text=tr("Annuler la tâche", "Cancel the task"), command=self.stop_task, state="disabled")
        self.stop_button.pack(side="right")
        self.root_folder = versions.root()
        if self.root_folder:
            ttk.Button(top, text="Versions...", command=self.show_versions).pack(side="right", padx=8)
        ttk.Button(top, text=next(name for key, name in i18n.LANGUAGES.items() if key != i18n.language()), command=self.switch_language).pack(side="right")
        self.status = tk.StringVar(value=tr("Aucune configuration", "No configuration"))
        ttk.Label(top, textvariable=self.status).pack(side="right", padx=12)
        self.info = tk.StringVar(value=tr("Choisissez un modèle ci-dessous, ou ouvrez le BAT qui lance déjà llama-server : il ne sera pas modifié.", "Choose a model below, or open the BAT that already starts llama-server: it will not be changed."))
        info = ttk.Label(self.root, textvariable=self.info, padding=(10, 0, 10, 6), justify="left")
        info.pack(fill="x")
        info.bind("<Configure>", lambda e: info.configure(wraplength=e.width - 20))
        self.banner = tk.Frame(self.root, padx=14, pady=8)
        self.banner_title = tk.Label(self.banner, font=("TkDefaultFont", 13, "bold"), anchor="w")
        self.banner_detail = tk.Label(self.banner, anchor="w", justify="left")
        self.banner_bar = ttk.Progressbar(self.banner, maximum=1.0)
        self.banner_buttons = tk.Frame(self.banner)
        ttk.Button(self.banner_buttons, text=tr("Ouvrir dans le navigateur", "Open in the browser"), command=lambda: webbrowser.open(self.server.url)).pack(side="left")
        ttk.Button(self.banner_buttons, text=tr("Copier l'adresse", "Copy the address"), command=self.copy_address).pack(side="left", padx=8)
        self.key_button = ttk.Button(self.banner_buttons, text=tr("Copier la clé", "Copy the key"), command=lambda: self.copy(self.server.key))
        self.end_button = ttk.Button(self.banner_buttons, text=tr("Arrêter le serveur", "Stop the server"), command=lambda: self.server.stop())
        self.banner.bind("<Configure>", lambda e: self.banner_detail.configure(wraplength=max(200, e.width - 40)))
        self.banner_title.pack(fill="x")
        self.banner_detail.pack(fill="x")
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.no_experts: list[ttk.Label] = []  # shown over the tabs that only make sense with experts
        for title, build in ((tr("Démarrer", "Start"), self.build_start), ("Experts", self.build_grid), (tr("Activités", "Activities"), self.build_activities), ("Placement", self.build_placement), (tr("Mesures", "Measurements"), self.build_bench), (tr("À distance", "Remote"), self.build_remote), (tr("Journal", "Log"), self.build_log)):
            frame = ttk.Frame(self.tabs, padding=8)
            self.tabs.add(frame, text=title)
            build(frame)
            if build in (self.build_grid, self.build_activities, self.build_placement, self.build_bench):
                self.no_experts.append(self.explain_dense(frame))

    def explain_dense(self, frame) -> ttk.Label:
        return ttk.Label(frame, anchor="center", justify="center", font=("TkDefaultFont", 11), text=tr(
            "Ce modèle est dense : il n'a pas d'experts.\n\n"
            "Il se sert de toutes ses parties pour chaque mot : il n'y a donc rien à observer ni à trier ici.\n"
            "GartyMoE règle le partage des couches entre vos cartes, la taille des paquets et le MTP.\n\n"
            "Tout se passe dans l'onglet « Démarrer ».",
            "This model is dense: it has no experts.\n\n"
            "It uses all its parts for every word, so there is nothing to observe or to sort here.\n"
            "GartyMoE tunes the split of the layers between your cards, the size of the batches and MTP.\n\n"
            "Everything is in the \"Start\" tab."))

    def switch_language(self):
        """The widgets are built again in the other language, with what the user had chosen and measured."""
        if self.live or self.task:
            messagebox.showinfo(tr("Langue", "Language"), tr("Attendez la fin de la tâche en cours et arrêtez le serveur observé avant de changer de langue.", "Wait for the end of the current task and stop the observed server before changing the language."))
            return
        def value(var):
            try:
                return var.get()
            except tk.TclError:  # not a number: the default value comes back
                return None
        start, tab, texts = self.start.state(), self.tabs.index("current"), [w.get("1.0", "end-1c") for w in (self.log_text, self.report)]
        rows = [(r["source"], {k: value(r[k]) for k in ("on", "weight")}) for r in self.activities]
        targets = [{k: value(r[k]) for k in ("on", "mib", "fixed", "each")} for r in self.targets]
        numbers = {"tokens": value(self.tokens), "repeat": value(self.repeat)}

        def put(variables, old):
            for k, v in old.items():
                if v is not None:
                    variables[k].set(v)
        i18n.set_language(next(key for key in i18n.LANGUAGES if key != i18n.language()))
        self.start.settings["language"] = i18n.language()
        self.start.save_settings()
        self.remote.close()
        for w in self.root.winfo_children():
            w.destroy()
        self.build()
        for w, text in zip((self.log_text, self.report), texts):
            w.insert("1.0", text)
        put({"tokens": self.tokens, "repeat": self.repeat}, numbers)
        for source, _ in rows[len(self.activities):]:
            self.add_activity(source)
        for (_, old), new in zip(rows, self.activities):
            put(new, old)
        if self.config:
            self.show_config(self.devices)
            for old, new in zip(targets, self.targets):
                put(new, old)
            if self.plan:
                self.set_legend(self.plan.devices)
        self.start.restore(start)
        self.tabs.select(tab)

    def show_versions(self):
        """Update from a file chosen by the user, and return to an older version. Nothing is downloaded."""
        base, top = self.root_folder, tk.Toplevel(self.root)
        top.title(tr("Versions de GartyMoE", "Versions of GartyMoE"))
        top.transient(self.root)
        box = tk.Listbox(top, width=46, height=8)
        box.pack(padx=12, pady=(12, 6), fill="both", expand=True)
        ttk.Label(top, text=tr("Vos profils, réglages et résultats sont gardés dans toutes les versions.", "Your profiles, settings and results are kept in all the versions.")).pack(padx=12)

        def fill():
            box.delete(0, "end")
            for name in versions.installed(base):
                notes = [t for t, ok in ((tr("ouverte", "open"), name == __version__), (tr("utilisée au prochain démarrage", "used at the next start"), name == versions.current(base))) if ok]
                box.insert("end", name + (f"   ({', '.join(notes)})" if notes else ""))

        def act(action):
            picked = box.curselection()
            if not picked:
                return
            try:
                action(base, versions.installed(base)[picked[0]])
            except (versions.VersionError, OSError) as e:
                messagebox.showerror("Versions", str(e), parent=top)
            fill()

        def delete(base, name):
            if name == __version__:
                raise versions.VersionError(tr("cette version est ouverte", "this version is open"))
            if messagebox.askyesno("Versions", tr(f"Supprimer la version {name} ? Vos données ne sont pas touchées.", f"Delete version {name}? Your data is not touched."), parent=top):
                versions.remove(base, name)

        def use(base, name):
            versions.activate(base, name)
            if startup.program() and startup.enabled():
                startup.switch(True, name)

        def update():
            path = filedialog.askopenfilename(parent=top, title=tr("Archive de GartyMoE", "Archive of GartyMoE"), filetypes=[("Archive", "*.zip")])
            if path:
                def done(name):
                    if top.winfo_exists():
                        fill()
                    if messagebox.askyesno("Versions", tr(f"La version {name} est installée. L'utiliser au prochain démarrage ?", f"Version {name} is installed. Use it at the next start?")):
                        use(base, name)
                        if top.winfo_exists():
                            fill()
                self.run(tr("Installation de la mise à jour", "Installing the update"), lambda: versions.add(base, Path(path), self.progress), done)
        bar = ttk.Frame(top, padding=12)
        bar.pack(fill="x")
        ttk.Button(bar, text=tr("Utiliser cette version", "Use this version"), command=lambda: act(use)).pack(side="left")
        if WINDOWS:
            ttk.Button(bar, text=tr("Installer une archive...", "Install an archive..."), command=update).pack(side="left", padx=8)
        else:
            ttk.Label(top, text=tr("Pour mettre à jour, ouvrez le nouveau fichier AppImage.", "To update, open the new AppImage file.")).pack(padx=12, pady=(0, 12))
        ttk.Button(bar, text=tr("Supprimer", "Delete"), command=lambda: act(delete)).pack(side="left")
        fill()
        return top

    def build_remote(self, frame):
        self.remote = RemoteTab(self, frame)
        self.remote_frame = frame
        self.tabs.bind("<<NotebookTabChanged>>", lambda _: setattr(self.remote, "shown", self.tabs.select() == str(frame)))

    def build_start(self, frame):
        self.start = StartTab(self, frame)

    def build_grid(self, frame):
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        self.live_button = ttk.Button(bar, text=tr("Démarrer le serveur et observer", "Start the server and observe"), command=self.toggle_live)
        self.live_button.pack(side="left")
        self.mode, self.order, self.only = tk.StringVar(value=tr("Périphérique", "Device")), tk.StringVar(value=tr("Identifiant", "Number")), tk.StringVar(value=tr("Tous", "All"))
        self.zoom = tk.IntVar(value=0)
        for label, var, values in ((tr("Couleur", "Color"), self.mode, [tr("Périphérique", "Device"), tr("Fréquence", "Frequency")]), (tr("Ordre", "Order"), self.order, [tr("Identifiant", "Number"), tr("Rang", "Rank")]), (tr("Afficher", "Show"), self.only, [tr("Tous", "All")])):
            ttk.Label(bar, text=label).pack(side="left", padx=(14, 4))
            box = ttk.Combobox(bar, textvariable=var, values=values, state="readonly", width=13)
            box.pack(side="left")
            box.bind("<<ComboboxSelected>>", lambda _: self.redraw())
        self.only_box = box
        ttk.Label(bar, text="Zoom").pack(side="left", padx=(14, 4))
        ttk.Scale(bar, from_=0, to=12, variable=self.zoom, command=lambda _: self.redraw(), length=110).pack(side="left")
        ttk.Label(bar, text=tr("Chercher couche:expert", "Find layer:expert")).pack(side="left", padx=(14, 4))
        self.search = ttk.Entry(bar, width=9)
        self.search.pack(side="left")
        self.search.bind("<Return>", lambda _: self.find())
        self.legend = ttk.Frame(frame)
        self.legend.pack(fill="x", pady=6)
        area = ttk.Frame(frame)
        area.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(area, bg="#14181f", highlightthickness=0)
        ys, xs = ttk.Scrollbar(area, command=self.canvas.yview), ttk.Scrollbar(area, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.redraw())
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<ButtonPress-3>", lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind("<B3-Motion>", lambda e: self.canvas.scan_dragto(e.x, e.y, 1))
        self.detail = tk.StringVar(value=tr("Survolez un expert. Cliquez pour écrire le classement de sa couche dans le journal. Bouton droit pour déplacer.", "Point at an expert. Click to write the ranking of its layer in the log. Drag with the right button to move."))
        ttk.Label(frame, textvariable=self.detail, padding=(0, 6, 0, 0)).pack(fill="x")

    def build_activities(self, frame):
        ttk.Label(frame, text=tr("Chaque activité cochée est jouée sur un serveur lancé pour l'occasion. Le poids sert ensuite au calcul du placement.", "Each checked activity runs on a server started for the occasion. Its weight is then used to compute the placement.")).pack(anchor="w")
        self.rows = ttk.Frame(frame)
        self.rows.pack(fill="x", pady=8)
        self.activities: list[dict] = []
        for path in sorted(session.ACTIVITIES.glob("*.json")):
            self.add_activity(path.stem)
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        ttk.Button(bar, text=tr("Ajouter un fichier de prompts...", "Add a file of prompts..."), command=self.import_prompts).pack(side="left")
        ttk.Label(bar, text=tr("Tokens par prompt", "Tokens per prompt")).pack(side="left", padx=(16, 4))
        self.tokens = tk.IntVar(value=384)
        ttk.Spinbox(bar, from_=32, to=4096, increment=32, textvariable=self.tokens, width=7).pack(side="left")
        ttk.Button(bar, text=tr("Enregistrer les activités cochées", "Record the checked activities"), command=self.profile).pack(side="left", padx=16)
        ttk.Button(bar, text=tr("Afficher le mélange dans la grille", "Show the mix in the grid"), command=self.show_mix).pack(side="left")

    def add_activity(self, source: str):
        data = session.read_prompts(source)
        key = Path(source).stem
        row = {"source": source, "key": key, "on": tk.BooleanVar(value=True), "weight": tk.DoubleVar(value=1.0), "state": tk.StringVar()}
        r = len(self.activities)
        ttk.Checkbutton(self.rows, text=session.display_name(data), variable=row["on"]).grid(row=r, column=0, sticky="w")
        ttk.Label(self.rows, text=tr("poids", "weight")).grid(row=r, column=1, padx=(20, 4))
        ttk.Spinbox(self.rows, from_=0, to=100, increment=0.5, textvariable=row["weight"], width=6).grid(row=r, column=2)
        ttk.Label(self.rows, text=tr(f"{len(data['train'])} prompts, {len(data['validation'])} gardés pour la vérification", f"{len(data['train'])} prompts, {len(data['validation'])} kept for the check")).grid(row=r, column=3, padx=20, sticky="w")
        ttk.Label(self.rows, textvariable=row["state"]).grid(row=r, column=4, sticky="w")
        self.activities.append(row)

    def build_placement(self, frame):
        ttk.Label(frame, text=tr("Budget de mémoire pour les experts, du périphérique le plus rapide au plus lent. Le dernier reçoit tout ce qui reste.\n"
                              "Le contexte et le cache KV de la configuration ne changent pas : le budget doit leur laisser la place.", "Memory budget for the experts, from the fastest device to the slowest. The last one gets everything that is left.\n"
                              "The context and the KV cache of the configuration do not change: the budget must leave room for them."), justify="left").pack(anchor="w")
        self.targets_frame = ttk.Frame(frame)
        self.targets_frame.pack(fill="x", pady=8)
        self.targets: list[dict] = []
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        for text, command in ((tr("Calculer le placement", "Compute the placement"), self.compute), (tr("Ouvrir un plan...", "Open a plan..."), self.open_plan), (tr("Créer le BAT ou le script...", "Create the BAT or the script..."), self.export_launcher)):
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=(0, 8))
        self.report = tk.Text(frame, height=18, wrap="word")
        self.report.pack(fill="both", expand=True, pady=8)

    def build_bench(self, frame):
        ttk.Label(frame, text=tr("Vitesse sans profilage, sur les prompts de vérification des activités cochées. Les configurations sont alternées pour limiter l'effet des autres programmes.", "Speed without profiling, on the check prompts of the checked activities. The configurations alternate to limit the effect of other programs.")).pack(anchor="w")
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=8)
        ttk.Label(bar, text=tr("Répétitions", "Repetitions")).pack(side="left", padx=(0, 4))
        self.repeat = tk.IntVar(value=2)
        ttk.Spinbox(bar, from_=1, to=10, textvariable=self.repeat, width=4).pack(side="left")
        ttk.Button(bar, text=tr("Comparer la configuration ouverte et le plan", "Compare the open configuration and the plan"), command=self.compare).pack(side="left", padx=12)
        ttk.Button(bar, text=tr("Copier les résultats", "Copy the results"), command=self.copy_results).pack(side="left")
        columns = {"date": "Date", "name": "Configuration", "rate": "Tokens/s", "pass": tr("ms par passe", "ms per pass"), "median": tr("Médiane t/s", "Median t/s")}
        self.table = ttk.Treeview(frame, columns=list(columns), show="headings", height=16)
        for key, title in columns.items():
            self.table.heading(key, text=title)
            self.table.column(key, width=420 if key == "name" else 130, anchor="w" if key in ("name", "date") else "e")
        self.table.pack(fill="both", expand=True)
        self.history = self.folder / "mesures.jsonl"
        if self.history.exists():
            for line in self.history.read_text(encoding="utf-8").splitlines()[-200:]:
                self.add_result(json.loads(line))

    def build_log(self, frame):
        self.log_text = tk.Text(frame, wrap="word")
        bar = ttk.Scrollbar(frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.log_text.pack(fill="both", expand=True)

    # banner: what runs now, in large letters

    def banner_text(self) -> tuple | None:
        """(color, title, detail) of what matters most: the task, then the server, then the end of the last task."""
        if self.task:
            seconds = int(time.monotonic() - self.task.started)
            share = "" if self.task.fraction is None else tr(f" : {100 * self.task.fraction:.0f} %", f": {100 * self.task.fraction:.0f}%")
            return "work", tr(f"En cours : {self.task.name}{share}", f"In progress: {self.task.name}{share}"), f"{seconds // 60} min {seconds % 60:02} s   {self.task.detail}"
        s = self.server
        if not s:
            return self.notice
        window = tr("Gardez la fenêtre noire ouverte : la fermer arrête le serveur.", "Keep the black window open: closing it stops the server.") if s.own_window else ""
        if s.shared:
            window = (tr(f"Sur un autre appareil : adresse {s.shared} avec la clé d'accès. ", f"On another device: address {s.shared} with the access key. ") if s.key else
                      tr(f"Sur un autre appareil : adresse {s.shared}, sans clé. ", f"On another device: address {s.shared}, no key. ")) + window
        return {"loading": ("work", tr("Le serveur démarre...", "The server is starting..."), tr("Chargement du modèle, environ une minute. ", "Loading the model, about one minute. ") + window),
                "ready": ("good", tr(f"Le serveur est prêt : {s.url}", f"The server is ready: {s.url}"), window),
                "stopped": ("off", tr("Le serveur est arrêté", "The server has stopped"), ""),
                "failed": ("bad", tr("Le serveur n'a pas démarré", "The server did not start"), tr("Regardez le message dans la fenêtre noire.", "Look at the message in the black window.") if s.own_window else "")}[s.state]

    def show_banner(self):
        shown = self.banner_text()
        if not shown:
            self.banner.pack_forget()
            return
        color, title, detail = shown
        back, ink = COLORS[color]
        for w in (self.banner, self.banner_title, self.banner_detail, self.banner_buttons):
            w.configure(bg=back)
        self.banner_title.configure(text=title, fg=ink)
        self.banner_detail.configure(text=detail, fg=ink)
        if color == "work":
            fraction = self.task.fraction if self.task else None
            if fraction is None:
                self.banner_bar.configure(mode="indeterminate", value=time.monotonic() / 3 % 1)
            else:
                self.banner_bar.configure(mode="determinate", value=fraction)
            self.banner_bar.pack(fill="x", pady=(6, 0))
        else:
            self.banner_bar.pack_forget()
        if not self.task and self.server and self.server.state == "ready":
            self.key_button.pack(side="left") if self.server.key else self.key_button.pack_forget()
            self.end_button.pack(side="left", padx=8) if self.server.launched else self.end_button.pack_forget()
            self.banner_buttons.pack(anchor="w", pady=(6, 0))
        else:
            self.banner_buttons.pack_forget()
        self.banner.pack(fill="x", padx=8, pady=(0, 8), before=self.tabs)

    def phase(self, name: str, low: float, high: float):
        """From any thread: the task goes on with another part, from low to high on the bar."""
        def change():
            if self.task:
                self.task.name, self.task.low, self.task.high, self.task.fraction = name, low, high, low
        self.events.put(("call", change))

    def advance(self, done: int, total: int):
        if self.task and total:
            self.task.fraction = self.task.low + (self.task.high - self.task.low) * min(1.0, done / total)

    def copy(self, text: str):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def copy_address(self):
        self.copy(self.server.shared or self.server.url)

    def watch_server(self, port: int, own_window: bool = True, shared: str = "", key: str = ""):
        """Follows a server until it stops. The engine opens its port first, then answers once the model is loaded."""
        server = self.server = Server(port, own_window, shared, key)
        self.notice = None

        def body():
            seen, refused, limit = False, 0, time.monotonic() + 60
            while self.server is server and server.alive:
                try:
                    with urllib.request.urlopen(server.url + "/health", timeout=5) as r:
                        state, seen, refused = "ready" if r.status == 200 else "loading", True, 0
                except urllib.error.HTTPError:  # 503 while loading
                    state, seen, refused = "loading", True, 0
                except (OSError, http.client.HTTPException) as e:
                    if isinstance(getattr(e, "reason", e), TimeoutError):  # busy, not gone
                        state, refused = server.state, 0
                    else:
                        refused += 1
                        gone = refused >= 3 if seen else time.monotonic() > limit
                        state = server.state if not gone else "stopped" if server.state == "ready" else "failed"
                if state != server.state and server.alive:
                    self.events.put(("server", server, state))
                if state in ("stopped", "failed"):
                    return
                time.sleep(1)
        threading.Thread(target=body, daemon=True).start()

    # background work

    def log(self, text: str):
        """From any thread."""
        self.events.put(("log", text))

    def run(self, name: str, work, done=None, finished: str = ""):
        """finished: shown in the banner when the work succeeded."""
        if self.task:
            messagebox.showinfo(tr("Tâche en cours", "Task in progress"), tr("Attendez la fin de la tâche en cours ou annulez-la.", "Wait for the end of the current task or cancel it."))
            return
        self.cancel.clear()

        def body():
            try:
                self.events.put(("done", name, done, work(), finished))
            except Cancelled:
                self.events.put(("failed", name, None))
            except Exception as e:
                known = isinstance(e, (ValueError, OSError, RuntimeError))
                self.events.put(("failed", name, str(e) if known else traceback.format_exc()))
        self.status.set(name + "...")
        self.stop_button["state"] = "normal"
        self.task, self.notice = Task(name), None
        self.start.refresh_buttons()
        self.worker = threading.Thread(target=body, daemon=True)
        self.worker.start()

    def progress(self, text: str):
        self.log(text)
        self.events.put(("status", text))
        if self.cancel.is_set():
            raise Cancelled

    def stop_task(self):
        self.cancel.set()
        if self.task:
            self.task.name = tr("annulation après la requête en cours", "cancelling after the current request")
        self.status.set(tr("Annulation après la requête en cours...", "Cancelling after the current request..."))

    def tick(self):
        while True:
            try:
                e = self.events.get_nowait()
            except queue.Empty:
                break
            if e[0] == "log":
                self.log_text.insert("end", f"{datetime.now():%H:%M:%S}  {e[1]}\n")
                self.log_text.see("end")
            elif e[0] == "status":
                self.status.set(e[1])
                if self.task:
                    self.task.detail = e[1].strip()
                    if m := re.match(r"\[(\d+)/(\d+)\]", self.task.detail):
                        self.advance(int(m[1]), int(m[2]))
            elif e[0] == "server":
                if e[1].alive:  # not after a stop
                    e[1].state = e[2]
            elif e[0] == "call":
                e[1]()
            elif e[0] == "result":
                self.add_result(e[1])
            else:
                self.stop_button["state"] = "disabled"
                self.task = None
                self.start.refresh_buttons()
                if e[0] == "failed":
                    self.notice = ("bad", tr(f"{e[1]} : échec", f"{e[1]}: failed"), "") if e[2] else ("off", tr(f"{e[1]} : annulé", f"{e[1]}: cancelled"), "")
                    self.status.set(tr(f"{e[1]} : échec", f"{e[1]}: failed"))
                    self.log(tr(f"{e[1]} : {e[2] or 'annulé'}", f"{e[1]}: {e[2] or 'cancelled'}"))
                    if e[2]:
                        messagebox.showerror(e[1], e[2][-1500:])
                else:
                    self.status.set(tr(f"{e[1]} : terminé", f"{e[1]}: done"))
                    self.notice = ("good", tr(f"{e[1]} : terminé", f"{e[1]}: done"), e[4]) if e[4] else None
                    if e[2]:
                        e[2](e[3])
        self.read_live()
        self.show_banner()
        if self.dirty:
            self.draw()
        self.root.after(100, self.tick)

    def server_closed(self) -> bool:
        """Two servers do not fit in the memory of the GPUs."""
        if not (self.server and self.server.alive):
            return True
        messagebox.showinfo(tr("Serveur", "Server"), tr("Un serveur lancé par GartyMoE tourne encore. Fermez d'abord sa fenêtre.", "A server started by GartyMoE is still running. Close its window first."))
        return False

    # configuration

    def open_config(self):
        path = filedialog.askopenfilename(filetypes=[(tr("Lancement ou configuration", "Launcher or configuration"), "*.bat *.cmd *.json"), (tr("Tous", "All"), "*")])
        if path:
            self.load_config(path)

    def load_config(self, path):
        def work():
            config = Config.load(path)
            model = read_model(config.get("-m"))
            try:
                devices = hardware.detect(config.server, config.get("--rpc"))
            except RuntimeError as e:
                self.log(str(e))
                devices = []
            return config, model, devices
        self.run(tr("Lecture de la configuration", "Reading the configuration"), work, self.set_config)

    def set_config(self, result):
        self.config, self.model, self.devices = result
        m, c = self.model, self.config
        self.counts = None if m.dense else np.zeros((len(m.expert_sizes), m.n_expert), np.uint64)
        self.glow = None if m.dense else np.zeros(self.counts.shape, np.float32)
        self.activity = self.plan = None
        self.show_config(self.devices)
        for p in c.problems():
            self.log(tr("attention : ", "warning: ") + p)
        if m.caution():
            self.log(tr("attention : ", "warning: ") + m.caution())
        reason = m.unsupported_reason()
        if reason:
            messagebox.showwarning(tr("Modèle non pris en charge", "Model not supported"), reason)

    def show_config(self, devices):
        m, c = self.model, self.config
        experts = tr("modèle dense, sans experts", "dense model, no experts") if m.dense else tr(f"{m.n_expert} experts, {m.n_expert_used} actifs", f"{m.n_expert} experts, {m.n_expert_used} active")
        for label in self.no_experts:
            label.place(relwidth=1, relheight=1) if m.dense else label.place_forget()
        self.info.set(tr(f"{m.name} | {m.arch}, {m.n_layer} couches dont {m.n_auxiliary} auxiliaire, {experts}, {m.size / 2**30:.1f} Gio\n", f"{m.name} | {m.arch}, {m.n_layer} layers, {m.n_auxiliary} auxiliary, {experts}, {m.size / 2**30:.1f} GiB\n")
                      + tr(f"Contexte {c.get('--ctx-size') or 'par défaut'} | RPC : {c.get('--rpc') or 'non'} | MTP : {c.get('--spec-type') or 'non'} | ", f"Context {c.get('--ctx-size') or 'default'} | RPC: {c.get('--rpc') or 'no'} | MTP: {c.get('--spec-type') or 'no'} | ")
                      + " | ".join(tr(f"{d.id} {d.name} {d.free_mib} / {d.total_mib} Mio libres {d.link}", f"{d.id} {d.name} {d.free_mib} / {d.total_mib} MiB free {d.link}") for d in devices))
        for w in self.targets_frame.winfo_children():
            w.destroy()
        self.targets = []
        for i, title in enumerate((tr("Utiliser", "Use"), tr("Périphérique", "Device"), tr("Budget (Mio)", "Budget (MiB)"), tr("Coût fixe (ms)", "Fixed cost (ms)"), tr("Coût par expert (ms)", "Cost per expert (ms)"))):
            ttk.Label(self.targets_frame, text=title).grid(row=0, column=i, padx=8, sticky="w")
        used = c.get("--device").split(",")
        for r, d in enumerate(devices, 1):
            fixed, each = DEFAULT_COSTS[d.kind]
            row = {"id": d.id, "on": tk.BooleanVar(value=d.id in used or d.id == "CPU"), "mib": tk.DoubleVar(value=self.default_budget(d)), "fixed": tk.DoubleVar(value=fixed), "each": tk.DoubleVar(value=each)}
            ttk.Checkbutton(self.targets_frame, variable=row["on"]).grid(row=r, column=0)
            ttk.Label(self.targets_frame, text=f"{d.id}  {d.name}").grid(row=r, column=1, sticky="w", padx=8)
            for i, key in enumerate(("mib", "fixed", "each"), 2):
                ttk.Entry(self.targets_frame, textvariable=row[key], width=12).grid(row=r, column=i, padx=8)
            self.targets.append(row)
        self.start.set_model(m, devices)
        self.refresh_activities()
        self.set_legend([])
        self.redraw()

    def default_budget(self, d) -> float:
        """Keep the memory that the current tiers use, which is known to work with this context."""
        split = [int(x) for x in self.config.env.get("LLAMA_EXPERT_TIER_SPLIT", "").split(",") if x.strip().isdigit()]
        order = [x for x in ("CUDA0", "CUDA1", self.config.env.get("LLAMA_EXPERT_TIER2_RPC") or "CPU")]
        if len(split) == 3 and d.id in order:
            return round(split[order.index(d.id)] * sum(layer.expert_bytes for layer in self.model.main_layers) / 2**20 + 1)
        return round(d.free_mib * 0.5)

    def refresh_activities(self):
        for row in self.activities:
            path = self.folder / f"{row['key']}.npz"
            row["state"].set("")
            if path.exists() and self.model:
                try:
                    a = Activity.load(path)
                    row["state"].set(tr(f"enregistrée, {a.meta.get('passes', len(a.phase))} passes", f"recorded, {a.meta.get('passes', len(a.phase))} passes") if a.model["fingerprint"] == self.model.fingerprint else tr("enregistrée pour un autre modèle", "recorded for another model"))
                except ActivityError as e:
                    row["state"].set(str(e))

    # actions

    def ready(self, experts: bool = True) -> bool:
        """experts: what follows only makes sense with a MoE model."""
        if self.config and self.model and not self.model.unsupported_reason():
            if experts and self.model.dense:
                messagebox.showinfo("Configuration", tr("Ce modèle est dense : il n'a pas d'experts.", "This model is dense: it has no experts."))
                return False
            return True
        messagebox.showinfo("Configuration", tr("Ouvrez d'abord une configuration avec un modèle pris en charge.", "First open a configuration with a supported model."))
        return False

    def settings(self) -> Config | None:
        """Settings for a server: the ones chosen by the optimization, or the opened configuration. A model that was only picked has no context yet: the engine would take the largest one."""
        config = self.start.measured() or self.config.copy()
        if config.get("--fit") == "off" and not config.get("--ctx-size"):
            messagebox.showinfo("Configuration", tr("Lancez d'abord l'optimisation dans l'onglet « Démarrer » : elle choisit un contexte qui tient dans la mémoire.", "Start the optimization in the \"Start\" tab first: it chooses a context that fits in the memory."))
            return None
        return config

    def import_prompts(self):
        path = filedialog.askopenfilename(filetypes=[("Prompts", "*.json *.txt *.md")])
        if path:
            try:
                self.add_activity(path)
            except (ValueError, OSError, KeyError, session.SessionError) as e:
                messagebox.showerror("Prompts", str(e))

    def selected(self) -> list[dict]:
        return [r for r in self.activities if r["on"].get()]

    def profile(self):
        rows = self.selected()
        if not self.ready() or not rows:
            return
        config, model, tokens = self.settings(), self.model.to_dict(), self.tokens.get()
        if not config:
            return

        def work():
            for part, suffix in (("train", ""), ("validation", "-validation")):
                profiles = session.collect(config, model, [(r["source"], 1.0) for r in rows], self.folder / "serveur.log", tokens, part, self.progress)
                for row, a in zip(rows, profiles.values()):
                    a.save(self.folder / f"{row['key']}{suffix}.npz")
        self.run(tr("Enregistrement des activités", "Recording the activities"), work, lambda _: self.refresh_activities())

    def load_mix(self, suffix="") -> Activity:
        parts = [(Activity.load(self.folder / f"{r['key']}{suffix}.npz"), r["weight"].get()) for r in self.selected() if (self.folder / f"{r['key']}{suffix}.npz").exists()]
        parts = [(a, w) for a, w in parts if a.model["fingerprint"] == self.model.fingerprint and w > 0]
        if not parts:
            raise ActivityError(tr("aucune activité enregistrée pour ce modèle parmi celles qui sont cochées", "none of the checked activities is recorded for this model"))
        return merge(parts)

    def show_mix(self):
        if self.ready():
            try:
                self.activity = self.load_mix()
            except ActivityError as e:
                messagebox.showinfo(tr("Activités", "Activities"), str(e))
                return
            self.counts = self.activity.counts[DECODE].copy()
            self.mode.set(tr("Fréquence", "Frequency"))
            self.tabs.select(1)
            self.redraw()

    def compute(self):
        if not self.ready():
            return
        try:
            targets = [Target(t["id"], t["mib"].get(), t["fixed"].get(), t["each"].get()) for t in self.targets if t["on"].get()]
            activity = self.load_mix()
        except (tk.TclError, ActivityError) as e:
            messagebox.showerror("Placement", str(e))
            return
        try:
            check = self.load_mix("-validation")
        except ActivityError:
            check = None
        size = np.array(self.model.expert_sizes, float)

        def work():
            plan = build_plan(activity, size, targets)
            path = self.folder / f"plan-{datetime.now():%Y%m%d-%H%M%S}.json"
            plan.save(path)
            return plan, path, evaluate(plan.device, (check or activity).usage(), targets), device_mib(plan.device, size, len(targets)), check is not None
        self.run(tr("Calcul du placement", "Computing the placement"), work, self.show_plan)

    def show_plan(self, result):
        plan, path, r, mib, checked = result
        self.set_plan(plan)
        lines = [tr(f"Plan : {path}", f"Plan: {path}"), tr("Estimation sur les prompts de vérification, jamais vus par le calcul :", "Estimate on the check prompts, never seen by the computation:") if checked else tr("Estimation sur les données du calcul (optimiste) :", "Estimate on the data of the computation (optimistic):")]
        lines += [tr(f"  {d} : {m:.0f} Mio d'experts, utilisé dans {r['layers_used_per_pass'][d]:.1f} couches par passe, {100 * r['share_of_activations'][d]:.1f} % des activations", f"  {d}: {m:.0f} MiB of experts, used in {r['layers_used_per_pass'][d]:.1f} layers per pass, {100 * r['share_of_activations'][d]:.1f}% of the activations") for d, m in zip(plan.devices, mib)]
        self.report.insert("1.0", "\n".join(lines + [tr("Le gain réel se mesure dans l'onglet Mesures.", "The real gain is measured in the Measurements tab."), "", ""]))

    def set_activity(self, activity: Activity):
        self.activity = activity
        self.counts = activity.counts[DECODE].copy()
        self.redraw()

    def set_plan(self, plan: Plan):
        self.plan = plan
        self.set_legend(plan.devices)
        self.mode.set(tr("Périphérique", "Device"))
        self.redraw()

    def open_plan(self):
        path = filedialog.askopenfilename(initialdir=self.folder, filetypes=[("Plan", "*.json")])
        if path and self.ready():
            try:
                plan = Plan.load(path)
            except ValueError as e:
                messagebox.showerror("Plan", str(e))
                return
            if plan.model["fingerprint"] != self.model.fingerprint:
                messagebox.showerror("Plan", tr("Ce plan a été calculé pour un autre modèle.", "This plan was computed for another model."))
                return
            self.set_plan(plan)

    def planned_config(self) -> Config | None:
        config = self.settings()
        if config:
            path = (self.folder / "actuel.placement").resolve()
            self.plan.export_engine(path)
            config.use_placement(engine_path(path), self.plan.devices)
        return config

    def export_launcher(self):
        if not self.plan:
            messagebox.showinfo("Placement", tr("Calculez ou ouvrez d'abord un plan.", "First compute or open a plan."))
            return
        config = self.settings()
        path = config and filedialog.asksaveasfilename(defaultextension=".bat", filetypes=[("Windows", "*.bat"), ("Linux", "*.sh")])
        if not path:
            return
        placement = Path(path).with_suffix(".placement").resolve()
        self.plan.export_engine(placement)
        config.use_placement(engine_path(placement), self.plan.devices)
        text = config.to_shell() if path.endswith(".sh") else config.to_bat()
        Path(path).write_text(text, encoding="utf-8", newline="")
        self.report.insert("1.0", f"{path}\n\n{text}\n\n")

    def compare(self):
        if not self.ready():
            return
        if not self.plan:
            messagebox.showinfo(tr("Mesures", "Measurements"), tr("Calculez ou ouvrez d'abord un plan.", "First compute or open a plan."))
            return
        planned = self.planned_config()
        if not planned:
            return
        prompts = [p for r in self.selected() for p in session.read_prompts(r["source"])["validation"]]
        pairs = [(tr("configuration ouverte", "open configuration"), self.config.copy() if self.config.get("--ctx-size") else self.settings()), ("plan", planned)]
        repeat = self.repeat.get()

        def work():
            for i in range(repeat):
                for name, config in pairs:
                    self.log(tr(f"mesure {i + 1}/{repeat} : {name}", f"measurement {i + 1}/{repeat}: {name}"))
                    r = session.bench(config, prompts, self.folder / "serveur.log", repeat=1, progress=self.progress)
                    r.pop("runs")
                    r.update(date=f"{datetime.now():%Y-%m-%d %H:%M}", name=f"{name} ({self.model.name})")
                    with open(self.history, "a", encoding="utf-8") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    self.events.put(("result", r))
        self.run(tr("Mesures", "Measurements"), work)

    def add_result(self, r: dict):
        self.table.insert("", 0, values=(r["date"], r["name"], f"{r['tokens_per_second']:.2f}", f"{r['ms_per_pass']:.2f}", f"{r['median']:.2f}"))

    def copy_results(self):
        lines = ["\t".join(map(str, self.table.item(i, "values"))) for i in self.table.selection() or self.table.get_children()]
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines))
        self.status.set(tr(f"{len(lines)} ligne(s) copiée(s)", f"{len(lines)} line(s) copied"))

    # live view

    def toggle_live(self):
        if self.live:
            self.stop_live()
        elif self.ready() and not self.task and self.server_closed() and self.start.port_ready():
            config = self.planned_config() if self.plan else self.settings()
            if not config:
                return
            self.start.open_access()
            host, env = self.start.access()
            config.close_access()
            config.set("--host", host)
            config.set("--port", str(self.start.port()))
            config.env.update(env)
            trace = self.folder / "direct.bin"
            trace.unlink(missing_ok=True)
            config.env.update({"LLAMA_EXPERT_TRACE": engine_path(trace), "LLAMA_EXPERT_TRACE_MAX_MIB": "2048"})
            output, log = self.folder / "serveur.log", None
            if WINDOWS:  # in its own window, as with the other button: the engine writes the file itself
                output.unlink(missing_ok=True)
                config.set("--log-file", engine_path(output))
            else:
                log = open(output, "wb")
            self.live = [start(config, log), log, trace, 0]
            self.counts[:] = 0
            self.live_button["text"] = tr("Arrêter le serveur", "Stop the server")
            self.watch_server(int(config.get("--port", "8080")), WINDOWS, *self.start.shared())
            if self.server:
                self.server.about = {"model": self.model.name, "context": int(config.get("-c") or 0)}
                self.server.lights = Lights(self.counts.shape, self.plan.devices if self.plan else None, self.plan.device if self.plan else None)
            self.status.set(tr(f"Serveur en cours de chargement, http://127.0.0.1:{config.get('--port', '8080')}", f"The server is loading, http://127.0.0.1:{config.get('--port', '8080')}"))

    def stop_live(self):
        process, log, trace, _ = self.live
        self.live = self.server = None
        process.kill()
        process.wait()
        if log:
            log.close()
        trace.unlink(missing_ok=True)
        self.live_button["text"] = tr("Démarrer le serveur et observer", "Start the server and observe")
        self.status.set(tr("Serveur arrêté", "Server stopped"))

    def read_live(self):
        if self.glow is not None and self.glow.any():
            self.glow *= 0.8
            self.glow[self.glow < 0.03] = 0
            self.dirty = True
        if not self.live:
            return
        process, _, trace, pos = self.live
        if process.poll() is not None:
            code = process.returncode
            self.stop_live()
            if code in WINDOW_CLOSED:
                return
            output = self.folder / "serveur.log"
            if output.exists() and b"out of memory" in output.read_bytes():
                messagebox.showerror(tr("Serveur", "Server"), tr("La mémoire des cartes graphiques ne suffit pas. Fermez les programmes qui les utilisent, ou choisissez un contexte plus petit sur le graphique.", "The graphics cards do not have enough memory. Close the programs that use them, or choose a smaller context on the chart."))
                return
            messagebox.showerror(tr("Serveur", "Server"), tr(f"Le serveur s'est arrêté (code {code}). Voir {self.folder / 'serveur.log'}", f"The server stopped (code {code}). See {self.folder / 'serveur.log'}"))
            return
        if not trace.exists():
            return
        try:
            with open(trace, "rb") as f:
                if pos == 0:
                    head = f.read(TRACE_HEADER)
                    if len(head) < TRACE_HEADER:
                        return
                    trace_header(head, self.model.to_dict())
                    pos = TRACE_HEADER
                f.seek(pos)
                data = f.read(4 << 20)
            end, n = 0, len(self.counts)
            for end, _, _, _, table in trace_records(data, 0, self.model.n_layer, self.model.n_expert):
                self.counts += table[:n]
                self.glow[table[:n] > 0] = 1
                if self.server and self.server.lights:
                    self.server.lights.add(table[:n])
        except ActivityError as e:
            self.log(str(e))
            self.stop_live()
            return
        if end:
            self.dirty = True
            self.status.set(tr(f"{thousands(int(self.counts.sum()))} activations observées", f"{thousands(int(self.counts.sum()))} activations observed"))
        self.live[3] = pos + end

    # grid

    def set_legend(self, devices):
        for w in self.legend.winfo_children():
            w.destroy()
        for i, d in enumerate(devices):
            color = "#%02x%02x%02x" % tuple(int(x * 0.75) for x in PALETTE[i % len(PALETTE)])
            tk.Label(self.legend, text=f" {d} · {int((self.plan.device == i).sum())} experts ", bg=color, fg="white").pack(side="left", padx=(0, 6))
        self.only_box["values"] = [tr("Tous", "All"), *devices]
        self.only.set(tr("Tous", "All"))

    def redraw(self):
        self.dirty = True

    def cell(self) -> tuple[int, int]:
        n_layer, n_expert = self.counts.shape
        w = max(1, (self.canvas.winfo_width() - 40) // n_expert) + round(self.zoom.get())
        h = max(4, (self.canvas.winfo_height() - 10) // n_layer) + round(self.zoom.get())
        return w, h

    def view_order(self):
        return rank_order(self.counts) if self.order.get() == tr("Rang", "Rank") else None

    def draw(self):
        self.dirty = False
        self.canvas.delete("all")
        if self.counts is None:
            return
        w, h = self.cell()
        only = self.plan.devices.index(self.only.get()) if self.plan and self.only.get() in self.plan.devices else None
        rgb = grid(self.counts.shape, self.plan.device if self.plan else None, self.counts, self.glow, "heat" if self.mode.get() == tr("Fréquence", "Frequency") else "device", only, self.view_order())
        self.photo = tk.PhotoImage(data=to_ppm(rgb, w, h), format="PPM")
        self.canvas.create_image(34, 4, image=self.photo, anchor="nw")
        for il in range(rgb.shape[0]):
            if h >= 11 or il % 5 == 0:
                self.canvas.create_text(28, 4 + (il + 0.5) * h, text=str(il), fill="#9aa4b2", anchor="e", font=("Segoe UI", 8))
        self.canvas.configure(scrollregion=(0, 0, 40 + rgb.shape[1] * w, 10 + rgb.shape[0] * h))

    def locate(self, event):
        if self.counts is None:
            return None
        w, h = self.cell()
        il, col = int((self.canvas.canvasy(event.y) - 4) // h), int((self.canvas.canvasx(event.x) - 34) // w)
        if not (0 <= il < self.counts.shape[0] and 0 <= col < self.counts.shape[1]):
            return None
        order = self.view_order()
        return il, int(order[il, col]) if order is not None else col

    def describe(self, il: int, expert: int) -> str:
        c = self.counts[il]
        rank = int((c > c[expert]).sum()) + 1
        where = tr(f", sur {self.plan.devices[self.plan.device[il, expert]]}", f", on {self.plan.devices[self.plan.device[il, expert]]}") if self.plan else ""
        return tr(f"Couche {il}, expert {expert}{where} : {int(c[expert])} activations, rang {rank}, {100 * c[expert] / max(1, c.sum()):.2f} % de la couche", f"Layer {il}, expert {expert}{where}: {int(c[expert])} activations, rank {rank}, {100 * c[expert] / max(1, c.sum()):.2f}% of the layer")

    def hover(self, event):
        at = self.locate(event)
        if at:
            self.detail.set(self.describe(*at))

    def click(self, event):
        at = self.locate(event)
        if at:
            order = rank_order(self.counts[at[0]:at[0] + 1])[0]
            self.log(self.describe(*at) + tr("\n          classement : ", "\n          ranking: ") + " ".join(f"{e}:{int(self.counts[at[0], e])}" for e in order))
            self.detail.set(self.describe(*at) + tr("  (classement écrit dans le journal)", "  (ranking written in the log)"))

    def find(self):
        try:
            il, expert = (int(x) for x in self.search.get().split(":"))
            if not 0 <= il < len(self.counts) or not 0 <= expert < self.model.n_expert:
                raise ValueError
        except (ValueError, TypeError):  # TypeError: no model yet
            self.detail.set(tr("Format attendu : couche:expert, par exemple 12:200", "Expected form: layer:expert, for example 12:200"))
            return
        self.glow[il, expert] = 30  # stays visible for a few seconds
        self.detail.set(self.describe(il, expert))

    def close(self):
        if self.live:
            self.stop_live()
        if self.task and self.worker.is_alive():
            self.cancel.set()
            self.status.set(tr("Arrêt du serveur en cours...", "Stopping the server..."))
            self.root.after(300, self.close)
            return
        self.remote.close()
        self.root.destroy()


def main(config: str | None = None, folder: str | None = None, minimized: bool = False):
    root = tk.Tk(className="gartymoe")
    if minimized:
        root.iconify()
    app = App(root, Path(folder) if folder else data_folder())
    if config:
        root.after(200, app.load_config, config)
    root.mainloop()
