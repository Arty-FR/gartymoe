"""Tab for beginners: a model, a use, a goal. The choice is made on a chart of the measured configurations."""
from __future__ import annotations

import json
import math
import socket
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import autotune, hardware, history, learn, session
from .activity import Activity, ActivityError, merge
from .autotune import LAUNCHER, LEVELS, Goals, Result, Tuner, choose, pareto
from .gguf import read_model
from .placement import Plan, PlacementError

INK, MUTED, GRID, SURFACE, BLUE, GRAY, RED = "#191919", "#666666", "#e6e6e6", "#ffffff", "#257de0", "#a6a6a6", "#c62f2f"
STATUS = {"memory": "mémoire insuffisante", "crash": "arrêt du serveur", "unstable": "résultats instables"}


def tokens(n: int) -> str:
    return "1M" if n == 1 << 20 else f"{n / 1024:.0f}K"


def number(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


class Chart(tk.Canvas):
    """Speed against context. A click chooses a configuration."""
    LEFT, RIGHT, TOP, BOTTOM = 52, 24, 34, 44

    def __init__(self, parent, on_choose):
        super().__init__(parent, bg=SURFACE, highlightthickness=0, height=300)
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
            self.create_text(max(self.winfo_width(), 200) / 2, max(self.winfo_height(), 150) / 2, fill=MUTED, text="Les configurations mesurées apparaîtront ici.")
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
        self.create_text(self.LEFT - 8, 12, text="Tokens par seconde", anchor="w", fill=MUTED)
        self.create_text(w - self.RIGHT, h - 10, text="Contexte (tokens)", anchor="e", fill=MUTED)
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
        for show, mark, color, text in ((failed, "✕", RED, "Rejeté"), (others, "●", GRAY, "Autre essai"), (front, "●", BLUE, "Meilleur compromis")):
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
        head = f"{number(r.speed)} tokens/s" if r.ok else "Rejeté : " + STATUS.get(r.status, r.status)
        rest = [f"contexte {r.candidate.context:,} tokens".replace(",", " ")] + describe(r)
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
    out = []
    if r.experts_mib:
        out.append("experts : " + ", ".join(f"{'mémoire vive' if k == 'CPU' else k} {number(v / 1024)} Gio" for k, v in r.experts_mib.items()))
    out.append(f"microlot {r.candidate.ubatch}, MTP {r.candidate.draft or 'non'}, {r.candidate.threads} fils")
    return out


def default_server() -> str:
    """The engine delivered with the application, or the one compiled beside it."""
    root = Path(__file__).resolve().parents[2]
    for p in sorted([*root.glob("engine/build/bin/Release/llama-server.exe"), *root.glob("engine/build/bin/llama-server"), *root.glob("engine/bin/llama-server*")]):
        return str(p)
    return ""


class StartTab:
    def __init__(self, app, frame: ttk.Frame):
        self.app = app
        self.results: list[Result] = []
        self.chosen: Result | None = None
        self.settings_path = app.folder / "reglages.json"
        try:
            self.settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.settings = {}
        left = ttk.Frame(frame, padding=(0, 0, 14, 0))
        left.pack(side="left", fill="y")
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

        title("1. Modèle")
        self.model_text = tk.StringVar(value="Choisissez un fichier GGUF. Pour un modèle en plusieurs parties,\nn'importe laquelle convient.")
        ttk.Button(left, text="Choisir le modèle...", command=self.pick_model).pack(anchor="w")
        ttk.Label(left, textvariable=self.model_text, justify="left", wraplength=360).pack(anchor="w", pady=4)
        title("2. Utilisation")
        self.uses = []
        for path in sorted(session.ACTIVITIES.glob("*.json")):
            var = tk.BooleanVar(value=True)
            ttk.Checkbutton(left, text=session.read_prompts(path.stem)["name"], variable=var).pack(anchor="w")
            self.uses.append((path.stem, var))
        self.mine, self.mine_text = tk.BooleanVar(value=False), tk.StringVar(value="Mes sessions réelles (aucune)")
        self.mine_box = ttk.Checkbutton(left, textvariable=self.mine_text, variable=self.mine, state="disabled")
        self.mine_box.pack(anchor="w")
        ttk.Label(left, text="Ne gardez que vos usages : avec un très grand contexte,\nle modèle répond alors plus vite.", foreground=MUTED, justify="left").pack(anchor="w", pady=(4, 0))
        title("3. Objectif")
        self.balance = tk.DoubleVar(value=0.3)
        ends = ttk.Frame(left)
        ends.pack(fill="x")
        ttk.Label(ends, text="Vitesse maximale").pack(side="left")
        ttk.Label(ends, text="Contexte maximal").pack(side="right")
        ttk.Scale(left, from_=0, to=1, variable=self.balance, command=lambda _: self.choose()).pack(fill="x")
        self.min_context, self.min_speed = tk.StringVar(value="aucun"), tk.StringVar()
        line("Contexte minimum", self.min_context, ["aucun"] + [tokens(n) for n in autotune.CONTEXTS])
        line("Vitesse minimale", self.min_speed, unit="tokens/s")
        self.level = tk.StringVar(value="rapide")
        line("Recherche", self.level, list(LEVELS), 12)
        self.more = ttk.LabelFrame(left, text="Limites (facultatif)", padding=6)
        self.more.pack(fill="x", pady=8)
        self.ram, self.rpc = tk.StringVar(), tk.StringVar(value=self.settings.get("rpc", ""))
        self.vram = tk.StringVar()
        line(" Mémoire vive", self.ram, unit="Gio")
        line(" Mémoire de chaque GPU", self.vram, unit="Gio")
        line(" GPU d'un autre PC (IP:port)", self.rpc, width=20)
        self.go = ttk.Button(left, text="Lancer l'optimisation", command=self.optimize)
        self.go.pack(anchor="w", pady=6)

        self.chart = Chart(right, self.select)
        self.chart.pack(fill="both", expand=True)
        self.summary = tk.StringVar(value="Le modèle, sa quantification et le type de cache ne sont jamais modifiés.")
        ttk.Label(right, textvariable=self.summary, justify="left", wraplength=780, padding=(0, 8)).pack(anchor="w")
        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=(0, 8))
        self.buttons = [ttk.Button(bar, text="Lancer le serveur", command=self.launch, state="disabled"), ttk.Button(bar, text="Enregistrer le lanceur...", command=self.export, state="disabled")]
        for b in self.buttons:
            b.pack(side="left", padx=(0, 8))
        self.learn = tk.BooleanVar(value=bool(self.settings.get("learn")))
        ttk.Checkbutton(bar, text="Apprendre de mes sessions", variable=self.learn, command=self.save_settings).pack(side="left", padx=(12, 8))
        self.forget_button = ttk.Button(bar, text="Effacer mes sessions", command=self.forget, state="disabled")
        self.forget_button.pack(side="left")
        self.import_button = ttk.Button(bar, text="Importer des sessions...", command=self.import_history, state="disabled")
        self.import_button.pack(side="left", padx=8)
        ttk.Label(right, text="L'apprentissage garde sur ce PC les numéros des experts utilisés, jamais le texte de vos conversations.", foreground=MUTED).pack(anchor="w", pady=(0, 8))
        columns = {"context": "Contexte", "speed": "Tokens/s", "prompt": "Lecture t/s", "experts": "Réglages", "status": "Résultat"}
        self.table = ttk.Treeview(right, columns=list(columns), show="headings", height=8)
        for key, text in columns.items():
            self.table.heading(key, text=text)
            self.table.column(key, width=430 if key == "experts" else 95, stretch=key == "experts", anchor="w" if key in ("experts", "status") else "e")
        self.table.pack(fill="x")
        self.table.bind("<<TreeviewSelect>>", self.pick_row)

    # model

    def pick_model(self):
        path = filedialog.askopenfilename(filetypes=[("Modèles GGUF", "*.gguf")])
        if path:
            self.open_model(path)

    def open_model(self, path):
        server = self.settings.get("server") or default_server()
        if not Path(server).is_file():
            server = filedialog.askopenfilename(title="Où est llama-server ?", filetypes=[("Moteur", "llama-server*")])
            if not server:
                return
        self.settings.update(server=server)
        self.save_settings()
        rpc = self.settings["rpc"]

        def work():
            model = read_model(path)
            devices = hardware.detect(server, rpc)
            return autotune.base_config(server, model, devices, rpc), model, devices
        self.app.run("Lecture du modèle", work, self.app.set_config)

    def set_model(self, model, devices):
        """Called by the application for a model chosen here and for an opened BAT."""
        parts = f" en {len(model.files)} fichiers" if len(model.files) > 1 else ""
        gpus = ", ".join(f"{d.name} ({number(d.free_mib / 1024)} Gio libres)" for d in devices)
        self.model_text.set(f"{model.name}\n{number(model.size / 2**30)} Gio{parts}, contexte jusqu'à {tokens(model.n_ctx_train)}\n{gpus}")
        self.devices, self.results = devices, []
        self.count_sessions()
        self.refresh(None)

    def save_settings(self):
        self.settings.update(rpc=self.rpc.get().strip(), learn=self.learn.get())
        self.settings_path.write_text(json.dumps(self.settings), encoding="utf-8")

    # sessions of the user

    def sessions_folder(self) -> Path:
        return learn.folder_of(self.app.folder, self.app.model.to_dict())

    def count_sessions(self):
        folder = self.sessions_folder()
        learn.gather(folder, self.app.model.to_dict(), self.app.log)
        n = len(list(folder.glob("*.npz")))
        self.mine_text.set(f"Mes sessions réelles ({n or 'aucune'})")
        self.mine_box["state"] = self.forget_button["state"] = "normal" if n else "disabled"
        self.import_button["state"] = "normal"
        if not n:
            self.mine.set(False)

    def import_history(self):
        """Hermes exports and others. The files are chosen by the user, their text is never written."""
        paths = filedialog.askopenfilenames(title="Historiques de sessions (export Hermes, messages OpenAI, ShareGPT)", filetypes=[("JSON", "*.jsonl *.json"), ("Tous", "*")])
        if not paths or not self.app.ready():
            return
        try:
            found = {s.key: s for p in paths for s in history.read_history(p)}
        except (history.HistoryError, OSError) as e:
            messagebox.showerror("Historique", str(e))
            return
        folder, model, app = self.sessions_folder(), self.app.model, self.app
        picked, total = history.select(sorted(found.values(), key=lambda s: s.started), folder)
        if not picked:
            messagebox.showinfo("Historique", "Ces sessions ont déjà été apprises.")
            return
        if not messagebox.askyesno("Historique", f"{len(found)} session(s) lue(s), {len(picked)} à relire par le modèle : environ {total:_} tokens et {max(1, round(total / 350 / 60))} minute(s).\n\n"
                                   "Tout reste sur ce PC. Aucun outil n'est exécuté, et seuls les numéros des experts utilisés sont gardés. Continuer ?".replace("_", " ")):
            return
        devices = [d for d in self.devices if d.kind != "rpc"]  # the sessions do not leave this machine
        config = autotune.base_config(app.config.server, model, devices)

        def work():
            tuner = Tuner(config, model, devices, autotune.neutral_activity(model), Goals(use_rpc=False), app.folder / "recherche", app.progress)
            return history.replay(tuner.prepare(autotune.Candidate(32768))[0], model.to_dict(), picked, folder, progress=app.progress)

        def done(n):
            self.count_sessions()
            app.log(f"{n} session(s) apprise(s)")
        app.run("Lecture des sessions", work, done)

    def forget(self):
        if messagebox.askyesno("Mes sessions", "Effacer définitivement ce que l'application a appris de vos sessions avec ce modèle ?"):
            try:
                learn.forget(self.sessions_folder())
            except PermissionError:
                messagebox.showinfo("Mes sessions", "Le serveur enregistre encore une session. Fermez-le puis recommencez.")
            self.count_sessions()

    # search

    def goals(self) -> Goals:
        def value(var):
            text = var.get().strip().replace(",", ".")
            try:
                x = float(text) if text else 0.0
            except ValueError:
                raise ValueError(f"nombre invalide : {var.get()}") from None
            if x < 0:
                raise ValueError(f"nombre negatif : {var.get()}")
            return x
        names = {tokens(n): n for n in autotune.CONTEXTS}
        gpu = value(self.vram)
        return Goals(balance=self.balance.get(), min_context=names.get(self.min_context.get(), 0), min_speed=value(self.min_speed), ram_limit_mib=int(value(self.ram) * 1024),
                     vram_limit_mib={d.id: int(gpu * 1024) for d in self.devices if d.kind == "gpu"} if gpu else {}, level=self.level.get())

    def optimize(self):
        if not self.app.ready():
            return
        uses = [key for key, var in self.uses if var.get()]
        try:
            goals = self.goals()
        except ValueError as e:
            messagebox.showerror("Objectif", str(e))
            return
        self.count_sessions()
        mine = learn.sessions(self.sessions_folder(), self.app.model.to_dict()) if self.mine.get() else []
        if not uses and not mine:
            messagebox.showinfo("Utilisation", "Cochez au moins une utilisation.")
            return
        config, model, devices, folder = self.app.config.copy(), self.app.model, self.devices, self.app.folder
        self.results = []
        self.refresh(None)

        def work():
            activity = self.activity(config, model, devices, goals, uses, folder) if uses else None
            if mine:
                activity = self.personal(config, model, devices, goals, activity, mine, folder)
            self.app.events.put(("call", lambda: self.app.set_activity(activity)))
            tuner = Tuner(config, model, devices, activity, goals, folder / "recherche", self.app.progress)
            tuner.on_result = lambda r: self.app.events.put(("call", lambda: self.add(r)))
            return tuner.search()
        self.app.run("Optimisation", work, lambda _: self.choose())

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
            self.app.progress(f"Observation du modèle : {len(missing)} utilisation(s) à découvrir")
            neutral = Tuner(config, model, devices, autotune.neutral_activity(model), goals, folder / "recherche", self.app.progress)
            first = neutral.prepare(autotune.Candidate(max(goals.min_context, 32768)))[0]
            for key, a in zip(missing, session.collect(first, model.to_dict(), [(key, 1.0) for key in missing], folder / "serveur.log", 256, "train", self.app.progress).values()):
                a.save(folder / f"{key}.npz")
                found[key] = a
        return merge([(a, 1.0) for a in found.values()])

    def personal(self, config, model, devices, goals, general: Activity | None, mine: list[Activity], folder) -> Activity:
        """The sessions of the user, unless they do worse than the chosen uses on the most recent ones."""
        if general is None:
            return learn.mix(mine)
        tuner, contexts, targets = Tuner(config, model, devices, general, goals, folder / "recherche", self.app.progress), [], []
        # the placement matters most in the largest contexts, but not when almost all the experts leave the GPUs
        for context in sorted((n for n in autotune.CONTEXTS if n >= goals.min_context and n <= (model.n_ctx_train or n)), reverse=True):
            try:
                targets.append(tuner.targets(autotune.Candidate(context)))
            except (PlacementError, autotune.MemoryError_):
                continue
            contexts.append(context)
            if len(contexts) == 4:
                break
        if not targets:
            return general
        found = learn.choose(mine, general, tuner.size, targets)
        if found is None:
            self.app.progress(f"{len(mine)} session(s) : trop peu pour les vérifier, elles sont mélangées aux utilisations cochées")
            return merge([(general, 1.0), (learn.mix(mine), 1.0)])
        activity, name, gains = found
        if name == "general":
            self.app.progress(f"{len(mine)} sessions vérifiées : pas de gain net, les utilisations cochées sont gardées")
        else:
            self.app.progress(f"{len(mine)} sessions vérifiées sur les plus récentes, calcul des experts estimé : "
                              + ", ".join(f"{100 * (g - 1):+.0f} % à {tokens(n)}" for n, g in zip(contexts, gains)))
        return activity

    def add(self, r: Result):
        if r not in self.results:
            self.results.append(r)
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
        if chosen and chosen is not self.chosen:
            try:
                self.app.set_plan(Plan.load(Path(chosen.launcher).with_suffix(".json")))  # for the tab of the experts
            except PlacementError as e:
                self.app.log(str(e))
        self.chosen = chosen
        self.chart.show(self.results, chosen)
        self.table.delete(*self.table.get_children())
        for i, r in enumerate(self.results):
            state = ("choisi" if r is chosen else "correct") if r.ok else STATUS.get(r.status, r.status)
            self.table.insert("", "end", iid=str(i), values=(tokens(r.candidate.context), number(r.speed) if r.ok else "", number(r.prompt_speed, 0) if r.prompt_speed else "", " | ".join(describe(r)), state))
        for b in self.buttons:
            b["state"] = "normal" if chosen else "disabled"
        if chosen:
            context = f"{chosen.candidate.context:,}".replace(",", " ")
            self.summary.set(f"Choix : {number(chosen.speed)} tokens par seconde avec un contexte de {context} tokens.\n"
                             + "Vitesse mesurée avec des conversations courtes : elle baisse quand le contexte se remplit.")
        elif any(r.ok for r in self.results):
            self.summary.set("Aucune configuration mesurée ne respecte le contexte ou la vitesse minimum. Assouplissez l'objectif.")
        elif self.results:
            self.summary.set("Aucune configuration n'a fonctionné pour l'instant. Le détail est dans le journal.")

    def pick_row(self, _):
        picked = self.table.selection()
        if picked and int(picked[0]) < len(self.results):
            r = self.results[int(picked[0])]
            if r.ok and r is not self.chosen:
                self.refresh(r)

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=LAUNCHER, filetypes=[("Lanceur", "*" + LAUNCHER)])
        if path and self.chosen:
            autotune.write_launcher(self.chosen, path, self.recording())
            self.app.log(f"lanceur créé : {path}")

    def recording(self) -> dict[str, str] | None:
        return learn.recording(self.sessions_folder()) if self.learn.get() else None

    def launch(self):
        if self.app.worker and self.app.worker.is_alive():
            messagebox.showinfo("Tâche en cours", "Attendez la fin de la tâche en cours ou annulez-la.")
            return
        port = int(self.app.config.get("--port") or 8080)
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                messagebox.showinfo("Serveur", f"Le port {port} est déjà utilisé : un serveur tourne peut-être déjà.")
                return
        path = autotune.write_launcher(self.chosen, self.app.folder / f"serveur{LAUNCHER}", self.recording())
        autotune.open_launcher(path)
        self.app.status.set(f"Serveur lancé dans sa propre fenêtre : http://127.0.0.1:{port}")
