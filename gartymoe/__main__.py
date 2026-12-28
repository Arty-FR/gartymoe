"""Command line: python -m gartymoe <command> --help"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import __version__, autotune, hardware, history, i18n, learn, session, versions
from .activity import DECODE, PREFILL, Activity, merge, read_legacy_csv
from .config import Config
from .dense import DenseTuner
from .gguf import GGUFError, list_models, read_model
from .i18n import tr
from .placement import DEFAULT_COSTS, Plan, Target, build_plan, by_frequency, device_mib, evaluate, read_legacy_tiers
from .system import WINDOWS, data_folder, engine_path

LEVELS = {"quick": "rapide", "thorough": "approfondi", "exhaustive": "exhaustif"}


def model_of(args, dense=False):
    """dense: the command also works with the models that have no experts."""
    model = read_model(args.model)
    reason = model.unsupported_reason() or (tr("modele dense : aucun expert", "dense model: no experts") if model.dense and not dense else None)
    if reason:
        raise ValueError(tr(f"{model.name} : {reason}", f"{model.name}: {reason}"))
    if model.caution():
        print(tr("attention : ", "warning: ") + model.caution())
    return model


def weighted(text: str) -> tuple[str, float]:
    name, sep, weight = text.rpartition("=")
    try:
        return (name, float(weight)) if sep else (text, 1.0)
    except ValueError:
        return text, 1.0


def target(text: str) -> Target:
    """CUDA0=8046 or CUDA0=8046:0.05:0.006"""
    name, sep, rest = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(tr("format attendu : PERIPHERIQUE=Mio[:fixe_ms:expert_ms]", "expected form: DEVICE=MiB[:fixed_ms:expert_ms]"))
    fields = rest.split(":")
    kind = "cpu" if name == "CPU" else "rpc" if name.startswith("RPC") else "gpu"
    try:
        fixed, each = (float(fields[1]), float(fields[2])) if len(fields) == 3 else DEFAULT_COSTS[kind]
        return Target(name, float(fields[0]), fixed, each)
    except (ValueError, IndexError):
        raise argparse.ArgumentTypeError(tr(f"cible invalide : {text}", f"invalid target: {text}")) from None


def cmd_inspect(args):
    m = read_model(args.model)
    print(tr(f"{m.name}\n  architecture {m.arch}, {m.n_layer} couches dont {m.n_auxiliary} auxiliaire(s), {m.size / 2**30:.1f} Gio en {len(m.files)} fichier(s), contexte d'entrainement {m.n_ctx_train}", f"{m.name}\n  architecture {m.arch}, {m.n_layer} layers, {m.n_auxiliary} auxiliary, {m.size / 2**30:.1f} GiB in {len(m.files)} file(s), training context {m.n_ctx_train}"))
    if m.layers:
        sizes = {}
        for layer in m.layers:
            sizes.setdefault((layer.n_expert, layer.expert_bytes, layer.types, layer.auxiliary), []).append(layer.index)
        print(tr(f"  {m.n_expert} experts, {m.n_expert_used} actifs par token", f"  {m.n_expert} experts, {m.n_expert_used} active per token"))
        for (n, size, types, aux), layers in sizes.items():
            kind = tr(" auxiliaire(s)", " (auxiliary)") if aux else ""
            print(tr(f"  {len(layers)} couche(s){kind} : {n} experts de {size / 2**20:.4g} Mio ({', '.join(types)})", f"  {len(layers)} layer(s){kind}: {n} experts of {size / 2**20:.4g} MiB ({', '.join(types)})"))
    if m.dense:
        print(tr("  modele dense, sans experts", "  dense model, no experts"))
    print(tr("  reglage : ", "  tuning: ") + (m.unsupported_reason() or m.caution() or tr("pris en charge", "supported")))


def cmd_models(args):
    good = tr("pris en charge", "supported")
    for path in list_models(args.folder):
        try:
            m = read_model(path)
            print(tr(f"{m.name}  [{path.name}]\n  {m.size / 2**30:.1f} Gio en {len(m.files)} fichier(s), {m.arch}, reglage : {m.unsupported_reason() or good}", f"{m.name}  [{path.name}]\n  {m.size / 2**30:.1f} GiB in {len(m.files)} file(s), {m.arch}, tuning: {m.unsupported_reason() or good}"))
        except GGUFError as e:
            print(tr(f"{path.name}\n  inutilisable : {e}", f"{path.name}\n  unusable: {e}"))


def cmd_devices(args):
    for d in hardware.detect(args.server, args.rpc or ""):
        print(tr(f"{d.id:8} {d.name:45} {d.total_mib:6} Mio, {d.free_mib:6} libres  {d.link} {d.uuid} {d.note}", f"{d.id:8} {d.name:45} {d.total_mib:6} MiB, {d.free_mib:6} free  {d.link} {d.uuid} {d.note}"))


def cmd_profile(args):
    config, model = Config.load(args.config), None
    args.model = config.get("-m")
    model = model_of(args)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    profiles = session.collect(config, model.to_dict(), args.activity, out / "serveur.log", args.tokens, args.part)
    for (key, _), activity in zip(args.activity, profiles.values()):
        path = out / f"{Path(key).stem}{'' if args.part == 'train' else '-validation'}.npz"
        activity.save(path)
        print(tr(f"{path} : {activity.meta['passes']} passes, {int(activity.counts.sum())} activations", f"{path}: {activity.meta['passes']} passes, {int(activity.counts.sum())} activations"))


def cmd_import(args):
    a = read_legacy_csv(args.trace, model_of(args).to_dict())
    a.save(args.output)
    print(tr(f"{args.output} : {a.meta['passes']} passes, {int(a.counts.sum())} activations", f"{args.output}: {a.meta['passes']} passes, {int(a.counts.sum())} activations"))


def load_mix(items: list[tuple[str, float]]) -> Activity:
    parts = [(Activity.load(p), w) for p, w in items]
    return parts[0][0] if len(parts) == 1 else merge(parts)


def show(name: str, r: dict):
    layers = ", ".join(f"{k} {v:.1f}" for k, v in r["layers_used_per_pass"].items())
    share = ", ".join(f"{k} {100 * v:.1f} %" for k, v in r["share_of_activations"].items())
    print(tr(f"  {name:22} experts {r['estimated_ms']:6.2f} ms/passe (estimation) | couches utilisant : {layers} | activations : {share}", f"  {name:22} experts {r['estimated_ms']:6.2f} ms/pass (estimate) | layers using: {layers} | activations: {share}"))


def cmd_optimize(args):
    model = model_of(args)
    size = np.array(model.expert_sizes, float)
    activity = load_mix(args.activity)
    if activity.model["fingerprint"] != model.fingerprint:
        raise ValueError(tr("le profil d'activite vient d'un autre modele", "the activity profile comes from another model"))
    check = load_mix(args.validation) if args.validation else None
    usage = activity.usage()
    if check is None:  # keep one request out of four to judge the placement, then use everything
        groups = np.unique(activity.group)
        test = groups[3::4]
        if len(test):
            seen = [g for g in groups if g not in test]
            sub = replace(activity, counts=np.stack([activity.usage(p, seen).sum(0) for p in (PREFILL, DECODE)]).astype(np.uint64))
            unseen = activity.usage(groups=test)
            print(tr("Sur des requetes non utilisees pour le placement :", "On requests that were not used for the placement:"))
            show(tr("meme nombre par couche", "same number per layer"), evaluate(by_frequency(sub, size, args.target), unseen, args.target))
            show(tr("optimise", "optimized"), evaluate(build_plan(sub, size, args.target, usage=activity.usage(groups=seen)).device, unseen, args.target))
    plan = build_plan(activity, size, args.target)
    print(tr("Plan final, sur l'activite de validation :", "Final plan, on the validation activity:") if check else tr("Plan final, sur les donnees du placement :", "Final plan, on the data of the placement:"))
    data = check.usage() if check else usage
    show(tr("meme nombre par couche", "same number per layer"), evaluate(by_frequency(activity, size, args.target), data, args.target))
    show(tr("optimise", "optimized"), evaluate(plan.device, data, args.target))
    for t, mib in zip(args.target, device_mib(plan.device, size, len(args.target))):
        print(tr(f"  {t.id} : {mib:.0f} Mio d'experts, budget {t.budget_mib:.0f}", f"  {t.id}: {mib:.0f} MiB of experts, budget {t.budget_mib:.0f}"))
    out = Path(args.output)
    plan.save(out)
    plan.export_engine(out.with_suffix(".placement"))
    print(tr(f"{out} et {out.with_suffix('.placement')} ecrits", f"{out} and {out.with_suffix('.placement')} written"))


def cmd_legacy(args):
    model = model_of(args)
    plan = read_legacy_tiers(args.csv, model.to_dict(), args.split, args.devices)
    size = np.array(model.expert_sizes, float)
    plan.save(args.output)
    plan.export_engine(Path(args.output).with_suffix(".placement"))
    for d, mib in zip(plan.devices, device_mib(plan.device, size, len(plan.devices))):
        print(tr(f"  {d} : {mib:.0f} Mio d'experts", f"  {d}: {mib:.0f} MiB of experts"))


def cmd_launcher(args):
    config = Config.load(args.config)
    if args.server:
        config.server = args.server
    if args.plan:
        plan = Plan.load(args.plan)
        if read_model(config.get("-m")).fingerprint != plan.model["fingerprint"]:
            raise ValueError(tr("le plan a ete calcule pour un autre modele", "the plan was computed for another model"))
        path = Path(args.plan).with_suffix(".placement").resolve()
        plan.export_engine(path)
        config.use_placement(engine_path(path), plan.devices)
    for p in config.problems():
        print(tr("attention :", "warning:"), p, file=sys.stderr)
    shell = Path(args.output).suffix == ".sh"
    Path(args.output).write_text(config.to_shell() if shell else config.to_bat(), encoding="utf-8", newline="")
    print(args.output)


def cmd_bench(args):
    config = Config.load(args.config)
    prompts = [p for name in args.prompts for p in session.read_prompts(name)["validation"]]
    r = session.bench(config, prompts, Path(args.output).with_suffix(".log"), args.tokens, args.repeat)
    Path(args.output).write_text(json.dumps(r), encoding="utf-8")
    print(tr(f"{r['tokens_per_second']:.2f} t/s, {r['ms_per_pass']:.2f} ms par passe", f"{r['tokens_per_second']:.2f} t/s, {r['ms_per_pass']:.2f} ms per pass"))


def cmd_auto(args):
    config = Config.load(args.config)
    if args.server:
        config.server = args.server
    args.model = config.get("-m")
    model = model_of(args, dense=True)
    if not model.dense:
        if not args.activity:
            raise ValueError(tr("un modele MoE demande au moins un profil d'activite", "a MoE model needs at least one activity profile"))
        activity = load_mix(args.activity)
        if activity.model["fingerprint"] != model.fingerprint:
            raise ValueError(tr("le profil d'activite vient d'un autre modele", "the activity profile comes from another model"))
    goals = autotune.Goals(balance=args.balance, min_context=args.min_context, max_context=args.max_context, min_speed=args.min_speed, vram_limit_mib=dict(args.vram or []),
                           ram_limit_mib=args.ram, use_rpc=not args.no_rpc, level=args.level)
    devices = hardware.detect(config.server, "" if args.no_rpc else args.rpc or config.get("--rpc"))
    if args.rpc:
        config.set("--rpc", args.rpc)
    def show_progress(text):
        print(text, flush=True)
    tuner = DenseTuner(config, model, devices, goals, args.output, progress=show_progress) if model.dense else autotune.Tuner(config, model, devices, activity, goals, args.output, progress=show_progress)
    results = tuner.search()
    best = autotune.choose(results, goals)
    print(tr("\nMeilleurs compromis mesures :", "\nBest measured compromises:"))
    mark = tr("  <- choisi", "  <- chosen")
    for r in autotune.pareto(results):
        where = tr("couches : ", "layers: ") + ", ".join(f"{k} {v}" for k, v in r.layers_used.items()) if model.dense else tr("experts : ", "experts: ") + ", ".join(tr(f"{k} {v} Mio", f"{k} {v} MiB") for k, v in r.experts_mib.items())
        print(tr(f"  {r.candidate.context:8} tokens : {r.speed:6.1f} t/s | {where}{mark if r is best else ''}", f"  {r.candidate.context:8} tokens: {r.speed:6.1f} t/s | {where}{mark if r is best else ''}"))
    if best is None:
        raise ValueError(tr("aucune configuration mesuree ne respecte les objectifs", "no measured configuration reaches the goals"))
    print(autotune.write_launcher(best, Path(args.output) / f"serveur-choisi{autotune.LAUNCHER}"))


def cmd_learn(args):
    config = Config.load(args.config)
    args.model = config.get("-m")
    model = model_of(args)
    folder = learn.folder_of(args.output, model.to_dict())
    found = sorted({s.key: s for p in args.history for s in history.read_history(p)}.values(), key=lambda s: s.started)
    picked, total = history.select(found, folder, args.budget)
    print(tr(f"{len(found)} session(s), {len(picked)} a relire, environ {total} tokens", f"{len(found)} session(s), {len(picked)} to read again, about {total} tokens"))
    if picked and not args.dry_run:
        n = history.replay(config, model.to_dict(), picked, folder, progress=lambda text: print(text, flush=True))
        print(tr(f"{n} profil(s) dans {folder}", f"{n} profile(s) in {folder}"))


def limit(text: str) -> tuple[str, int]:
    name, _, value = text.partition("=")
    if not value.isdigit():
        raise argparse.ArgumentTypeError(tr("format attendu : PERIPHERIQUE=Mio", "expected form: DEVICE=MiB"))
    return name, int(value)


def cmd_remove(args):
    from .appimage import ask_remove
    raise SystemExit(ask_remove())


def cmd_ui(args):
    from .ui import main as ui
    ui(args.config, args.folder, args.minimized)


def main() -> int:
    try:
        i18n.load(data_folder())
    except RuntimeError:  # an account without a home folder
        i18n.set_language("")
    ap = argparse.ArgumentParser(prog="gartymoe", description=tr("Placement des experts des modeles MoE pour llama.cpp", "Placement of the experts of MoE models for llama.cpp"))
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(required=True, metavar=tr("commande", "command"))

    def command(name, func, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(func=func)
        return p
    p = command("inspect", cmd_inspect, tr("Lire un modele GGUF", "Read a GGUF model"))
    p.add_argument("model")
    p = command("models", cmd_models, tr("Lister les modeles d'un dossier, une seule entree par modele fractionne", "List the models of a folder, a single entry for a split model"))
    p.add_argument("folder")
    p = command("devices", cmd_devices, tr("Lister les peripheriques du moteur", "List the devices of the engine"))
    p.add_argument("server")
    p.add_argument("--rpc")
    names = ", ".join(sorted(x.stem for x in session.ACTIVITIES.glob("*.json")))
    p = command("profile", cmd_profile, tr("Enregistrer l'usage des experts par activite", "Record the use of the experts by activity"))
    p.add_argument("config", help=tr("BAT ou configuration JSON", "BAT or JSON configuration"))
    p.add_argument("activity", nargs="+", type=weighted, help=tr(f"activite integree ({names}) ou fichier de prompts", f"built-in activity ({names}) or file of prompts"))
    p.add_argument("--tokens", type=int)
    p.add_argument("--part", choices=["train", "validation"], default="train")
    p.add_argument("-o", "--output", required=True, help=tr("dossier", "folder"))
    p = command("learn", cmd_learn, tr("Apprendre d'historiques d'agents IA (export Hermes, messages OpenAI, ShareGPT), sans executer d'outil ni garder de texte", "Learn from the histories of AI agents (Hermes export, OpenAI messages, ShareGPT), without running a tool or keeping any text"))
    p.add_argument("config", help=tr("BAT ou configuration JSON, sans GPU distant", "BAT or JSON configuration, without a remote GPU"))
    p.add_argument("history", nargs="+", help=tr("fichiers JSON ou JSONL", "JSON or JSONL files"))
    p.add_argument("--budget", type=int, default=300000, help=tr("tokens a relire au maximum", "maximum number of tokens to read again"))
    p.add_argument("--dry-run", action="store_true", help=tr("compter seulement", "only count"))
    p.add_argument("-o", "--output", required=True, help=tr("dossier", "folder"))
    p = command("import-trace", cmd_import, tr("Convertir une trace CSV de l'ancien profileur", "Convert a CSV trace of the old profiler"))
    p.add_argument("model")
    p.add_argument("trace")
    p.add_argument("-o", "--output", required=True)
    p = command("optimize", cmd_optimize, tr("Calculer un placement", "Compute a placement"))
    p.add_argument("model")
    p.add_argument("activity", nargs="+", type=weighted, help=tr("profil.npz[=poids]", "profile.npz[=weight]"))
    p.add_argument("--target", action="append", type=target, required=True, help=tr("PERIPHERIQUE=Mio[:fixe_ms:expert_ms], du plus rapide au plus lent", "DEVICE=MiB[:fixed_ms:expert_ms], from the fastest to the slowest"))
    p.add_argument("--validation", nargs="+", type=weighted)
    p.add_argument("-o", "--output", required=True, help="plan.json")
    p = command("import-tiers", cmd_legacy, tr("Convertir un CSV layer,expert,rank,tier,count", "Convert a CSV layer,expert,rank,tier,count"))
    p.add_argument("model")
    p.add_argument("csv")
    p.add_argument("--split", type=lambda s: [int(x) for x in s.split(",")], required=True)
    p.add_argument("--devices", type=lambda s: s.split(","), required=True)
    p.add_argument("-o", "--output", required=True)
    p = command("launcher", cmd_launcher, tr("Creer un BAT ou un script shell", "Create a BAT or a shell script"))
    p.add_argument("config")
    p.add_argument("--plan")
    p.add_argument("--server")
    p.add_argument("-o", "--output", required=True)
    p = command("bench", cmd_bench, tr("Mesurer la vitesse sans profilage", "Measure the speed without profiling"))
    p.add_argument("config")
    p.add_argument("prompts", nargs="+")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("-o", "--output", required=True)
    p = command("auto", cmd_auto, tr("Chercher automatiquement les meilleurs reglages", "Search for the best settings automatically"))
    p.add_argument("config", help=tr("BAT ou configuration JSON de depart", "BAT or JSON configuration to start from"))
    p.add_argument("activity", nargs="*", type=weighted, help=tr("profil.npz[=poids]", "profile.npz[=weight]"))
    p.add_argument("--balance", type=float, default=0.0, help=tr("0 : vitesse, 1 : contexte", "0: speed, 1: context"))
    p.add_argument("--level", type=lambda s: LEVELS.get(s, s), choices=list(autotune.LEVELS), default="rapide", metavar="{" + ",".join(LEVELS) + "}")
    p.add_argument("--min-context", type=int, default=0)
    p.add_argument("--max-context", type=int, default=0)
    p.add_argument("--min-speed", type=float, default=0.0, help=tr("tokens par seconde", "tokens per second"))
    p.add_argument("--vram", action="append", type=limit, help=tr("limite d'un GPU, PERIPHERIQUE=Mio", "limit of a GPU, DEVICE=MiB"))
    p.add_argument("--ram", type=int, default=0, help=tr("memoire vive maximale pour les experts, en Mio", "maximum system memory for the experts, in MiB"))
    p.add_argument("--rpc", help=tr("serveurs distants hote:port", "remote servers host:port"))
    p.add_argument("--no-rpc", action="store_true")
    p.add_argument("--server")
    p.add_argument("-o", "--output", required=True, help=tr("dossier", "folder"))
    p = command("ui", cmd_ui, tr("Ouvrir l'application", "Open the application"))
    p.add_argument("config", nargs="?")
    p.add_argument("--folder", help=tr("dossier des profils, plans et mesures", "folder of the profiles, plans and measurements"))
    p.add_argument("--minimized", action="store_true", help=tr("fenêtre réduite dans la barre des tâches", "window reduced to the task bar"))
    if versions.root() and not WINDOWS:
        command("remove", cmd_remove, tr("Désinstaller GartyMoE", "Uninstall GartyMoE"))
    args = ap.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, RuntimeError) as e:
        print(tr(f"erreur : {e}", f"error: {e}"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
