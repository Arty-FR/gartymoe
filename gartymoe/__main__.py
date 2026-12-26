"""Command line: python -m gartymoe <command> --help"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import __version__, autotune, hardware, history, learn, session
from .activity import DECODE, PREFILL, Activity, merge, read_legacy_csv
from .config import Config
from .gguf import GGUFError, list_models, read_model
from .placement import DEFAULT_COSTS, Plan, Target, build_plan, by_frequency, device_mib, evaluate, read_legacy_tiers
from .system import engine_path

def model_of(args):
    model = read_model(args.model)
    reason = model.unsupported_reason()
    if reason:
        raise ValueError(f"{model.name} : {reason}")
    if model.caution():
        print("attention : " + model.caution())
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
        raise argparse.ArgumentTypeError("format attendu : PERIPHERIQUE=Mio[:fixe_ms:expert_ms]")
    fields = rest.split(":")
    kind = "cpu" if name == "CPU" else "rpc" if name.startswith("RPC") else "gpu"
    try:
        fixed, each = (float(fields[1]), float(fields[2])) if len(fields) == 3 else DEFAULT_COSTS[kind]
        return Target(name, float(fields[0]), fixed, each)
    except (ValueError, IndexError):
        raise argparse.ArgumentTypeError(f"cible invalide : {text}") from None


def cmd_inspect(args):
    m = read_model(args.model)
    print(f"{m.name}\n  architecture {m.arch}, {m.n_layer} couches dont {m.n_auxiliary} auxiliaire(s), {m.size / 2**30:.1f} Gio en {len(m.files)} fichier(s), contexte d'entrainement {m.n_ctx_train}")
    if m.layers:
        sizes = {}
        for layer in m.layers:
            sizes.setdefault((layer.n_expert, layer.expert_bytes, layer.types, layer.auxiliary), []).append(layer.index)
        print(f"  {m.n_expert} experts, {m.n_expert_used} actifs par token")
        for (n, size, types, aux), layers in sizes.items():
            print(f"  {len(layers)} couche(s){' auxiliaire(s)' if aux else ''} : {n} experts de {size / 2**20:.4g} Mio ({', '.join(types)})")
    print("  placement : " + (m.unsupported_reason() or m.caution() or "pris en charge"))


def cmd_models(args):
    for path in list_models(args.folder):
        try:
            m = read_model(path)
            print(f"{m.name}  [{path.name}]\n  {m.size / 2**30:.1f} Gio en {len(m.files)} fichier(s), {m.arch}, placement : {m.unsupported_reason() or 'pris en charge'}")
        except GGUFError as e:
            print(f"{path.name}\n  inutilisable : {e}")


def cmd_devices(args):
    for d in hardware.detect(args.server, args.rpc or ""):
        print(f"{d.id:8} {d.name:45} {d.total_mib:6} Mio, {d.free_mib:6} libres  {d.link} {d.uuid} {d.note}")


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
        print(f"{path} : {activity.meta['passes']} passes, {int(activity.counts.sum())} activations")


def cmd_import(args):
    a = read_legacy_csv(args.trace, model_of(args).to_dict())
    a.save(args.output)
    print(f"{args.output} : {a.meta['passes']} passes, {int(a.counts.sum())} activations")


def load_mix(items: list[tuple[str, float]]) -> Activity:
    parts = [(Activity.load(p), w) for p, w in items]
    return parts[0][0] if len(parts) == 1 else merge(parts)


def show(name: str, r: dict):
    layers = ", ".join(f"{k} {v:.1f}" for k, v in r["layers_used_per_pass"].items())
    share = ", ".join(f"{k} {100 * v:.1f} %" for k, v in r["share_of_activations"].items())
    print(f"  {name:22} experts {r['estimated_ms']:6.2f} ms/passe (estimation) | couches utilisant : {layers} | activations : {share}")


def cmd_optimize(args):
    model = model_of(args)
    size = np.array(model.expert_sizes, float)
    activity = load_mix(args.activity)
    if activity.model["fingerprint"] != model.fingerprint:
        raise ValueError("le profil d'activite vient d'un autre modele")
    check = load_mix(args.validation) if args.validation else None
    usage = activity.usage()
    if check is None:  # keep one request out of four to judge the placement, then use everything
        groups = np.unique(activity.group)
        test = groups[3::4]
        if len(test):
            seen = [g for g in groups if g not in test]
            sub = replace(activity, counts=np.stack([activity.usage(p, seen).sum(0) for p in (PREFILL, DECODE)]).astype(np.uint64))
            unseen = activity.usage(groups=test)
            print("Sur des requetes non utilisees pour le placement :")
            show("meme nombre par couche", evaluate(by_frequency(sub, size, args.target), unseen, args.target))
            show("optimise", evaluate(build_plan(sub, size, args.target, usage=activity.usage(groups=seen)).device, unseen, args.target))
    plan = build_plan(activity, size, args.target)
    print("Plan final" + (", sur l'activite de validation :" if check else ", sur les donnees du placement :"))
    data = check.usage() if check else usage
    show("meme nombre par couche", evaluate(by_frequency(activity, size, args.target), data, args.target))
    show("optimise", evaluate(plan.device, data, args.target))
    for t, mib in zip(args.target, device_mib(plan.device, size, len(args.target))):
        print(f"  {t.id} : {mib:.0f} Mio d'experts, budget {t.budget_mib:.0f}")
    out = Path(args.output)
    plan.save(out)
    plan.export_engine(out.with_suffix(".placement"))
    print(f"{out} et {out.with_suffix('.placement')} ecrits")


def cmd_legacy(args):
    model = model_of(args)
    plan = read_legacy_tiers(args.csv, model.to_dict(), args.split, args.devices)
    size = np.array(model.expert_sizes, float)
    plan.save(args.output)
    plan.export_engine(Path(args.output).with_suffix(".placement"))
    for d, mib in zip(plan.devices, device_mib(plan.device, size, len(plan.devices))):
        print(f"  {d} : {mib:.0f} Mio d'experts")


def cmd_launcher(args):
    config = Config.load(args.config)
    if args.server:
        config.server = args.server
    if args.plan:
        plan = Plan.load(args.plan)
        if read_model(config.get("-m")).fingerprint != plan.model["fingerprint"]:
            raise ValueError("le plan a ete calcule pour un autre modele")
        path = Path(args.plan).with_suffix(".placement").resolve()
        plan.export_engine(path)
        config.use_placement(engine_path(path), plan.devices)
    for p in config.problems():
        print("attention :", p, file=sys.stderr)
    shell = Path(args.output).suffix == ".sh"
    Path(args.output).write_text(config.to_shell() if shell else config.to_bat(), encoding="utf-8", newline="")
    print(args.output)


def cmd_bench(args):
    config = Config.load(args.config)
    prompts = [p for name in args.prompts for p in session.read_prompts(name)["validation"]]
    r = session.bench(config, prompts, Path(args.output).with_suffix(".log"), args.tokens, args.repeat)
    Path(args.output).write_text(json.dumps(r), encoding="utf-8")
    print(f"{r['tokens_per_second']:.2f} t/s, {r['ms_per_pass']:.2f} ms par passe")


def cmd_auto(args):
    config = Config.load(args.config)
    if args.server:
        config.server = args.server
    args.model = config.get("-m")
    model = model_of(args)
    activity = load_mix(args.activity)
    if activity.model["fingerprint"] != model.fingerprint:
        raise ValueError("le profil d'activite vient d'un autre modele")
    goals = autotune.Goals(balance=args.balance, min_context=args.min_context, max_context=args.max_context, min_speed=args.min_speed, vram_limit_mib=dict(args.vram or []),
                           ram_limit_mib=args.ram, use_rpc=not args.no_rpc, level=args.level)
    devices = hardware.detect(config.server, "" if args.no_rpc else args.rpc or config.get("--rpc"))
    if args.rpc:
        config.set("--rpc", args.rpc)
    tuner = autotune.Tuner(config, model, devices, activity, goals, args.output, progress=lambda text: print(text, flush=True))
    results = tuner.search()
    best = autotune.choose(results, goals)
    print("\nMeilleurs compromis mesures :")
    for r in autotune.pareto(results):
        print(f"  {r.candidate.context:8} tokens : {r.speed:6.1f} t/s | experts : {', '.join(f'{k} {v} Mio' for k, v in r.experts_mib.items())}{'  <- choisi' if r is best else ''}")
    if best is None:
        raise ValueError("aucune configuration mesuree ne respecte les objectifs")
    print(autotune.write_launcher(best, Path(args.output) / f"serveur-choisi{autotune.LAUNCHER}"))


def cmd_learn(args):
    config = Config.load(args.config)
    model = read_model(config.get("-m"))
    folder = learn.folder_of(args.output, model.to_dict())
    found = sorted({s.key: s for p in args.history for s in history.read_history(p)}.values(), key=lambda s: s.started)
    picked, total = history.select(found, folder, args.budget)
    print(f"{len(found)} session(s), {len(picked)} a relire, environ {total} tokens")
    if picked and not args.dry_run:
        n = history.replay(config, model.to_dict(), picked, folder, progress=lambda text: print(text, flush=True))
        print(f"{n} profil(s) dans {folder}")


def limit(text: str) -> tuple[str, int]:
    name, _, value = text.partition("=")
    if not value.isdigit():
        raise argparse.ArgumentTypeError("format attendu : PERIPHERIQUE=Mio")
    return name, int(value)


def cmd_ui(args):
    from .ui import main as ui
    ui(args.config, args.folder)


def main() -> int:
    ap = argparse.ArgumentParser(prog="gartymoe", description="Placement des experts des modeles MoE pour llama.cpp")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(required=True, metavar="commande")

    def command(name, func, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(func=func)
        return p
    p = command("inspect", cmd_inspect, "Lire un modele GGUF")
    p.add_argument("model")
    p = command("models", cmd_models, "Lister les modeles d'un dossier, une seule entree par modele fractionne")
    p.add_argument("folder")
    p = command("devices", cmd_devices, "Lister les peripheriques du moteur")
    p.add_argument("server")
    p.add_argument("--rpc")
    p = command("profile", cmd_profile, "Enregistrer l'usage des experts par activite")
    p.add_argument("config", help="BAT ou configuration JSON")
    p.add_argument("activity", nargs="+", type=weighted, help="activite integree (" + ", ".join(sorted(x.stem for x in session.ACTIVITIES.glob("*.json"))) + ") ou fichier de prompts")
    p.add_argument("--tokens", type=int)
    p.add_argument("--part", choices=["train", "validation"], default="train")
    p.add_argument("-o", "--output", required=True, help="dossier")
    p = command("learn", cmd_learn, "Apprendre d'historiques d'agents IA (export Hermes, messages OpenAI, ShareGPT), sans executer d'outil ni garder de texte")
    p.add_argument("config", help="BAT ou configuration JSON, sans GPU distant")
    p.add_argument("history", nargs="+", help="fichiers JSON ou JSONL")
    p.add_argument("--budget", type=int, default=300000, help="tokens a relire au maximum")
    p.add_argument("--dry-run", action="store_true", help="compter seulement")
    p.add_argument("-o", "--output", required=True, help="dossier")
    p = command("import-trace", cmd_import, "Convertir une trace CSV de l'ancien profileur")
    p.add_argument("model")
    p.add_argument("trace")
    p.add_argument("-o", "--output", required=True)
    p = command("optimize", cmd_optimize, "Calculer un placement")
    p.add_argument("model")
    p.add_argument("activity", nargs="+", type=weighted, help="profil.npz[=poids]")
    p.add_argument("--target", action="append", type=target, required=True, help="PERIPHERIQUE=Mio[:fixe_ms:expert_ms], du plus rapide au plus lent")
    p.add_argument("--validation", nargs="+", type=weighted)
    p.add_argument("-o", "--output", required=True, help="plan.json")
    p = command("import-tiers", cmd_legacy, "Convertir un CSV layer,expert,rank,tier,count")
    p.add_argument("model")
    p.add_argument("csv")
    p.add_argument("--split", type=lambda s: [int(x) for x in s.split(",")], required=True)
    p.add_argument("--devices", type=lambda s: s.split(","), required=True)
    p.add_argument("-o", "--output", required=True)
    p = command("launcher", cmd_launcher, "Creer un BAT ou un script shell")
    p.add_argument("config")
    p.add_argument("--plan")
    p.add_argument("--server")
    p.add_argument("-o", "--output", required=True)
    p = command("bench", cmd_bench, "Mesurer la vitesse sans profilage")
    p.add_argument("config")
    p.add_argument("prompts", nargs="+")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("-o", "--output", required=True)
    p = command("auto", cmd_auto, "Chercher automatiquement les meilleurs reglages")
    p.add_argument("config", help="BAT ou configuration JSON de depart")
    p.add_argument("activity", nargs="+", type=weighted, help="profil.npz[=poids]")
    p.add_argument("--balance", type=float, default=0.0, help="0 : vitesse, 1 : contexte")
    p.add_argument("--level", choices=list(autotune.LEVELS), default="rapide")
    p.add_argument("--min-context", type=int, default=0)
    p.add_argument("--max-context", type=int, default=0)
    p.add_argument("--min-speed", type=float, default=0.0, help="tokens par seconde")
    p.add_argument("--vram", action="append", type=limit, help="limite d'un GPU, PERIPHERIQUE=Mio")
    p.add_argument("--ram", type=int, default=0, help="memoire vive maximale pour les experts, en Mio")
    p.add_argument("--rpc", help="serveurs distants hote:port")
    p.add_argument("--no-rpc", action="store_true")
    p.add_argument("--server")
    p.add_argument("-o", "--output", required=True, help="dossier")
    p = command("ui", cmd_ui, "Ouvrir l'application")
    p.add_argument("config", nargs="?")
    p.add_argument("--folder", help="dossier des profils, plans et mesures")
    args = ap.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"erreur : {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
