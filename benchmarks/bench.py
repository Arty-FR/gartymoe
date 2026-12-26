"""Benchmark an already running llama-server. Python 3 standard library only.

  python bench.py --label stable
  python bench.py --label essai
  python bench.py --compare results/stable.json results/essai.json
"""
import argparse, json, statistics, time, urllib.request
from pathlib import Path

HERE = Path(__file__).parent


def post(url, body, timeout):
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run(args):
    prompts = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
    base = dict(n_predict=args.tokens, temperature=0, seed=1234, stream=False,
                cache_prompt=False, return_tokens=True, ignore_eos=True)
    print("warmup", flush=True)
    post(args.url, {**base, "prompt": "Bonjour.", "n_predict": 64}, args.timeout)
    runs = []
    for rep in range(args.reps):
        for p in prompts:
            r = post(args.url, {**base, "prompt": p["prompt"]}, args.timeout)
            t = r["timings"]
            acc = t.get("draft_n_accepted", 0)
            row = dict(id=p["id"], rep=rep, prompt_n=t["prompt_n"], prompt_tps=t["prompt_per_second"],
                       predicted_n=t["predicted_n"], predicted_ms=t["predicted_ms"], tps=t["predicted_per_second"],
                       draft_n=t.get("draft_n", 0), draft_accepted=acc,
                       ms_per_pass=t["predicted_ms"] / max(1, t["predicted_n"] - acc), tokens=r.get("tokens", []))
            runs.append(row)
            print(f"rep {rep + 1}/{args.reps}  {p['id']:12s} {row['tps']:6.2f} t/s  "
                  f"{row['ms_per_pass']:6.2f} ms/passe  prompt {row['prompt_tps']:6.2f} t/s  MTP {acc}/{row['draft_n']}", flush=True)
    out = HERE / "results" / (Path(args.label).name + ".json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(label=args.label, date=time.strftime("%Y-%m-%d %H:%M"), tokens=args.tokens, runs=runs)), encoding="utf-8")
    print("Resultats :", out)
    summary(json.loads(out.read_text(encoding="utf-8")))


def rate(d):
    return 1000 * sum(r["predicted_n"] for r in d["runs"]) / sum(r["predicted_ms"] for r in d["runs"])


def summary(d):
    v = [r["tps"] for r in d["runs"]]
    print(f"{d['label']:14s} global {rate(d):.2f} t/s | mediane {statistics.median(v):.2f} | min {min(v):.2f} | max {max(v):.2f} | "
          f"{statistics.median(r['ms_per_pass'] for r in d['runs']):.2f} ms/passe (mediane)")


def compare(files):
    a, b = (json.loads(Path(f).read_text(encoding="utf-8")) for f in files)
    summary(a)
    summary(b)
    print(f"Ecart global : {100 * (rate(b) / rate(a) - 1):+.2f} %")
    for pid in dict.fromkeys(r["id"] for r in a["runs"]):
        x, y = ([r for r in d["runs"] if r["id"] == pid] for d in (a, b))
        if not y:
            print(f"  {pid}: absent du second fichier")
            continue
        s, t = x[0]["tokens"], y[0]["tokens"]
        if not s or not t:
            same = "tokens non fournis par le serveur"
        elif s == t:
            same = "tokens identiques"
        else:
            n = next((i for i, (u, v) in enumerate(zip(s, t)) if u != v), min(len(s), len(t)))
            same = f"DIVERGENCE apres {n} tokens"
        mx, my = (statistics.median(r["tps"] for r in z) for z in (x, y))
        print(f"  {pid:12s} {mx:6.2f} -> {my:6.2f} t/s ({100 * (my / mx - 1):+.1f} %)  {same}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--label", default="test")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    if a.reps < 1 or a.tokens < 1:
        ap.error("--reps et --tokens doivent valoir au moins 1")
    compare(a.compare) if a.compare else run(a)
