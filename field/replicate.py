"""Replicator: run a method on public tasks (new seeds) and on the hidden held-out variants.

    python replicate.py <folder with method.py> [--heldout] [--seeds 3]

Each family runs in a subprocess with a time limit. Writes <folder>/replication.json (public) and,
with --heldout, <folder>/heldout.json. Authors only ever see the coarse line printed for held-out.
"""
import importlib.util, json, multiprocessing as mp, os, sys, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import tasks as T

LIMIT = 120  # seconds per (family, variant, seed)
HIDDEN = Path.home() / "research" / "field_hidden" / "hidden.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def _worker(folder, family, variant, seed, q):
    try:
        os.chdir(folder)
        hid = _load(HIDDEN, "hidden").hidden if variant != "public" else None
        support, evals = T.build(family, variant, seed, hid)
        solve = _load(Path(folder) / "method.py", "method").solve
        errs = []
        for X, Y, Xt, Yt in evals:
            predict = solve(family, [(a.copy(), b.copy()) for a, b in support], X.copy(), Y.copy())
            errs.append(T.error(family, predict(Xt.copy()), Yt))
        q.put(float(np.mean(errs)))
    except Exception:
        q.put("ERROR " + traceback.format_exc()[-600:])


def run(folder, family, variant, seed):
    q = mp.Queue(); p = mp.Process(target=_worker, args=(folder, family, variant, seed, q)); t = time.time(); p.start()
    try:
        out = q.get(timeout=LIMIT)
    except Exception:
        out = f"ERROR timeout after {LIMIT}s"
    p.kill(); p.join()
    return out, round(time.time() - t, 1)


def evaluate(folder, heldout, seeds):
    hid = _load(HIDDEN, "hidden") if heldout else None
    res = {}
    for fam in T.FAMILIES:
        for variant in (hid.VARIANTS[fam] if heldout else ["public"]):
            vals, secs, err = [], 0, None
            for s in range(seeds):
                out, dt = run(folder, fam, variant, 1000 + s if not heldout else 5000 + s); secs += dt
                if isinstance(out, str):
                    err = out; break
                vals.append(out)
            res[f"{fam}/{variant}"] = {"error": err} if err else {"mean": round(float(np.mean(vals)), 4), "seeds": [round(v, 4) for v in vals], "seconds": secs}
    return res


if __name__ == "__main__":
    folder = str(Path(sys.argv[1]).resolve()); heldout = "--heldout" in sys.argv
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 3
    res = evaluate(folder, heldout, seeds)
    if not heldout:
        Path(folder, "replication.json").write_text(json.dumps(res, indent=1))
        for k, v in res.items():
            print(f"{k:32s}", v.get("mean", v.get("error", "")[:200]))
    else:
        # full detail stays in the hidden folder; the paper folder gets opaque ids and coarse scores only
        hid = HIDDEN.parent / "results"; hid.mkdir(exist_ok=True)
        (hid / (Path(folder).name + ".json")).write_text(json.dumps(res, indent=1))
        coarse, i = {}, {}
        for k, v in res.items():
            fam = k.split("/")[0]; i[fam] = i.get(fam, 0) + 1
            coarse[f"{fam}/H{i[fam]}"] = "error" if "error" in v else round(round(v["mean"] * 20) / 20, 2)
        Path(folder, "heldout_coarse.json").write_text(json.dumps(coarse, indent=1))
        for k, v in coarse.items():
            print(f"{k:16s}", v)
