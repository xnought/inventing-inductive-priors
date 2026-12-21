"""Replicator: run a method on public tasks (new seeds) and on the hidden held-out variants.

    python replicate.py <folder with method.py> [--heldout] [--seeds 3]

Each family runs in a subprocess with a time limit. Writes <folder>/replication.json (public) and,
with --heldout, <folder>/heldout.json. Authors only ever see the coarse line printed for held-out.
"""
import importlib.util, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import tasks as T

LIMIT = 120  # seconds per (family, variant, seed)
HIDDEN = Path.home() / "research" / "field_hidden" / "hidden.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


RUNNER = r"""
import sys, importlib.util, numpy as np
d = np.load(sys.argv[1], allow_pickle=False)
family = str(d["family"]); k = int(d["k"]); ne = int(d["ne"])
spec = importlib.util.spec_from_file_location("method", sys.argv[3]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
out = {}
for j in range(ne):
    support = [(d[f"s{i}x"].copy(), d[f"s{i}y"].copy()) for i in range(k)]
    predict = m.solve(family, support, d[f"e{j}x"].copy(), d[f"e{j}y"].copy())
    out[f"p{j}"] = np.asarray(predict(d[f"e{j}t"].copy()))
np.savez(sys.argv[2], **out)
"""


def run(folder, family, variant, seed):
    """Trusted parent builds the tasks and scores. The method runs in a separate sandboxed process that
    receives only (family name, support pairs, train pairs, test inputs): no labels, no hidden module,
    no network, no read access to the hidden folder, writes only inside a throwaway copy."""
    import shutil, subprocess, tempfile
    t0 = time.time()
    hid = _load(HIDDEN, "hidden").hidden if variant != "public" else None
    support, evals = T.build(family, variant, seed, hid)
    tmp = Path(tempfile.mkdtemp(prefix="fieldrun_", dir="/private/tmp"))
    try:
        field = Path(__file__).resolve().parent
        work = tmp / "field"
        shutil.copytree(field / "canon", work / "canon", ignore=shutil.ignore_patterns("*.json", "__pycache__"))
        rel = Path(folder).resolve().relative_to(field)
        shutil.copytree(folder, work / rel, ignore=shutil.ignore_patterns("*.json", "__pycache__", "review*"), dirs_exist_ok=True)
        arrs = {"family": np.array(family), "k": np.array(len(support)), "ne": np.array(len(evals))}
        for i, (a, b) in enumerate(support):
            arrs[f"s{i}x"], arrs[f"s{i}y"] = a, b
        for j, (X, Y, Xt, _) in enumerate(evals):
            arrs[f"e{j}x"], arrs[f"e{j}y"], arrs[f"e{j}t"] = X, Y, Xt
        np.savez(tmp / "in.npz", **arrs); (tmp / "runner.py").write_text(RUNNER)
        profile = (f'(version 1)(allow default)(deny network*)'
                   f'(deny file-read* (subpath "{HIDDEN.parent}"))(deny file-read* (subpath "{field}"))'
                   f'(deny file-write*)(allow file-write* (subpath "{tmp}"))(allow file-write* (literal "/dev/null"))')
        cmd = ["sandbox-exec", "-p", profile, sys.executable, str(tmp / "runner.py"), str(tmp / "in.npz"), str(tmp / "out.npz"), str(work / rel / "method.py")]
        try:
            pr = subprocess.run(cmd, cwd=work / rel, capture_output=True, text=True, timeout=LIMIT, start_new_session=True)
        except subprocess.TimeoutExpired:
            return f"ERROR timeout after {LIMIT}s", round(time.time() - t0, 1)
        if pr.returncode != 0 or not (tmp / "out.npz").exists():
            return "ERROR " + pr.stderr[-600:], round(time.time() - t0, 1)
        out = np.load(tmp / "out.npz", allow_pickle=False)
        errs = [T.error(family, out[f"p{j}"], Yt) for j, (_, _, _, Yt) in enumerate(evals)]
        return float(np.mean(errs)), round(time.time() - t0, 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
    if heldout:
        marker = HIDDEN.parent / "queries" / (Path(folder).name + ".used")
        marker.parent.mkdir(exist_ok=True)
        if marker.exists() and "--editor-override" not in sys.argv:
            sys.exit("held-out budget spent for this paper this round (one query per paper per round)")
        marker.write_text(time.strftime("%F %T"))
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
