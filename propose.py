# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision"]
# ///
"""Generic LLM proposer: an agent writes candidates, a problem module scores them, repeat.

  uv run propose.py --problem problems/images.py seed      # score the problem's baselines
  uv run propose.py --problem problems/images.py loop 8    # 8 proposal rounds with `claude -p`
  uv run propose.py --problem problems/images.py rescore   # rescore every candidate

A problem module (a .py path or a dotted module) exports CAND, RES, score(path), PARETO_KEYS,
HIDDEN_KEYS, PROMPT (with {table}, {front}, {code}) and SEEDS. See problems/images.py.
Hidden keys (held-out scores) are recorded but never shown to the proposer.
"""
import argparse, importlib, importlib.util, json, subprocess
from pathlib import Path


def load_problem(spec):
    if spec.endswith(".py"):
        s = importlib.util.spec_from_file_location("problem", Path(spec).resolve())
        mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod)
        return mod
    return importlib.import_module(spec)


def results(pr):
    return [json.loads(l) for l in pr.RES.read_text().splitlines()] if pr.RES.exists() else []


def pareto(pr, rs):
    ok = [r for r in rs if "error" not in r and all(k in r for k in pr.PARETO_KEYS)]
    def dom(o, r):
        return all(o[k] >= r[k] for k in pr.PARETO_KEYS) and any(o[k] > r[k] for k in pr.PARETO_KEYS)
    return [r for r in ok if not any(dom(o, r) for o in ok)]


def shown(pr, r):
    return {k: v for k, v in r.items() if k not in pr.HIDDEN_KEYS and k != "time"}


def propose(pr, round_no):
    rs = results(pr)
    table = "\n".join(json.dumps(shown(pr, r)) for r in rs)
    front = pareto(pr, rs)
    code = "\n\n".join(f"### {r['name']}\n" + (pr.CAND / f"{r['name']}.py").read_text() for r in front
                       if (pr.CAND / f"{r['name']}.py").exists())
    prompt = pr.PROMPT.format(table=table, code=code, front=", ".join(r["name"] for r in front))
    out = subprocess.run(["claude", "-p", prompt, "--disallowedTools", "Bash,Edit,Write,Read"],
                         capture_output=True, text=True, timeout=900).stdout
    out = out.strip().removeprefix("```python").removeprefix("```").removesuffix("```").strip()
    path = pr.CAND / f"llm_{round_no:03d}.py"
    path.write_text(out + "\n")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="problems/images.py")
    ap.add_argument("cmd", choices=["seed", "loop", "rescore"])
    ap.add_argument("rounds", nargs="?", type=int, default=6)
    a = ap.parse_args()
    pr = load_problem(a.problem)
    pr.CAND.mkdir(parents=True, exist_ok=True)
    if a.cmd == "rescore":
        for p in sorted(pr.CAND.glob("*.py")):
            print(pr.score(p), flush=True)
    elif a.cmd == "seed":
        for name, src in pr.SEEDS.items():
            p = pr.CAND / f"{name}.py"; p.write_text(src); print(pr.score(p), flush=True)
    else:
        start = max([int(p.stem[4:]) for p in pr.CAND.glob("llm_*.py")] + [-1]) + 1
        for i in range(start, start + a.rounds):
            p = propose(pr, i)
            print(p.read_text().splitlines()[0][:150], flush=True)
            print(pr.score(p), flush=True)
        print("front:", [r["name"] for r in pareto(pr, results(pr))])
