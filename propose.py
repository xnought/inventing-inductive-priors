# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision"]
# ///
"""LLM proposer: an agent writes candidate models, the bench scores them, repeat.

Each candidate is a file candidates/<name>.py defining make_model() -> nn.Module
(input: B x 1 x 14 x 14 float, output: B x 10 logits). Scoring uses prior_bench:
mean test accuracy at N=100 and N=300 over 3 seeds with a fixed 2,000-step budget,
plus training images per second on this machine. Results go to results.jsonl.

  uv run propose.py seed            # score the MLP and CNN baselines
  uv run propose.py loop 8          # 8 proposal rounds with `claude -p`
"""
import importlib.util, json, subprocess, sys, time, traceback
from pathlib import Path
import torch
import prior_bench as pb

ROOT = Path(__file__).parent
CAND, RES = ROOT / "candidates", ROOT / "results_family.jsonl"  # v1 single-dataset results: results.jsonl
CAND.mkdir(exist_ok=True)
MAX_PARAMS = 200_000


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_model


def score(path):
    rec = {"name": path.stem, "time": time.time()}
    try:
        make = load(path)
        m = make()
        rec["params"] = sum(p.numel() for p in m.parameters())
        out = m(torch.zeros(2, 1, pb.S, pb.S))
        assert out.shape == (2, 10), f"output shape {tuple(out.shape)}"
        assert rec["params"] <= MAX_PARAMS, f"too many params ({rec['params']})"
        for n in (100, 300):
            mean, per = pb.score_family(make, n, pb.SEARCH_SETS)
            rec[f"acc{n}"], rec[f"per{n}"] = round(mean, 4), per
        # held-out family: recorded for us, never shown to the proposer
        rec["heldout100"] = round(pb.score_family(make, 100, pb.HELDOUT_SETS)[0], 4)
        rec["img_s"] = round(pb.throughput(make))
    except Exception as e:
        rec["error"] = "".join(traceback.format_exception_only(e)).strip()[-400:]
    with RES.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def results():
    return [json.loads(l) for l in RES.read_text().splitlines()] if RES.exists() else []


def pareto(rs):
    ok = [r for r in rs if "error" not in r]
    return [r for r in ok if not any(o["acc100"] >= r["acc100"] and o["img_s"] >= r["img_s"]
                                     and (o["acc100"] > r["acc100"] or o["img_s"] > r["img_s"]) for o in ok)]


PROMPT = """You are searching for neural-network inductive priors on ONE fixed problem.

Problem: a FAMILY of 10-way image classification datasets, all 14x14 grayscale in [0,1]:
handwritten digits, clothing photos, Japanese cursive characters, handwritten letters.
Each image is randomly shifted by up to 3 pixels at train and test time. Training sets are
tiny (100 or 300 images). A model is trained from scratch on each dataset separately; its
score is the MEAN accuracy across the family, so a prior must work on all of them, and the
final judgment also uses other image datasets you do not see.
Every model trains with AdamW + OneCycle for exactly 2,000 steps of batch 64. Max {max_params} params.

Score has two axes, and we want the Pareto front:
  - acc100 / acc300: test accuracy at N=100 / N=300, averaged over the family and 2 seeds
  - img_s: training images per second on an Apple-silicon GPU (MPS), batch 256 (throughput)

Results so far (name, params, acc100, acc300, img_s, per-dataset acc100, or error):
{table}

Current Pareto front (acc100 vs img_s): {front}

Code of the front members:
{code}

Write ONE new candidate that you expect to move the Pareto front: either higher acc100 at similar
speed, or much faster at similar accuracy. Prefer new structural ideas (weight sharing, locality,
pooling, equivariance, parameter tying, fused/cheap ops) over just tuning widths. Avoid repeating
a design already listed.

Reply with ONLY a python file, no prose, no markdown fences. It must import torch / torch.nn /
torch.nn.functional only, define make_model() returning an nn.Module mapping (B,1,14,14) -> (B,10),
and start with a one-line comment "# idea: ..." describing the prior being tested."""


def propose(round_no):
    rs = results()
    table = "\n".join(
        f"{r['name']}: " + (f"error {r['error'][:120]}" if "error" in r else
                            f"{r['params']} params, acc100 {r['acc100']}, acc300 {r['acc300']}, img_s {r['img_s']}, per-dataset {r['per100']}")
        for r in rs)
    front = pareto(rs)
    code = "\n\n".join(f"### {r['name']}\n" + (CAND / f"{r['name']}.py").read_text() for r in front
                       if (CAND / f"{r['name']}.py").exists())
    prompt = PROMPT.format(max_params=MAX_PARAMS, table=table, code=code,
                           front=", ".join(r["name"] for r in front))
    out = subprocess.run(["claude", "-p", prompt, "--disallowedTools", "Bash,Edit,Write,Read"],
                         capture_output=True, text=True, timeout=600).stdout
    out = out.strip().removeprefix("```python").removeprefix("```").removesuffix("```").strip()
    path = CAND / f"llm_{round_no:03d}.py"
    path.write_text(out + "\n")
    return path


SEEDS = {
    "mlp": "# idea: baseline MLP, no spatial prior\nimport torch.nn as nn\n\ndef make_model():\n    return nn.Sequential(nn.Flatten(), nn.Linear(196, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))\n",
    "cnn": "# idea: baseline CNN, 3x3 convs + pooling\nimport torch.nn as nn\n\ndef make_model():\n    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),\n                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),\n                         nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),\n                         nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 10))\n",
}

if __name__ == "__main__":
    if sys.argv[1] == "rescore":  # score every existing candidate on the current bench
        for p in sorted(CAND.glob("*.py")):
            print(score(p), flush=True)
    elif sys.argv[1] == "seed":
        for name, src in SEEDS.items():
            p = CAND / f"{name}.py"; p.write_text(src); print(score(p), flush=True)
    elif sys.argv[1] == "loop":
        start = max([int(p.stem[4:]) for p in CAND.glob("llm_*.py")] + [-1]) + 1
        for i in range(start, start + int(sys.argv[2])):
            p = propose(i)
            print(p.read_text().splitlines()[0][:150], flush=True)
            print(score(p), flush=True)
        print("front:", [r["name"] for r in pareto(results())])
