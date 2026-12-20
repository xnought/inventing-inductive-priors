"""Problem: image-classification priors on a dataset family (see prior_bench.py).

Interface every problem module exports (used by propose.py):
  CAND, RES        candidates folder and results file (Path)
  score(path)      -> dict record; keys in HIDDEN_KEYS are recorded but never shown to the proposer
  PARETO_KEYS      keys to maximize jointly (the front)
  HIDDEN_KEYS      e.g. held-out scores
  PROMPT           str with {table}, {front}, {code} placeholders
  SEEDS            {name: source} baseline candidates
"""
import importlib.util, json, sys, time, traceback
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import prior_bench as pb

CAND, RES = ROOT / "candidates", ROOT / "results_family.jsonl"
MAX_PARAMS = 200_000
PARETO_KEYS = ("acc100", "img_s")
HIDDEN_KEYS = ("heldout100",)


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


PROMPT = """You are searching for neural-network inductive priors on ONE fixed problem.

Problem: a FAMILY of 10-way image classification datasets, all 14x14 grayscale in [0,1]:
handwritten digits, clothing photos, Japanese cursive characters, handwritten letters.
Each image is randomly shifted by up to 3 pixels at train and test time. Training sets are
tiny (100 or 300 images). A model is trained from scratch on each dataset separately; its
score is the MEAN accuracy across the family, so a prior must work on all of them, and the
final judgment also uses other image datasets you do not see.
Every model trains with AdamW + OneCycle for exactly 2,000 steps of batch 64. Max 200000 params.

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


SEEDS = {
    "mlp": "# idea: baseline MLP, no spatial prior\nimport torch.nn as nn\n\ndef make_model():\n    return nn.Sequential(nn.Flatten(), nn.Linear(196, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))\n",
    "cnn": "# idea: baseline CNN, 3x3 convs + pooling\nimport torch.nn as nn\n\ndef make_model():\n    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),\n                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),\n                         nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),\n                         nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 10))\n",
}

