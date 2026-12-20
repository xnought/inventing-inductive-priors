# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""R3: reinventing attention, scored under a fixed wall-clock budget.

Tasks use opaque token ids (no language, no names), so nothing hints at "attention":
  recall:    k1 v1 k2 v2 ... kL vL q   -> the v paired with key q
  induction: random tokens ... a b ... a  -> b (the token that followed the earlier a)
Each model trains on freshly generated sequences for BUDGET seconds of GPU time, then is
tested at the training length L and at 2L (length generalization).

Models:
  mlp        flattened embeddings (fixed length, no symmetry)
  gru        recurrent, sequential over positions (the pre-attention answer)
  attn       2-layer softmax-attention transformer (the known answer)
  symmetric  derived from the recall task's symmetry: the label is invariant to the order of the
             (key, value) pairs and depends on the query. Any such function can be written
             rho(sum_i phi(q, k_i, v_i)) (DeepSets); we take phi = g(q, k_i) * v_i with g a small
             MLP and normalise g over i. No softmax-attention module is used.
"""
import math, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
V, D, L, BUDGET, BATCH = 64, 64, 16, float(sys.argv[1]) if len(sys.argv) > 1 else 30.0, 256


def recall(b, L, dev=DEV):
    keys = torch.rand(b, V // 2, device=dev).argsort(1)[:, :L]  # distinct keys from the first half
    vals = torch.randint(V // 2, V, (b, L), device=dev)
    seq = torch.stack([keys, vals], 2).flatten(1)
    qi = torch.randint(0, L, (b,), device=dev)
    q = keys.gather(1, qi[:, None])
    return torch.cat([seq, q], 1), vals.gather(1, qi[:, None]).squeeze(1)


def induction(b, L, dev=DEV):
    n = 2 * L
    seq = torch.randint(0, V, (b, n), device=dev)
    a = torch.randint(0, V, (b,), device=dev)
    seq[seq == a[:, None]] = (a[:, None] + 1).expand_as(seq)[seq == a[:, None]] % V  # a appears once
    pos = torch.randint(0, n - 1, (b,), device=dev)
    seq.scatter_(1, pos[:, None], a[:, None])
    target = seq.gather(1, pos[:, None] + 1).squeeze(1)
    return torch.cat([seq, a[:, None]], 1), target


TASKS = {"recall": recall, "induction": induction}


class MLP(nn.Module):
    def __init__(self, T):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.net = nn.Sequential(nn.Linear(T * D, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, V))
        self.T = T

    def forward(self, s):
        if s.shape[1] != self.T:
            return None  # cannot run at a different length
        return self.net(self.emb(s).flatten(1))


class GRU(nn.Module):
    def __init__(self, T):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.rnn = nn.GRU(D, 256, batch_first=True)
        self.out = nn.Linear(256, V)

    def forward(self, s):
        h, _ = self.rnn(self.emb(s))
        return self.out(h[:, -1])


class Attn(nn.Module):
    def __init__(self, T, layers=2):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Embedding(512, D)
        layer = nn.TransformerEncoderLayer(D, 4, 4 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(D, V)

    def forward(self, s):
        x = self.emb(s) + self.pos(torch.arange(s.shape[1], device=s.device))
        return self.out(self.enc(x)[:, -1])


class Symmetric(nn.Module):
    """Pair-permutation invariant, query-conditioned: rho( sum_i w_i(q, k_i) * phi(v_i) )."""
    def __init__(self, T):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.g = nn.Sequential(nn.Linear(2 * D, 128), nn.ReLU(), nn.Linear(128, 1))
        self.phi = nn.Linear(D, D)
        self.rho = nn.Sequential(nn.Linear(2 * D, 256), nn.ReLU(), nn.Linear(256, V))

    def forward(self, s):
        e = self.emb(s)
        q, body = e[:, -1], e[:, :-1]
        if body.shape[1] % 2:
            body = body[:, :-1]
        k, v = body[:, 0::2], body[:, 1::2]  # the pair structure is the assumed symmetry unit
        w = self.g(torch.cat([q[:, None].expand_as(k), k], -1)).squeeze(-1)
        w = w - w.amax(1, keepdim=True)
        w = w.exp() / w.exp().sum(1, keepdim=True)  # normalise over pairs
        agg = (w[..., None] * self.phi(v)).sum(1)
        return self.rho(torch.cat([agg, q], -1))


MODELS = {"mlp": MLP, "gru": GRU, "attn": Attn, "symmetric": Symmetric}


def sync():
    if DEV == "mps":
        torch.mps.synchronize()
    elif DEV == "cuda":
        torch.cuda.synchronize()


def run(task, name, seed=0):
    torch.manual_seed(seed)
    gen = TASKS[task]
    T = gen(1, L)[0].shape[1]
    m = MODELS[name](T).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    sync(); t0 = time.perf_counter(); steps, frac = 0, 0.0
    while frac < 1:
        opt.param_groups[0]["lr"] = 1e-3 * (frac / 0.05 if frac < 0.05 else 0.5 * (1 + math.cos(math.pi * (frac - 0.05) / 0.95)))
        s, y = gen(BATCH, L)
        loss = F.cross_entropy(m(s), y)
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        if steps % 10 == 0:
            sync(); frac = (time.perf_counter() - t0) / BUDGET
    m.eval(); res = {"steps": steps}
    with torch.no_grad():
        for tag, length in (("acc_L", L), ("acc_2L", 2 * L)):
            s, y = gen(4000, length)
            out = m(s)
            res[tag] = None if out is None else round((out.argmax(1) == y).float().mean().item(), 3)
    return res


if __name__ == "__main__":
    # usage: r3_attention.py [budget_s] [task model [seed]]   (no task/model = run everything)
    if len(sys.argv) >= 4:
        task, name = sys.argv[2], sys.argv[3]
        seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        print(f"{task:9s} {name:9s} seed {seed} budget {BUDGET:g}s {DEV} {run(task, name, seed)}", flush=True)
    else:
        print(f"budget {BUDGET}s per run, L={L}, vocab {V}, device {DEV}")
        for task in TASKS:
            for name in MODELS:
                if name == "symmetric" and task != "recall":
                    continue  # its pair symmetry is derived for recall only
                print(f"{task:9s} {name:9s} {run(task, name)}", flush=True)
