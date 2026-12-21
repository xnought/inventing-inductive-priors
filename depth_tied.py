# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""Row 2 follow-up: the same sawtooth targets, but the candidate is ONE small unit
g(x) = v . relu(w x + b) + c  (width 2 or 3) applied k times with shared weights (7 or 10 parameters).
Question: does reuse (composition of one learned piece) make depth findable by training?
Also tests transfer: fit the unit on tent^1..3 jointly, then evaluate it unchanged on tent^4 and tent^5."""
import torch
torch.manual_seed(0)
R, STEPS, N = 64, 4000, 256
x = torch.linspace(0, 1, N)
def target(k):
    y = x.clone()
    for _ in range(k):
        y = 1 - (2 * y - 1).abs()
    return y
def unit(h, P):
    w, b, v, c = P
    return (torch.relu(h.unsqueeze(-1) * w + b) * v).sum(-1) + c
def init(width):
    return [(torch.randn(R, 1, width)).requires_grad_(), (torch.rand(R, 1, width) - 0.5).requires_grad_(),
            (torch.randn(R, 1, width)).requires_grad_(), torch.zeros(R, 1, requires_grad=True)]
def apply(P, k):
    h = x.expand(R, N)
    for _ in range(k):
        h = unit(h, P)
    return h
for width in (2, 3):
    print(f"unit width {width} ({3 * width + 1} parameters), applied k times with shared weights:")
    for k in range(1, 6):
        P = init(width); opt = torch.optim.Adam(P, 0.01); y = target(k)
        for _ in range(STEPS):
            loss = (apply(P, k) - y).pow(2).mean(1); loss = torch.nan_to_num(loss, nan=1e3, posinf=1e3)
            opt.zero_grad(); loss.sum().backward(); opt.step()
        print(f"   tent^{k}: best MSE {loss.min().item():.1e}, {(loss < 1e-3).float().mean().item():.0%} of 64 restarts solve it")
    P = init(width); opt = torch.optim.Adam(P, 0.01)
    for _ in range(STEPS):
        loss = sum((apply(P, k) - target(k)).pow(2).mean(1) for k in (1, 2, 3)); loss = torch.nan_to_num(loss, nan=1e3, posinf=1e3)
        opt.zero_grad(); loss.sum().backward(); opt.step()
    best = loss.argmin()
    with torch.no_grad():
        print("   trained jointly on tent^1..3, same weights evaluated on deeper targets:",
              {f"tent^{k}": f"{(apply(P, k) - target(k)).pow(2).mean(1)[best].item():.1e}" for k in (1, 2, 3, 4, 5, 6)})
