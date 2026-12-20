# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy", "torch"]
# ///
"""Toy track: exact analysis of the Experiment 1/2 grammar. No training needed for the theory part.

Every two-line program over x, w, b with ops @ + * - is turned into a polynomial f(x; w, b).
Then, exactly:
  1. Equivalence classes: programs with the same polynomial (up to renaming w <-> b, and sign
     flips of a weight, which is just a reparametrization) are one prior.
  2. Expressivity for the task family "all lines y = m x + c": which (m, c) can the class reach?
       full      every line
       almost    every line except a measure-zero set (reported)
       partial   only a lower-dimensional set of lines (e.g. m = c)
       none      not affine in x unless degenerate
  3. Compare with training (Experiment 2 mean loss over 16 random lines).
Runs in a few seconds.
"""
from itertools import permutations
import sympy as sp

x, w, b, m, c = sp.symbols("x w b m c", real=True)
VARS, OPS = ["x", "w", "b"], ["@", "+", "*", "-"]
SHAPE = {"x": ("N", 1), "w": (1, 1), "b": (1, 1)}  # as in the notebook


def combos(vs):
    return [(a, o, r) for o in OPS for a, r in permutations(vs, 2)]


def apply(o, A, sa, B, sb):
    """Symbolic value and shape, following torch semantics for these shapes; None if invalid."""
    if o == "@":
        if sa[1] != sb[0]:
            return None
        return A * B, (sa[0], sb[1])
    rows = sa[0] if sa[0] != 1 else sb[0]  # broadcasting; all column counts are 1 here
    if sa[0] != sb[0] and 1 not in (sa[0], sb[0]):
        return None
    return {"+": A + B, "*": A * B, "-": A - B}[o], (rows, 1)


def programs():
    env0 = {"x": (x, SHAPE["x"]), "w": (w, SHAPE["w"]), "b": (b, SHAPE["b"])}
    for a1, o1, r1 in combos(VARS):
        op1 = apply(o1, *env0[a1], *env0[r1])
        for a2, o2, r2 in combos(VARS + ["op1"]):
            name = (f"{a1}{o1}{r1}", f"{a2}{o2}{r2}")
            if op1 is None:
                yield name, None
                continue
            env = dict(env0, op1=op1)
            out = apply(o2, *env[a2], *env[r2])
            yield name, (sp.expand(out[0]) if out and out[1] == ("N", 1) else None)


def canonical(f):
    """Smallest string among the reparametrizations: swap w<->b, flip signs of w and/or b."""
    forms = []
    for sw in (False, True):
        g = f.subs({w: b, b: w}, simultaneous=True) if sw else f
        for s1 in (1, -1):
            for s2 in (1, -1):
                forms.append(sp.srepr(sp.expand(g.subs({w: s1 * w, b: s2 * b}, simultaneous=True))))
    return min(forms)


def expressivity(f):
    p = sp.Poly(f, x)
    coeffs = p.all_coeffs()[::-1]  # constant, x, x^2, ...
    B = coeffs[0] if len(coeffs) > 0 else sp.Integer(0)
    A = coeffs[1] if len(coeffs) > 1 else sp.Integer(0)
    higher = [h for h in coeffs[2:] if h != 0]
    eqs = [sp.Eq(A, m), sp.Eq(B, c)] + [sp.Eq(h, 0) for h in higher]
    J = sp.Matrix([A, B]).jacobian([w, b])
    if higher:
        # must kill the higher-order terms first; then see what is left
        sol = sp.solve(eqs, [w, b, m], dict=True) or sp.solve(eqs, [w, b, c], dict=True)
        return "none" if not sp.solve(eqs, [w, b], dict=True) else "partial", "needs x^2 term = 0"
    if J.rank() < 2:
        rel = sp.resultant(sp.numer(sp.together(A - m)), sp.numer(sp.together(B - c)), w) if A.has(w) else None
        return "partial", f"slope {A}, intercept {B}"
    sols = sp.solve(eqs, [w, b], dict=True)
    if not sols:
        return "partial", f"slope {A}, intercept {B}"
    # generic solution exists; find the lines where it breaks (denominators vanish)
    bad = set()
    for s in sols:
        for v in s.values():
            den = sp.denom(sp.together(v))
            if den != 1:
                bad.add(sp.Eq(sp.factor(den), 0))
    # a breaking condition only counts if the line is truly unreachable there
    missing = []
    for cond in bad:
        for mv in sp.solve(cond, m):
            e2 = [e.subs(m, mv) for e in eqs]
            if not sp.solve(e2, [w, b], dict=True):
                missing.append(f"m = {mv} with c != 0" if mv == 0 else f"m = {mv}")
    if missing:
        return "almost", "misses " + "; ".join(sorted(set(missing))) + f"  (slope {A}, intercept {B})"
    return "full", f"slope {A}, intercept {B}"


def main():
    progs = list(programs())
    valid = [(n, f) for n, f in progs if f is not None]
    classes = {}
    for n, f in valid:
        classes.setdefault(canonical(f), []).append((n, f))
    print(f"{len(progs)} programs, {len(valid)} valid, {len(classes)} distinct priors (equivalence classes)\n")

    # empirical loss from Experiment 2, if available
    try:
        import torch, experiment2 as e2
        torch.manual_seed(0)
        emp = {p: l for l, p in e2.search(*e2.make_family(e2.K))}
    except Exception as err:  # theory still prints without torch
        print("(no empirical comparison:", err, ")")
        emp = {}

    rows = []
    for key, members in classes.items():
        f = members[0][1]
        kind, note = expressivity(f)
        losses = [emp[n] for n, _ in members if n in emp]
        rows.append((kind, len(members), sp.sstr(f), note, min(losses) if losses else None, max(losses) if losses else None))
    order = {"full": 0, "almost": 1, "partial": 2, "none": 3}
    rows.sort(key=lambda r: (order[r[0]], r[4] if r[4] is not None else 0))
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    for kind in order:
        rs = by.get(kind, [])
        print(f"== {kind}: {len(rs)} priors, {sum(r[1] for r in rs)} programs")
        for r in rs[: 12 if kind != "full" else 99]:
            loss = "" if r[4] is None else f"  trained loss {r[4]:.2e}..{r[5]:.2e}"
            print(f"   f = {r[2]:22s} x{r[1]:3d} programs  {r[3]}{loss}")
        if len(rs) > 12 and kind != "full":
            print(f"   ... {len(rs) - 12} more")
    if emp:
        full_losses = [r[5] for r in by.get("full", []) if r[5] is not None]
        other_best = min(r[4] for k in ("almost", "partial", "none") for r in by.get(k, []) if r[4] is not None)
        print(f"\nworst trained loss among FULL priors: {max(full_losses):.2e}")
        print(f"best trained loss among all other priors: {other_best:.2e}")


if __name__ == "__main__":
    main()
