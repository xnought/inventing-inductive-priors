import sys, numpy as np
sys.path.insert(0, "papers/P12/review_r12_scratch"); import stress as S
sup, ev = S.build("fresh_perm_scaled", 0, n_support=8)
for X, Y, Xt, Yt in ev[::-1][:4]:
    p = S.P12.solve("filters", sup, X, Y)(Xt)
    Wb = np.linalg.lstsq(X, Y, rcond=None)[0]
    print("P12 err %.2f  pred/true rms %.1f  base err %.2f" % (S.T.error("filters", p, Yt), np.sqrt((p**2).mean() / (Yt**2).mean()), S.T.error("filters", Xt @ Wb, Yt)))
