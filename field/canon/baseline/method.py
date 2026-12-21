"""Canon baseline: no prior. Dense least squares / most-common-value / straight line."""
import numpy as np

def solve(family, support, X, Y):
    if family == "recall":
        def predict(Xq):
            out = []
            for row in Xq:  # guess a token from the sequence that has been a label before, else any
                labels = set(Y.tolist()); cand = [t for t in row[:-1] if t in labels]
                out.append(cand[0] if cand else row[1])
            return np.array(out)
        return predict
    A = np.c_[X, np.ones(len(X))] if family == "curves" else X
    W = np.linalg.lstsq(A, Y, rcond=None)[0]
    return lambda Xq: (np.c_[Xq, np.ones(len(Xq))] if family == "curves" else Xq) @ W
