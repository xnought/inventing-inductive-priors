"""Reviewer r13: public replicator over many seeds via replicate.run (no replication.json written)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
import replicate
if __name__ == '__main__':
    folders = {'P13': 'papers/P13', 'sym': 'canon/symmetry_v1', 'base': 'canon/baseline'}
    seeds = range(1000, 1000 + int(sys.argv[1]))
    for fam in sys.argv[2:] or ['curves']:
        for name, f in folders.items():
            out = [replicate.run(str(Path(f).resolve()), fam, 'public', s) for s in seeds]
            vals = [o[0] for o in out]
            print(fam, name, 'mean', round(float(np.mean(vals)), 4), 'max_sec', max(o[1] for o in out), [round(v, 4) for v in vals], flush=True)
