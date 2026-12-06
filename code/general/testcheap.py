"""(1) every cheap interval must lie inside the exact LP interval of the same allocation; (2) how much the cheap rules leave uncovered."""
import numpy as np, sys
from po import *
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
bad = 0; hard = 0; lpgap = 0; npo = []
for n in range(N):
    m_, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, 1.2, m)), np.exp(rng.normal(0, 1.2, m)))
    po = pareto(u1, u2); npo.append(len(po)); ch = cheap(u1, u2, po)
    lp = {k: lp_interval(B, u1, u2, k) for k in po}
    for k in po:
        for lo, hi, nm in ch[k]:
            if hi <= lo: continue
            L = lp[k]
            if L is None or lo < L[0] - 1e-7 or min(hi, 1e6) > L[1] + 1e-7:
                bad += 1
                if bad <= 5: print('VIOLATION', nm, (lo, hi), L)
    g = [x for x in gaps([(lo, hi) for k in po for lo, hi, _ in ch[k] if hi > lo]) if not (x[0] <= 1 <= x[1] and x[1] - x[0] < 1e-9)]
    gl = [x for x in gaps([lp[k] for k in po if lp[k]]) if x[1] - x[0] > 1e-7]
    hard += bool(g); lpgap += bool(gl)
print(f'm={m}: {N} pairs, mean PO allocations {np.mean(npo):.1f}; cheap-interval violations {bad}; pairs where cheap rules leave a gap {hard}; exact LP gaps {lpgap}')
