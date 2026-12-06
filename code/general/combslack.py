"""Does combination pricing p = alpha v1 + (1-alpha) v2 WITH unspent budget cover every r != 1?"""
import numpy as np, sys
from po import *
def cs_intervals(B, u1, u2, po, alphas):
    nb = len(u1); out = []
    for k in po:
        comp = nb - 1 - k
        U1 = u1 > u1[k] + 1e-12; U2 = u2 > u2[comp] + 1e-12
        for al in alphas:
            p = al * u1 + (1 - al) * u2          # price of every bundle
            pS, pT = p[k], p[comp]
            P1 = p[U1].min() if U1.any() else np.inf; P2 = p[U2].min() if U2.any() else np.inf
            if P1 <= pS + 1e-12 or P2 <= pT + 1e-12: continue
            lo = pS / P2 if np.isfinite(P2) else 0.0; hi = P1 / pT if pT > 0 else np.inf
            if hi > lo: out.append((lo, hi, k, al))
    return out
if __name__ == '__main__':
    m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
    alphas = np.linspace(0, 1, 401); left = 0; ex = []
    for n in range(N):
        m_, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, 1.2, m)), np.exp(rng.normal(0, 1.2, m)))
        po = pareto(u1, u2); iv = cs_intervals(B, u1, u2, po, alphas)
        g = [x for x in gaps([(a, b) for a, b, _, _ in iv]) if x[1] - x[0] > 1e-6]
        if g: left += 1; ex.append(g)
    print(f'm={m}: {N} pairs; combination+slack leaves a gap in {left}', ex[:5])
