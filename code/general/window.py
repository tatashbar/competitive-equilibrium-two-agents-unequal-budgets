"""Inside each Theorem-D window (between consecutive frontier splits A and B), which splits carry the equilibrium?
Hypothesis W: A or B itself always does (with general prices)."""
import numpy as np, sys
from po import *
def windows(u1, u2, po):
    nb = len(u1); ch = cheap(u1, u2, po)
    iv = [(lo, hi) for k in po for lo, hi, _ in ch[k] if hi > lo]
    g = [x for x in gaps(iv) if x[1] - x[0] > 1e-9]
    out = []
    for lo, hi in g:
        r = np.sqrt(lo * hi) if np.isfinite(hi) else lo * 2; b = r / (1 + r)
        pts = [(u1[k], 1 - u2[nb - 1 - k], k) for k in po]           # (x, y) = (a, 1 - c)
        A = max([p for p in pts if max(p[0], p[1]) < b], key=lambda p: p[0])
        Bp = min([p for p in pts if min(p[0], p[1]) > b], key=lambda p: p[0])
        out.append((lo, hi, A[2], Bp[2]))
    return out
if __name__ == '__main__':
    m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
    stats = {'windows': 0, 'A covers': 0, 'B covers': 0, 'A or B together cover': 0, 'neither': 0}; ex = []
    for n in range(N):
        sd = rng.choice([0.6, 1.2, 2.0])
        _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
        po = pareto(u1, u2)
        for lo, hi, ka, kb in windows(u1, u2, po):
            stats['windows'] += 1
            IA = lp_interval(B, u1, u2, ka); IB = lp_interval(B, u1, u2, kb)
            ca = IA is not None and IA[0] <= lo + 1e-9 and IA[1] >= hi - 1e-9
            cb = IB is not None and IB[0] <= lo + 1e-9 and IB[1] >= hi - 1e-9
            both = not gaps([x for x in [IA, IB] if x] + [(0, lo), (hi, 1e7)])
            stats['A covers'] += ca; stats['B covers'] += cb; stats['A or B together cover'] += both
            if not both:
                stats['neither'] += 1
                if len(ex) < 4: ex.append(dict(v1=np.round(v1, 4).tolist(), v2=np.round(v2, 4).tolist(), win=(round(lo, 4), round(hi, 4)), IA=IA, IB=IB, A=B[ka].astype(int).tolist(), B=B[kb].astype(int).tolist()))
    print(f'm={m}:', stats)
    for e in ex: print(e)
