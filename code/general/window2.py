"""Inside windows: does 'A priced by v2' (r < (1-c')/c) together with 'B priced by v1' (r > a'/(1-a)) cover the window?"""
import numpy as np, sys
from po import *
from window import windows
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
tot = cov = 0; ex = []
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    po = pareto(u1, u2); nb = len(B)
    for lo, hi, ka, kb in windows(u1, u2, po):
        a, c = u1[ka], u2[nb-1-ka]; a2, c2 = u1[kb], u2[nb-1-kb]
        Ahi = (1 - c2) / c; Blo = a2 / (1 - a)
        ok = not gaps([(0, Ahi), (Blo, 1e7), (0, lo), (hi, 1e7)]); tot += 1; cov += ok
        if not ok and len(ex) < 3:
            IA = lp_interval(B, u1, u2, ka); IB = lp_interval(B, u1, u2, kb)
            ex.append(dict(win=(round(lo,4), round(hi,4)), Ahi=round(Ahi,4), Blo=round(Blo,4), IA=IA, IB=IB, a=a, c=c, a2=a2, c2=c2, v1=np.round(v1,4).tolist(), v2=np.round(v2,4).tolist(), A=B[ka].astype(int).tolist(), Bs=B[kb].astype(int).tolist()))
print(f'm={m}: windows {tot}, covered by the two closed-form rules {cov}')
for e in ex: print(e)
