import numpy as np, sys
from po import *
from window import windows
from window3 import prices_at
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); shown = 0
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    po = pareto(u1, u2); nb = len(B)
    for lo, hi, ka, kb in windows(u1, u2, po):
        S, S2 = B[ka].astype(bool), B[kb].astype(bool)
        if (~S & S2).sum() != 1 or (S & ~S2).sum() != 0: continue
        a, c = u1[ka], u2[nb-1-ka]; a2, c2 = u1[kb], u2[nb-1-kb]
        Ahi = (1 - c2) / c; Blo = a2 / (1 - a)
        x = int(np.where(~S & S2)[0][0])
        IA = lp_interval(B, u1, u2, ka); IB = lp_interval(B, u1, u2, kb)
        print(f'--- window r in ({lo:.4f},{hi:.4f}); rule A up to {Ahi:.4f}, rule B from {Blo:.4f}; IA={tuple(np.round(IA,4))} IB={tuple(np.round(IB,4))}')
        print(f'    a={a:.4f} c={c:.4f} a2={a2:.4f} c2={c2:.4f} x=item{x} v1x={v1[x]:.4f} v2x={v2[x]:.4f};  v1(T)={1-a:.4f}  v2(S)={1-c:.4f}')
        print('    S:', [(i, round(v1[i],3), round(v2[i],3)) for i in np.where(S)[0]], ' T:', [(i, round(v1[i],3), round(v2[i],3)) for i in np.where(~S)[0]])
        shown += 1
        if shown >= 8: sys.exit()
