"""Split consecutive Pareto pairs by case: I) a<1/2<s' (proved: both weak CE at 1/2), II) s'<=1/2, III) a>=1/2 (mirror of II).
In II check whether hi_A >= s' (then overlap is immediate since B is a CE at share s'); in III whether lo_B <= a."""
import numpy as np, sys
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); cnt = {'I': 0, 'II': 0, 'III': 0}; bad = {'II': [], 'III': []}
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a = u1[k]; sp = u2[k2]
        hiA = sh(iv[i][1]); loB = sh(iv[i + 1][0])
        if a < 0.5 < sp: cnt['I'] += 1; assert hiA >= 0.5 - 1e-9 and loB <= 0.5 + 1e-9, (hiA, loB)
        elif sp <= 0.5:
            cnt['II'] += 1
            if hiA < sp - 1e-9: bad['II'].append((round(a, 3), round(sp, 3), round(hiA, 4), round(loB, 4)))
        else:
            cnt['III'] += 1
            if loB > a + 1e-9: bad['III'].append((round(a, 3), round(sp, 3), round(hiA, 4), round(loB, 4)))
print('m', m, cnt, 'II fails', len(bad['II']), bad['II'][:5], 'III fails', len(bad['III']), bad['III'][:5])
