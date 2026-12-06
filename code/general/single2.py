"""Single-new-good neighbours S'={e}, e not in S, case II. Split by whether e is agent 2's unique top good
(every other good has v2 < v2(e)). Conjecture C: if so, hi_A >= s'."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); c = collections.Counter(); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5: continue
        e = int(np.argmax(Sp)); top = all(v2[j] < sp - 1e-12 for j in range(m) if j != e)
        hA = sh(iv[i][1]); lB = sh(iv[i + 1][0])
        key = 'top' if top else 'nottop'; c[key] += 1
        c[key + ' hiA>=s'] += hA >= sp - 1e-9; c[key + ' lB=0'] += lB <= 1e-9
        if top and hA < sp - 1e-9 and len(ex) < 4: ex.append((v1.round(4).tolist(), v2.round(4).tolist(), S.tolist(), e, round(hA, 4), round(lB, 4)))
print('m', m, dict(c)); [print(x) for x in ex]
