"""Case II: which single explicit test suffices? (iii) alpha* = a'/(1+a'-a) <= beta* = s'/(1+s'-s): then A's v2-price
interval [s, beta*] and B's v1-price interval [alpha*, a'] overlap (if s <= a'). Also check s <= a', and the residual."""
import numpy as np, sys
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); c = dict(n=0, iii=0, s_le_ap=0, resid=0, lB_le_beta=0, hA_ge_alpha=0); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5: continue
        c['n'] += 1; hA = sh(iv[i][1]); lB = sh(iv[i + 1][0])
        al = ap / (1 + ap - a); be = sp / (1 + sp - s)
        c['iii'] += al <= be + 1e-12; c['s_le_ap'] += s <= ap; c['lB_le_beta'] += lB <= be + 1e-9; c['hA_ge_alpha'] += hA >= al - 1e-9
        if al > be + 1e-12: 
            c['resid'] += 1
            if len(ex) < 5: ex.append(tuple(round(float(x), 4) for x in (a, s, ap, sp, al, be, hA, lB)))
print('m', m, c, ex)
