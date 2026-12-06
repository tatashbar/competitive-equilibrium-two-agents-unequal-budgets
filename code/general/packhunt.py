"""The packing lemma fails for bare threshold families (n=8). Hunt for a market built on such a weight vector where a
single-new-good top-case pair has a gap (hi_A < lo_B), and check whether the union of all PO ranges still covers."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval, gaps
cases = [([12, 3, 27, 9, 38, 22, 38, 31], 136), ([10, 35, 7, 30, 35, 31, 8, 9], 64), ([10, 29, 12, 28, 23, 23, 24, 6], 125)]
N, seed = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed); c = collections.Counter(); found = []
sh = lambda r: r / (1 + r)
for it in range(N):
    w, t = cases[it % 3]; v2 = np.array(w + [t], float)
    v1 = rng.random(9) ** rng.choice([1, 2, 3]); v1[8] *= rng.uniform(1, 6)
    _, v1n, v2n, B, u1, u2 = setup(v1, v2 + rng.random(9) * 1e-6)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and Sp[8] == 1 and S[8] == 0): continue
        c['top pairs'] += 1
        if iv[i] is None or iv[i + 1] is None: c['empty range'] += 1; continue
        hA, lB = sh(iv[i][1]), sh(iv[i + 1][0])
        if hA < lB - 1e-9:
            c['GAP'] += 1; g = gaps([x for x in iv if x is not None])
            found.append((v1.round(5).tolist(), it % 3, S.tolist(), round(hA, 5), round(lB, 5), [(round(sh(a), 5), round(sh(b), 5)) for a, b in g]))
print(dict(c)); [print(f) for f in found[:5]]
