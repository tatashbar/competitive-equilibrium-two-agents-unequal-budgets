"""Do allocations that are prefixes of the v1/v2 ratio order (agent 1 gets the goods it likes relatively most) alone cover all r != 1?"""
import numpy as np, sys, itertools
sys.path.insert(0, '..'); from ce import bundles, interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); B = bundles(m)
def cover(ivs):
    ivs = sorted(ivs); cur = 0; gaps = []
    for lo, hi in ivs:
        if lo > cur + 1e-7: gaps.append((cur, lo))
        cur = max(cur, hi)
    if cur < 1e5: gaps.append((cur, np.inf))
    return gaps
fail = 0
for n in range(N):
    v1 = np.exp(rng.normal(0, 1.2, m)); v2 = np.exp(rng.normal(0, 1.2, m)); o = np.argsort(-v1 / v2)
    ivs = []
    for k in range(m + 1):
        S = np.zeros(m); S[o[:k]] = 1
        iv = interval(v1, v2, S, B)
        if iv: ivs.append(iv)
    g = cover(ivs)
    if g: fail += 1
    if n < 3 or (g and fail <= 3): print(n, 'prefix intervals', [(round(a, 3), round(b, 3)) for a, b in sorted(ivs)], 'gaps', [(round(a, 3), round(b, 3)) for a, b in g])
print(f'm={m}: {fail}/{N} instances where ratio prefixes alone leave a gap')
