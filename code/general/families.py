"""Which simple allocation families suffice to cover all r != 1?  Random pairs, m goods."""
import numpy as np, sys
sys.path.insert(0, '..'); from ce import bundles, interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); B = bundles(m)
def gaps(ivs):
    ivs = sorted(ivs); cur = 0; g = []
    for lo, hi in ivs:
        if lo > cur + 1e-7: g.append((cur, lo))
        cur = max(cur, hi)
    if cur < 1e5: g.append((cur, np.inf))
    return [x for x in g if not (x[0] <= 1 + 1e-7 and x[1] <= 1 + 1e-7 and x[1] - x[0] < 1e-7)]
def fam(v1, v2):
    o1 = np.argsort(v1); o2 = np.argsort(v2); orr = np.argsort(v1 / v2)
    F = {}
    def add(name, idx):
        S = np.zeros(m); S[list(idx)] = 1; F.setdefault(name, []).append(S)
    for k in range(m + 1):
        add('agent2 gets agent1-bottom-k', [j for j in range(m) if j not in o1[:k]])
        add('agent1 gets agent2-bottom-k', o2[:k])
        add('ratio prefix', orr[m-k:])
    return F
res = {}
for n in range(N):
    v1 = np.exp(rng.normal(0, 1.2, m)); v2 = np.exp(rng.normal(0, 1.2, m))
    cache = {}
    def iv(S):
        key = tuple(S.astype(int))
        if key not in cache: cache[key] = interval(v1, v2, S, B)
        return cache[key]
    F = fam(v1, v2)
    combos = {'bottom1': ['agent2 gets agent1-bottom-k'], 'bottom2': ['agent1 gets agent2-bottom-k'],
              'both bottoms': ['agent2 gets agent1-bottom-k', 'agent1 gets agent2-bottom-k'],
              'bottoms+ratio': list(F)}
    for c, names in combos.items():
        ivs = [iv(S) for nm in names for S in F[nm]]; ivs = [x for x in ivs if x]
        res[c] = res.get(c, 0) + (len(gaps(ivs)) > 0)
print(f'm={m}, {N} pairs; pairs left with a gap (other than at r=1) by family:', res)
