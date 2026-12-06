"""Hypothesis: a split's budget range is cut out by integral packing obstructions.
If j disjoint bundles each beat S for agent 1 and l more disjoint bundles each beat T for agent 2 (all disjoint),
then with p(S)=b, p(T)=1-b, p(M)=1:  j*b + l*(1-b) <= 1.  Compare the range these give with the exact LP range."""
import numpy as np, sys, collections, itertools
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r); full = (1 << m) - 1
masks = [int(''.join(str(int(x)) for x in row), 2) for row in itertools.product([0, 1], repeat=m)]
def pairs_achievable(Fmin, Gmin):
    # achievable (j, l) with disjoint sets; DP over used-items mask
    ach = {0: {(0, 0)}}; out = {(0, 0)}
    frontier = [0]
    seen = {0}
    while frontier:
        new = []
        for u in frontier:
            for kind, fam in ((0, Fmin), (1, Gmin)):
                for s in fam:
                    if s & u: continue
                    w = u | s; add = {(j + (kind == 0), l + (kind == 1)) for j, l in ach[u]}
                    if w not in ach: ach[w] = set()
                    if not add <= ach[w]: ach[w] |= add; new.append(w)
        frontier = list(set(new))
    for v in ach.values(): out |= v
    return out
def minimal(fam):
    fam = sorted(fam, key=lambda x: bin(x).count('1')); res = []
    for s in fam:
        if not any((t & s) == t for t in res): res.append(s)
    return res
for it in range(N):
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); nb = len(B)
    for k in P:
        iv = lp_interval(B, u1, u2, k)
        if iv is None: continue
        lo, hi = sh(iv[0]), sh(iv[1]); comp = nb - 1 - k
        Fm = minimal([masks[i] for i in range(nb) if u1[i] > u1[k] + 1e-12])
        Gm = minimal([masks[i] for i in range(nb) if u2[i] > u2[comp] + 1e-12])
        pl, ph = 0.0, 1.0
        for j, l in pairs_achievable(Fm, Gm):
            if j > l: ph = min(ph, (1 - l) / (j - l))
            elif l > j: pl = max(pl, 1 - (1 - j) / (l - j) if False else (l - 1) / (l - j))
            elif j == l and j >= 2: st['j=l>=2 (contradiction)'] += 1
        st['splits'] += 1
        okh = abs(ph - hi) < 1e-7 or (ph >= 1 - 1e-9 and hi > 1 - 1e-6); okl = abs(pl - lo) < 1e-7 or (pl <= 1e-9 and lo < 1e-6)
        st['hi matches packing'] += okh; st['lo matches packing'] += okl
        if not okh and st['shown'] < 4: st['shown'] += 1; print('  hi mismatch: LP', round(hi, 5), 'packing', round(ph, 5))
print(m, dict(st))
