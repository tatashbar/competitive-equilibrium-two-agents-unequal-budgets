"""Round 34: annealing hunt against Conjecture D (one-good moves: value points or counting points certify overlap).
Score = min over one-good moves of [max A-point - min B-point]. Negative = D fails; then also test the full LP overlap."""
import numpy as np, sys, time
from po import setup, pareto, lp_interval
m, secs, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r)
masks = [np.array([(k >> i) & 1 for i in range(m)], bool) for k in range(1, 1 << m)]
def cpoints(v1, v2, S):
    S = S.astype(bool); T = ~S; out = []
    a, c = v1[S].sum(), v2[T].sum()
    for K in masks:
        k1 = int((S & K).sum()); k2 = int((T & K).sum())
        t1 = -np.inf if k1 == 0 else v1[~K].sum() + np.sort(v1[K])[::-1][:k1 - 1].sum()
        t2 = -np.inf if k2 == 0 else v2[~K].sum() + np.sort(v2[K])[::-1][:k2 - 1].sum()
        if t1 <= a + 1e-12 and t2 <= c + 1e-12: out.append(k1 / (k1 + k2))
    return out
def score(v1, v2, full=False):
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 10))) < len(u1) or len(set(np.round(u2, 10))) < len(u2): return 9, None
    P = pareto(u1, u2); best = 9; arg = None
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        w1, w2 = ap - a, sp - s
        Ap = [a, s, sp / (1 + sp - s), s / (1 - w2)]; Bp = [ap, sp, ap / (1 + ap - a), a / (1 - w1)]
        g = max(Ap) - min(Bp)
        if g < best:   # only then compute counting
            g = max(Ap + cpoints(v1, v2, S)) - min(Bp + cpoints(v1, v2, Sp))
            if g < best:
                best, arg = g, (np.nonzero(S)[0].tolist(), int(np.nonzero(Sp - S)[0][0]))
                if full and g < 0:
                    FA = lp_interval(B, u1, u2, k); FB = lp_interval(B, u1, u2, k2); arg = arg + (round(sh(FA[1]), 5), round(sh(FB[0]), 5))
    return best, arg
def fresh():
    kind = rng.integers(3)
    if kind == 0: base = rng.choice([1, 1, 1, .3, .05], m)
    elif kind == 1: base = rng.random(m) ** 3
    else: base = np.round(rng.random(m) * 4) / 4 + .05
    return base * (1 + .08 * rng.standard_normal(m)) ** 2 + 1e-4, rng.permutation(base) * (1 + .08 * rng.standard_normal(m)) ** 2 + 1e-4
t0 = time.time(); glob = 9
while time.time() - t0 < secs:
    v1, v2 = fresh(); cur, arg = score(v1, v2)
    if cur > 5: continue
    T = .02
    for step in range(200):
        n1 = v1 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4)); n2 = v2 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4))
        sc, ar = score(n1, n2)
        if sc < cur or rng.random() < np.exp(-(sc - cur) / T): v1, v2, cur, arg = n1, n2, sc, ar
        T *= .97
        if cur < glob:
            glob = cur; print(f'{time.time()-t0:.0f}s min {glob:.5f}', arg, flush=True)
            if glob < -1e-9: print('DFAIL', score(v1, v2, True), (v1 / v1.sum()).tolist(), (v2 / v2.sum()).tolist(), flush=True)
print('done', m, glob)
