"""Round 31: adversarial hunt for a gap in one-good moves (S' = S + x). Clustered values (near-ties), annealing on the
smallest overlap hi_A - lo_B (shares) over all one-good-move neighbour pairs. Prints running minimum."""
import numpy as np, sys, time
from po import setup, pareto, lp_interval
m, secs, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r)
def score(v1, v2):
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 10))) < len(u1) or len(set(np.round(u2, 10))) < len(u2): return 9, None
    P = pareto(u1, u2); best = 9; arg = None
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        IA = lp_interval(B, u1, u2, k); IB = lp_interval(B, u1, u2, k2)
        if IA is None or IB is None: return -1, (S, Sp, 'empty')
        g = sh(IA[1]) - sh(IB[0])
        if g < best: best, arg = g, (S.astype(int).tolist(), Sp.astype(int).tolist(), sh(IA[1]), sh(IB[0]))
    return best, arg
def fresh():
    kind = rng.integers(3)
    if kind == 0: base = rng.choice([1, 1, 1, .3, .05], m)
    elif kind == 1: base = rng.random(m) ** 3
    else: base = np.round(rng.random(m) * 4) / 4 + .05
    return base * (1 + .08 * rng.standard_normal(m)) ** 2 + 1e-4, (base if rng.random() < .5 else rng.permutation(base)) * (1 + .08 * rng.standard_normal(m)) ** 2 + 1e-4
t0 = time.time(); glob = 9; restarts = 0
while time.time() - t0 < secs:
    v1, v2 = fresh(); cur, arg = score(v1, v2); restarts += 1
    if cur > 5: continue
    T = .02
    for step in range(150):
        n1 = v1 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4)); n2 = v2 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4))
        sc, ar = score(n1, n2)
        if sc < cur or rng.random() < np.exp(-(sc - cur) / T):
            v1, v2, cur, arg = n1, n2, sc, ar
        T *= .97
        if cur < glob:
            glob = cur; print(f'{time.time()-t0:.0f}s min overlap {glob:.5f}', arg, flush=True)
            if glob < -1e-9: print('GAP', (v1 / v1.sum()).tolist(), (v2 / v2.sum()).tolist(), flush=True)
print('done m', m, 'restarts', restarts, 'min', glob)
