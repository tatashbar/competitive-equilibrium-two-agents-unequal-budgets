"""Round 31: x-free two-price test. For a one-good move, compute A's share interval with p_x = 0 forced and B's with q_x = 0
forced (each its own LP). If they overlap, A and B clear at a common share with x free (two different prices).
Compare with the single shared price (sharedgen LP) and the full LP ranges. Also the 9-good market."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
sh = lambda r: r / (1 + r)
def interval_fixed(B, u1, u2, k, x, rmax=1e6):
    m = B.shape[1]; S = B[k]; Sc = 1 - S; nb = len(B); comp = nb - 1 - k
    b1 = B[u1 > u1[k] + 1e-12]; b2 = B[u2 > u2[comp] + 1e-12]; R = m
    A = [np.r_[S, -1], np.r_[Sc, 0]] + [np.r_[-T, 1] for T in b1] + [np.r_[-T, 0] for T in b2]
    b = [0, 1] + [0] * len(b1) + [-1] * len(b2)
    bounds = [(0, 0) if j == x else (0, None) for j in range(m)] + [(0, rmax)]; out = []
    for sgn in (1, -1):
        rs = linprog(np.r_[np.zeros(m), sgn], A_ub=np.array(A), b_ub=np.array(b, float), bounds=bounds, method='highs')
        if rs.status: return None
        out.append(rs.x[R])
    return tuple(out)
def analyse(v1, v2, c, verbose=False):
    m = len(v1); _, v1, v2, B, u1, u2 = setup(np.array(v1, float), np.array(v2, float))
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        x = int(np.nonzero(Sp - S)[0][0]); c['moves'] += 1
        IA = interval_fixed(B, u1, u2, k, x); IB = interval_fixed(B, u1, u2, k2, x)
        ok = IA is not None and IB is not None and IA[1] >= IB[0] - 1e-9   # r = agent1/agent2 budget ratio; A's max r >= B's min r
        c['xfree overlap'] += ok
        if verbose or not ok:
            FA = lp_interval(B, u1, u2, k); FB = lp_interval(B, u1, u2, k2)
            if not ok: c['xfree fail'] += 1
            if verbose: print('  move x', x, 'A xfree', IA and (round(sh(IA[0]), 4), round(sh(IA[1]), 4)), 'B xfree', IB and (round(sh(IB[0]), 4), round(sh(IB[1]), 4)), 'full A hi', round(sh(FA[1]), 4), 'full B lo', round(sh(FB[0]), 4))
if __name__ == '__main__':
    c = collections.Counter()
    print('9-good market:'); analyse([535600, 422862, 870019, 794428, 649217, 2171, 366685, 432237, 415893], [832729, 632585, 775100, 373071, 41501, 816221, 923667, 632150, 600542], c, verbose=True)
    import sys
    for m in [int(t) for t in sys.argv[1:]]:
        rng = np.random.default_rng(m + 1234); c = collections.Counter()
        for it in range(120):
            if it % 2: base = rng.choice([1, 1, .3, .05], m); v1 = base * (1 + .1 * rng.standard_normal(m)) ** 2; v2 = rng.permutation(base) * (1 + .1 * rng.standard_normal(m)) ** 2
            else: v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
            _, a1, a2, B, u1, u2 = setup(v1, v2)
            if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
            analyse(v1, v2, c)
        print('m', m, dict(c), flush=True)
