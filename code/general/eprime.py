"""Round 33: Conjecture E' (intrinsic form). For any Pareto split C = (S, T) of a market, let m1 = max v1(Z) over Z with
v2(Z) < s, and m2 = min v2(X) over X with v1(X) > a. A0: y(S)=1, y<=1 on {v2 < s}, y>=1 on {v1 > m1}; minimize y(T).
B0: y(S)=1, y<=1 on {v2 < m2}, y>=1 on {v1 > a}; maximize y(T). Claim min_A0 <= max_B0 (A0, B0 nonempty by v2/s, v1/a).
Implies the free-good conjecture (the actual windows in a one-good move are inside these)."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import setup, pareto
def lp(Bm, S, D, U, T, sgn):
    n = Bm.shape[1]
    r = linprog(sgn * T, A_ub=np.r_[D, -U], b_ub=np.r_[np.ones(len(D)), -np.ones(len(U))], A_eq=[S], b_eq=[1], bounds=[(0, None)] * n, method='highs')
    return r.fun * sgn if r.status == 0 else None
def check(v1, v2, B, u1, u2, S):
    a, s = S @ v1, S @ v2; T = 1 - S
    Dmask = (u2 < s - 1e-12) & (B.sum(1) > 0); Umask = u1 > a + 1e-12
    m1 = u1[Dmask].max() if Dmask.any() else -1; m2 = u2[Umask].min() if Umask.any() else 9
    lA = lp(B, S, B[Dmask], B[u1 > m1 + 1e-12], T, 1); hB = lp(B, S, B[(u2 < m2 - 1e-12) & (B.sum(1) > 0)], B[Umask], T, -1)
    return lA, hB, a, s, m1, m2
if __name__ == '__main__':
    m, Nit, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); shown = 0
    for it in range(Nit):
        if it % 2: base = rng.choice([1, 1, .3, .05], m); v1 = base * (1 + .1 * rng.standard_normal(m)) ** 2; v2 = rng.permutation(base) * (1 + .1 * rng.standard_normal(m)) ** 2
        else: v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
        _, v1, v2, B, u1, u2 = setup(v1, v2)
        if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
        for k in pareto(u1, u2):
            S = B[k]
            if S.sum() == 0 or S.sum() == m: continue
            lA, hB, a, s, m1, m2 = check(v1, v2, B, u1, u2, S); c['splits'] += 1
            if lA is None or hB is None: c['infeasible?'] += 1; continue
            ok = lA <= hB + 1e-9; c['ok'] += ok
            if not ok and shown < 5:
                shown += 1; print('  FAIL S', np.nonzero(S)[0].tolist(), 'v1', np.round(v1, 4).tolist(), 'v2', np.round(v2, 4).tolist(), 'minA', lA, 'maxB', hB, flush=True)
    print('m', m, dict(c), flush=True)
