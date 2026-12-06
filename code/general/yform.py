"""Round 36: does the shared side of a half-shared price have a simple form?
G1 variants: shared y on S equal to alpha*v1|S (Y1), alpha*v2|S (Y2), alpha*v1+beta*v2 (Y12); G2 variants on T' likewise (Z1, Z2, Z12).
Other sides, x prices and budget free."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto
def feas(B, u1, u2, kA, kB, v1, v2, side, basis):
    m = B.shape[1]; nb = len(B); nb_ = len(basis); n = 2 * m + 1 + nb_; Rr = 2 * m; A_ = []; b_ = []
    for off, k in ((0, kA), (m, kB)):
        S = B[k]; T = 1 - S; F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
        r = np.zeros(n); r[off:off + m] = S; r[Rr] = -1; A_.append(r); b_.append(0)
        r = np.zeros(n); r[off:off + m] = T; A_.append(r); b_.append(1)
        for U in F: r = np.zeros(n); r[off:off + m] = -U; r[Rr] = 1; A_.append(r); b_.append(0)
        for W in G: r = np.zeros(n); r[off:off + m] = -W; A_.append(r); b_.append(-1)
    Aeq = []
    for j in side:
        for off in (0, m):
            r = np.zeros(n); r[off + j] = 1
            for t, vec in enumerate(basis): r[2 * m + 1 + t] = -vec[j]
            Aeq.append(r)
    res = linprog(np.zeros(n), A_ub=np.array(A_), b_ub=np.array(b_), A_eq=np.array(Aeq), b_eq=np.zeros(len(Aeq)),
                  bounds=[(0, None)] * (2 * m) + [(0, 1e6)] + [(0, None)] * nb_, method='highs')
    return res.status == 0
if __name__ == '__main__':
    m = int(sys.argv[1]); N = int(sys.argv[2]); rng = np.random.default_rng(int(sys.argv[3])); tot = {}
    for it in range(N):
        if rng.random() < 0.5: v1 = rng.random(m); v2 = rng.random(m)
        else:
            base = rng.random(m) ** 2; v1 = base * np.exp(0.25 * rng.standard_normal(m)); v2 = base * np.exp(0.25 * rng.standard_normal(m))
        mm, v1, v2, B, u1, u2 = setup(v1, v2); po = pareto(u1, u2)
        for kA, kB in zip(po, po[1:]):
            S, Sp = B[kA], B[kB]
            if not (np.all(S <= Sp) and Sp.sum() == S.sum() + 1) or Sp.sum() == m or S.sum() == 0: continue
            if u1[kA] < .5 < u2[kB]: continue
            Sj = [j for j in range(m) if S[j]]; Tj = [j for j in range(m) if not Sp[j]]
            res = {nm: feas(B, u1, u2, kA, kB, v1, v2, side, bs) for nm, side, bs in
                   (('Y1', Sj, [v1]), ('Y2', Sj, [v2]), ('Y12', Sj, [v1, v2]), ('Z1', Tj, [v1]), ('Z2', Tj, [v2]), ('Z12', Tj, [v1, v2]))}
            tot['moves'] = tot.get('moves', 0) + 1
            for k2, v in res.items(): tot[k2] = tot.get(k2, 0) + v
    print(m, tot, flush=True)
