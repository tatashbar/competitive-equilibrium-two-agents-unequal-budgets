"""Round 36: monotone comparative statics inside half-shared prices.
G1o: p=q on S, q >= p on T', q_x <= p_x.   G1r: p=q on S, q <= p on T'.
G2o: p=q on T', q >= p on S, q_x <= p_x.  G2r: p=q on T', q <= p on S.  Mo: q>=p on T', q<=p on S (no sharing)."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto
def feas(B, u1, u2, kA, kB, eq, ge):     # ge: list of (j): q_j >= p_j ; negative index encodes q_j <= p_j via ('le', j)
    m = B.shape[1]; nb = len(B); n = 2 * m + 1; Rr = 2 * m; A_ = []; b_ = []
    for off, k in ((0, kA), (m, kB)):
        S = B[k]; T = 1 - S; F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
        r = np.zeros(n); r[off:off + m] = S; r[Rr] = -1; A_.append(r); b_.append(0)
        r = np.zeros(n); r[off:off + m] = T; A_.append(r); b_.append(1)
        for U in F: r = np.zeros(n); r[off:off + m] = -U; r[Rr] = 1; A_.append(r); b_.append(0)
        for W in G: r = np.zeros(n); r[off:off + m] = -W; A_.append(r); b_.append(-1)
    for kind, j in ge:
        r = np.zeros(n); s = 1 if kind == 'ge' else -1; r[j] = s; r[m + j] = -s; A_.append(r); b_.append(0)   # s*(p_j - q_j) <= 0
    Aeq = []
    for j in eq: r = np.zeros(n); r[j] = 1; r[m + j] = -1; Aeq.append(r)
    res = linprog(np.zeros(n), A_ub=np.array(A_), b_ub=np.array(b_), A_eq=np.array(Aeq) if Aeq else None, b_eq=np.zeros(len(Aeq)) if Aeq else None,
                  bounds=[(0, None)] * (2 * m) + [(0, 1e6)], method='highs')
    return res.status == 0
def fams(B, u1, u2, kA, kB, m):
    S, Sp = B[kA], B[kB]; x = int(np.where(Sp - S)[0][0]); Sj = [j for j in range(m) if S[j]]; Tj = [j for j in range(m) if not Sp[j]]
    return dict(G1o=feas(B, u1, u2, kA, kB, Sj, [('ge', j) for j in Tj] + [('le', x)]),
                G1r=feas(B, u1, u2, kA, kB, Sj, [('le', j) for j in Tj]),
                G2o=feas(B, u1, u2, kA, kB, Tj, [('ge', j) for j in Sj] + [('le', x)]),
                G2r=feas(B, u1, u2, kA, kB, Tj, [('le', j) for j in Sj]),
                Mo=feas(B, u1, u2, kA, kB, [], [('ge', j) for j in Tj] + [('le', j) for j in Sj]),
                Mr=feas(B, u1, u2, kA, kB, [], [('le', j) for j in Tj] + [('ge', j) for j in Sj]))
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
            res = fams(B, u1, u2, kA, kB, m); tot['moves'] = tot.get('moves', 0) + 1
            for k2, v in res.items(): tot[k2] = tot.get(k2, 0) + v
    print(m, tot, flush=True)
