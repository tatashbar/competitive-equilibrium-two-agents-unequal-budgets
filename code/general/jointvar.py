"""Round 35: stronger couplings. Sx: p=q on S+x. Tx: p=q on T (=T'+x). S0: p=q on S and q_x=0. T0: p=q on T' and p_x=0."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto
def feas(B, u1, u2, kA, kB, couple, zeros):
    m = B.shape[1]; nb = len(B); n = 2 * m + 1; Rr = 2 * m; A_ = []; b_ = []
    for off, k in ((0, kA), (m, kB)):
        S = B[k]; T = 1 - S; F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
        r = np.zeros(n); r[off:off + m] = S; r[Rr] = -1; A_.append(r); b_.append(0)
        r = np.zeros(n); r[off:off + m] = T; A_.append(r); b_.append(1)
        for U in F: r = np.zeros(n); r[off:off + m] = -U; r[Rr] = 1; A_.append(r); b_.append(0)
        for W in G: r = np.zeros(n); r[off:off + m] = -W; A_.append(r); b_.append(-1)
    Aeq = []
    for j in couple: r = np.zeros(n); r[j] = 1; r[m + j] = -1; Aeq.append(r)
    for j in zeros: r = np.zeros(n); r[j] = 1; Aeq.append(r)
    res = linprog(np.zeros(n), A_ub=np.array(A_), b_ub=np.array(b_), A_eq=np.array(Aeq) if Aeq else None, b_eq=np.zeros(len(Aeq)) if Aeq else None,
                  bounds=[(0, None)] * (2 * m) + [(0, 1e6)], method='highs')
    return res.status == 0
m = int(sys.argv[1]); N = int(sys.argv[2]); rng = np.random.default_rng(int(sys.argv[3])); tot = {}
for it in range(N):
    if rng.random() < 0.5: v1 = rng.random(m); v2 = rng.random(m)
    else:
        base = rng.random(m) ** 2; v1 = base * np.exp(0.25 * rng.standard_normal(m)); v2 = base * np.exp(0.25 * rng.standard_normal(m))
    mm, v1, v2, B, u1, u2 = setup(v1, v2); po = pareto(u1, u2)
    for kA, kB in zip(po, po[1:]):
        S, Sp = B[kA], B[kB]
        if not (np.all(S <= Sp) and Sp.sum() == S.sum() + 1) or Sp.sum() == m or S.sum() == 0: continue
        x = int(np.where(Sp - S)[0][0]); Sj = [j for j in range(m) if S[j]]; Tpj = [j for j in range(m) if not Sp[j]]
        res = dict(Sx=feas(B, u1, u2, kA, kB, Sj + [x], []), Tx=feas(B, u1, u2, kA, kB, Tpj + [x], []),
                   S0=feas(B, u1, u2, kA, kB, Sj, [m + x]), T0=feas(B, u1, u2, kA, kB, Tpj, [x]))
        tot['moves'] = tot.get('moves', 0) + 1
        for k2, v in res.items(): tot[k2] = tot.get(k2, 0) + v
print(m, tot)
