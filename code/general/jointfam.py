"""Round 35: two-price joint system for a one-good move A=(S,T), B=(S+x,T-x).
Variables p (A's prices), q (B's prices), R = agent-1 budget (agent-2 budget 1). Test coupling families:
 full: no coupling;  G1: p=q on S;  G2: p=q on T';  G1|G2."""
import numpy as np, sys, itertools
from scipy.optimize import linprog
from po import setup, pareto
def rows_for(B, u1, u2, k):
    m = B.shape[1]; S = B[k]; nb = len(B); comp = nb - 1 - k
    F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[comp] + 1e-12]
    return S, 1 - S, F, G
def joint(B, u1, u2, kA, kB, couple):
    m = B.shape[1]; n = 2 * m + 1; Rr = 2 * m
    A_ = []; b_ = []
    for off, k in ((0, kA), (m, kB)):
        S, T, F, G = rows_for(B, u1, u2, k)
        r = np.zeros(n); r[off:off + m] = S; r[Rr] = -1; A_.append(r); b_.append(0)
        r = np.zeros(n); r[off:off + m] = T; A_.append(r); b_.append(1)
        for U in F: r = np.zeros(n); r[off:off + m] = -U; r[Rr] = 1; A_.append(r); b_.append(0)
        for W in G: r = np.zeros(n); r[off:off + m] = -W; A_.append(r); b_.append(-1)
    Aeq = []; beq = []
    for j in couple: r = np.zeros(n); r[j] = 1; r[m + j] = -1; Aeq.append(r); beq.append(0)
    res = linprog(np.zeros(n), A_ub=np.array(A_), b_ub=np.array(b_), A_eq=np.array(Aeq) if Aeq else None, b_eq=beq if Aeq else None,
                  bounds=[(0, None)] * (2 * m) + [(0, 1e6)], method='highs')
    return res.status == 0
if __name__ == '__main__':
    m = int(sys.argv[1]); N = int(sys.argv[2]); rng = np.random.default_rng(int(sys.argv[3]))
    tot = dict(moves=0, full=0, G1=0, G2=0, G12=0)
    for it in range(N):
        if rng.random() < 0.5: v1 = rng.random(m); v2 = rng.random(m)
        else:
            base = rng.random(m) ** 2; v1 = base * np.exp(0.25 * rng.standard_normal(m)); v2 = base * np.exp(0.25 * rng.standard_normal(m))
        mm, v1, v2, B, u1, u2 = setup(v1, v2); po = pareto(u1, u2)
        for kA, kB in zip(po, po[1:]):
            S, Sp = B[kA], B[kB]
            if not (np.all(S <= Sp) and Sp.sum() == S.sum() + 1) or Sp.sum() == m or S.sum() == 0: continue
            x = int(np.where(Sp - S)[0][0]); Sj = [j for j in range(m) if S[j]]; Tpj = [j for j in range(m) if not Sp[j]]
            tot['moves'] += 1
            f = joint(B, u1, u2, kA, kB, []); g1 = joint(B, u1, u2, kA, kB, Sj); g2 = joint(B, u1, u2, kA, kB, Tpj)
            tot['full'] += f; tot['G1'] += g1; tot['G2'] += g2; tot['G12'] += (g1 or g2)
            if not (g1 or g2): print('MISS', it, Sj, x, list(np.round(v1, 4)), list(np.round(v2, 4)), flush=True)
    print(m, tot, flush=True)
