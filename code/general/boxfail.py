"""Reproduce lemmaE_box failures and embed them in a real market with good x = (xi1, xi2).
Check: are S and S+x consecutive Pareto splits? Does the full switching LP (p(x) free) work?"""
import numpy as np, itertools, sys
from scipy.optimize import linprog
n, N, seed = 8, 1500, 58; FF = float(sys.argv[1]); rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
def lp(rows, m):
    return linprog(np.zeros(m), A_ub=rows, b_ub=np.zeros(len(rows)), A_eq=np.ones((1, m)), b_eq=[1], bounds=[(0, None)] * m, method='highs').status == 0
B9 = np.array(list(itertools.product([0, 1], repeat=n + 1)), dtype=float)
for it in range(N):
    w1 = rng.random(n); w2 = rng.random(n); W1 = B @ w1; W2 = B @ w2
    po = [k for k in range(len(B)) if not ((W1 > W1[k]) & (W2 < W2[k])).any()]
    k = rng.choice(po); S = B[k]
    a1 = W1[k] - W1[W2 < W2[k]]; a2 = W2[W1 > W1[k]] - W2[k]
    m1 = a1.min() if len(a1) else W1[k] + 1; m2 = a2.min() if len(a2) else 1 + W2.max()
    f = FF; xi1, xi2 = f * m1, f * m2
    Up = W1 > W1[k] - xi1; Dn = W2 < W2[k] + xi2
    if lp(np.vstack([-(B[Up] - S), (B[Dn] - S)]), n): continue
    # embed: goods 0..n-1 plus x = n
    v1 = np.r_[w1, xi1]; v2 = np.r_[w2, xi2]; V1 = B9 @ v1; V2 = B9 @ v2
    Sx = np.r_[S, 0]; Spx = np.r_[S, 1]
    i_S = int(np.where((B9 == Sx).all(1))[0][0]); i_Sp = int(np.where((B9 == Spx).all(1))[0][0])
    # Pareto in agent-1-value vs agent-2-value-of-own (agent 2 gets complement): use (V1, V2) of agent-1 bundle, agent 2 wants low V2
    pareto = [j for j in range(len(B9)) if not (((V1 >= V1[j]) & (V2 <= V2[j])) & ((V1 > V1[j]) | (V2 < V2[j]))).any()]
    pareto.sort(key=lambda j: V1[j]); pos = {j: t for t, j in enumerate(pareto)}
    cons = i_S in pos and i_Sp in pos and pos[i_Sp] == pos[i_S] + 1
    T = 1 - Sx; tot2 = v2.sum()
    F = V1 > V1[i_S]; G = (tot2 - V2) > (tot2 - V2[i_Sp])   # G as complements: W = M\U with v2(W) > c'
    rowsF = -(B9[F] - Spx); rowsG = -((1 - B9[G]) - T)
    full = lp(np.vstack([rowsF, rowsG, -(Spx - Sx)[None]]), n + 1)
    print('fail', it, 'consecutive' if cons else 'NOT consecutive', 'full LP', 'ok' if full else 'FAIL', 'S', S.astype(int).tolist())
