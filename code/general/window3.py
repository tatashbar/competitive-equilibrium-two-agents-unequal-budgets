"""Uncovered part of each window (closed-form rules fail): extract LP prices for A or B at a middle r and print structure."""
import numpy as np, sys
from scipy.optimize import linprog
from po import *
from window import windows
def prices_at(B, u1, u2, k, r):
    m = B.shape[1]; S = B[k]; Sc = 1 - S; nb = len(B); comp = nb - 1 - k
    b1 = B[u1 > u1[k] + 1e-12]; b2 = B[u2 > u2[comp] + 1e-12]
    # vars p (m), eps; budgets r (agent1), 1 (agent2)
    A = [np.r_[S, 0], np.r_[Sc, 0]] + [np.r_[-T, 1] for T in b1] + [np.r_[-T, 1] for T in b2]
    b = [r, 1] + [-r] * len(b1) + [-1] * len(b2)
    rs = linprog(np.r_[np.zeros(m), -1], A_ub=np.array(A), b_ub=np.array(b, float), bounds=[(0, None)] * m + [(None, 1)], method='highs')
    if rs.status != 0 or rs.x[-1] <= 1e-9: return None
    return rs.x[:m], rs.x[-1]
if __name__ == '__main__':
    m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); shown = 0
    for n in range(N):
        sd = rng.choice([0.6, 1.2, 2.0])
        _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
        po = pareto(u1, u2); nb = len(B)
        for lo, hi, ka, kb in windows(u1, u2, po):
            a, c = u1[ka], u2[nb-1-ka]; a2, c2 = u1[kb], u2[nb-1-kb]
            Ahi = (1 - c2) / c; Blo = a2 / (1 - a)
            L, H = max(lo, Ahi), min(hi, Blo)
            if L >= H - 1e-9: continue
            r = np.sqrt(L * H)
            for name, k in (('A', ka), ('B', kb)):
                res = prices_at(B, u1, u2, k, r)
                if res is None: continue
                p, eps = res; S = B[k].astype(int)
                print(f'--- window ({lo:.4f},{hi:.4f}) uncovered ({L:.4f},{H:.4f}) r={r:.4f}  {name} works, a={u1[k]:.4f} c={u2[nb-1-k]:.4f}')
                o = np.argsort(-v1 / v2)
                for i in o: print(f'   item{i} owner={"1" if S[i] else "2"} v1={v1[i]:.4f} v2={v2[i]:.4f} p={p[i]:.4f}  p/v1*?={p[i]/v1[i]:.3f} p/v2={p[i]/v2[i]:.3f}')
                print(f'   p(S)={p@S:.4f} (r={r:.4f}) p(T)={p@(1-S):.4f}')
                break
            shown += 1
            if shown >= 6: sys.exit()
