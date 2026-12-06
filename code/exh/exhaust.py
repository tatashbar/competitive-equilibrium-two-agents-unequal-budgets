"""Exhaustive check, m goods, two agents with strict additive valuations.
Agent 1 ranges over sorted additive orders (WLOG by relabeling goods), agent 2 over all labeled additive orders.
The CE budget interval of allocation S depends only on (upper set of S for agent 1, upper set of M\\S for agent 2)."""
import numpy as np, pickle, sys, time, itertools
from multiprocessing import Pool
from scipy.optimize import linprog
m = int(sys.argv[1]); B, sup, lab = pickle.load(open(f'up{m}.pkl', 'rb')); nb = len(B)
def bits(mask): return [k for k in range(nb) if (mask >> k) & 1]
def interval(S, U1, U2):
    Sv = B[S].astype(float); Sc = 1 - Sv
    nv = m + 2; R = m; E = m + 1; A = []; b = []
    r_ = np.zeros(nv); r_[:m] = Sv; r_[R] = -1; A.append(r_); b.append(0)
    r_ = np.zeros(nv); r_[:m] = Sc; A.append(r_); b.append(1)
    for T in bits(U1):
        r_ = np.zeros(nv); r_[:m] = -B[T]; r_[R] = 1; r_[E] = 1; A.append(r_); b.append(0)
    for T in bits(U2):
        r_ = np.zeros(nv); r_[:m] = -B[T]; r_[E] = 1; A.append(r_); b.append(-1)
    A = np.array(A); b = np.array(b, float)
    bounds = [(0, None)]*m + [(0, 1e6), (None, 1)]
    c = np.zeros(nv); c[E] = -1
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if res.status != 0 or res.x[E] <= 1e-9: return (np.inf, -np.inf)
    A[:, E] = 0; out = []
    for sgn in (1, -1):
        c = np.zeros(nv); c[R] = sgn
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds[:-1] + [(0, 0)], method='highs')
        out.append(res.x[R])
    return tuple(out)
def job(k):
    u1s = sorted(set(sup[:, k])); u2s = sorted(set(lab[:, nb-1-k]))
    return k, u1s, u2s, np.array([[interval(k, a, c) for c in u2s] for a in u1s])
if __name__ == '__main__':
    t0 = time.time()
    with Pool(int(sys.argv[2])) as P: res = P.map(job, range(nb))
    print('LPs done', time.time() - t0, flush=True)
    N1, N2 = len(sup), len(lab)
    I1 = np.zeros((nb, N1), int); I2 = np.zeros((nb, N2), int); tabs = []
    for k, u1s, u2s, tab in res:
        d1 = {u: i for i, u in enumerate(u1s)}; d2 = {u: i for i, u in enumerate(u2s)}
        I1[k] = [d1[u] for u in sup[:, k]]; I2[k] = [d2[u] for u in lab[:, nb-1-k]]; tabs.append(tab)
    pickle.dump((res,), open(f'tables{m}.pkl', 'wb'))
    tol = 1e-7; bad = []; mins = []; ends = set()
    for _, _, _, tab in res:
        for v in tab.reshape(-1, 2):
            if np.isfinite(v[0]) and v[1] >= v[0]: ends.add(round(v[0], 6)); ends.add(round(min(v[1], 1e6), 6))
    for i in range(N1):
        lo = np.array([tabs[k][I1[k, i], I2[k], 0] for k in range(nb)])
        hi = np.array([tabs[k][I1[k, i], I2[k], 1] for k in range(nb)])
        o = np.argsort(lo, axis=0); lo = np.take_along_axis(lo, o, 0); hi = np.take_along_axis(hi, o, 0)
        cm = np.maximum.accumulate(hi, axis=0)
        gap = (lo[1:] > cm[:-1] + tol) & np.isfinite(lo[1:])
        g = gap.any(0) | (lo[0] > tol) | (cm[-1] < 1e5)
        # minimal overlap at hand-offs (for reporting how tight coverage is)
        for j in np.nonzero(g)[0]: bad.append((i, int(j)))
    print('pairs', N1 * N2, 'with a budget gap', len(bad), 'time', time.time() - t0)
    print('distinct interval endpoints', len(ends), sorted(ends)[:60])
    pickle.dump(bad, open(f'bad{m}.pkl', 'wb'))
