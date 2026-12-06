"""One-good case (S' = S + x): verify exactly that a switching price exists with p(x) = 0."""
import numpy as np, pickle, time, math, sys
from fractions import Fraction as Fr
from multiprocessing import Pool
from scipy.optimize import linprog
m = 5; B, _, _ = pickle.load(open('up5.pkl', 'rb')); nb = len(B); Bf = B.astype(float)
U = pickle.load(open('switch_keys5.pkl', 'rb'))
def bits(mask): return [k for k in range(nb) if (int(mask) >> k) & 1]
def job(row):
    F, ka, kb, G = [int(x) for x in row]; I1 = bits(F); I2 = bits(G)
    d = B[kb].astype(int) - B[ka].astype(int)
    if not ((d >= 0).all() and d.sum() == 1): return 'skip', row
    x = int(np.argmax(d)); bnds = [(0, 0) if i == x else (0, None) for i in range(m)] + [(0, None)]
    rows, rhs = [], []
    for k in (ka, kb):
        rows.append(np.r_[Bf[k], -1]); rhs.append(0); rows.append(np.r_[1 - Bf[k], 0]); rhs.append(1)
    for u in I1: rows.append(np.r_[-Bf[u], 1]); rhs.append(0)
    for w in I2: rows.append(np.r_[-Bf[w], 0]); rhs.append(-1)
    rs = linprog(np.r_[np.ones(m), 0], A_ub=np.array(rows), b_ub=np.array(rhs, float), bounds=bnds, method='highs')
    if rs.status: return 'infeasible', row
    for D in (100, 10**4, 10**6):
        q = [Fr(float(x)).limit_denominator(D) for x in rs.x]
        if min(q) < 0 or q[x] != 0: continue
        pb = lambda k: sum(q[i] for i in range(m) if B[k][i]); R = q[m]
        if all(pb(k) <= R and pb(nb - 1 - k) <= 1 for k in (ka, kb)) and all(pb(u) >= R for u in I1) and all(pb(w) >= 1 for w in I2):
            return 'ok', (str(R),)
    return 'ratfail', row
if __name__ == '__main__':
    t0 = time.time()
    with Pool(int(sys.argv[1])) as P: res = P.map(job, U, chunksize=500)
    ok = sum(r[0] == 'ok' for r in res); sk = sum(r[0] == 'skip' for r in res); bad = [r for r in res if r[0] not in ('ok', 'skip')]; print('one-good cases', len(U) - sk)
    rs = sorted({r[1][0] for r in res if r[0] == 'ok'}, key=lambda s: Fr(s))
    print(f'distinct switching problems {len(U)}, verified exactly {ok}, not verified {len(bad)}, {time.time()-t0:.0f}s')
    print('switching budgets r used:', rs[:40], '...' if len(rs) > 40 else '')
    pickle.dump(bad, open('switch_px0_bad5.pkl', 'wb'))
