"""Coverage multiplicity: for each pair, the fewest allocations covering any elementary budget cell with r > 1."""
import numpy as np, pickle, sys
from collections import Counter
m = int(sys.argv[1]); B, sup, lab = pickle.load(open(f'up{m}.pkl', 'rb')); nb = len(B)
(res,) = pickle.load(open(f'tables{m}.pkl', 'rb'))
tabs = []; I1 = np.zeros((nb, len(sup)), int); I2 = np.zeros((nb, len(lab)), int)
for k, u1s, u2s, tab in res:
    tabs.append(np.round(tab, 7)); d1 = {u: i for i, u in enumerate(u1s)}; d2 = {u: i for i, u in enumerate(u2s)}
    I1[k] = [d1[u] for u in sup[:, k]]; I2[k] = [d2[u] for u in lab[:, nb-1-k]]
E = sorted({x for T in tabs for x in T.reshape(-1) if np.isfinite(x) and 1 <= x < 1e5}) + [999999.0]
cells = list(zip(E[:-1], E[1:])); print('cells', [(round(a,3), round(b,3)) for a,b in cells])
C = Counter(); worstcell = Counter()
for i in range(len(sup)):
    lo = np.array([tabs[k][I1[k, i], I2[k], 0] for k in range(nb)]); hi = np.array([tabs[k][I1[k, i], I2[k], 1] for k in range(nb)])
    M = np.array([((lo <= a) & (hi >= b)).sum(0) for a, b in cells])   # cells x pairs
    mn = M.min(0); C.update(mn.tolist())
    am = M.argmin(0)
    for c, mm in zip(am, mn):
        if mm == 1: worstcell[cells[c]] += 1
print(f'm={m}: min coverage multiplicity over r>1 cells:', dict(sorted(C.items())))
print('cells where multiplicity is 1 (first such cell):', {(round(a,3), round(b,3)): v for (a,b), v in worstcell.most_common()})
