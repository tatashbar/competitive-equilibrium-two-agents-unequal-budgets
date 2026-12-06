"""Fast tools: Pareto-optimal allocations, exact LP interval per PO allocation, and the closed-form 'cheap' intervals
from (i) combination pricing p = alpha v1 + beta v2 and (ii) single-agent pricing p = gamma v_i with slack."""
import numpy as np, itertools
from scipy.optimize import linprog
def setup(v1, v2):
    m = len(v1); v1 = v1 / v1.sum(); v2 = v2 / v2.sum()
    B = np.array(list(itertools.product([0, 1], repeat=m)), dtype=float)
    u1 = B @ v1; u2 = B @ v2
    return m, v1, v2, B, u1, u2
def pareto(u1, u2):
    nb = len(u1); a = u1; c = 1 - u2                      # S = agent 1's bundle; agent 2 gets complement, v2(M\S) = 1 - u2(S)
    o = np.argsort(-a, kind='stable'); best = -1; po = []
    for k in o:
        if c[k] > best + 1e-12: po.append(k); best = c[k]
    return sorted(po, key=lambda k: a[k])
def lp_interval(B, u1, u2, k, rmax=1e6):
    m = B.shape[1]; S = B[k]; Sc = 1 - S; nb = len(B)
    comp = nb - 1 - k
    b1 = B[u1 > u1[k] + 1e-12]; b2 = B[u2 > u2[comp] + 1e-12]
    nv = m + 2; R = m; E = m + 1
    A = [np.r_[S, -1, 0], np.r_[Sc, 0, 0]] + [np.r_[-T, 1, 1] for T in b1] + [np.r_[-T, 0, 1] for T in b2]
    b = [0, 1] + [0] * len(b1) + [-1] * len(b2)
    A = np.array(A); b = np.array(b, float); bounds = [(0, None)] * m + [(0, rmax), (None, 1)]
    rs = linprog(np.r_[np.zeros(m + 1), -1], A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if rs.status != 0 or rs.x[E] <= 1e-9: return None
    A[:, E] = 0; out = []
    for sgn in (1, -1):
        rs = linprog(np.r_[np.zeros(m), sgn, 0], A_ub=A, b_ub=b, bounds=bounds[:-1] + [(0, 0)], method='highs')
        out.append(rs.x[R])
    return tuple(out)
def nextabove(vals_sorted, x):
    i = np.searchsorted(vals_sorted, x + 1e-12, side='left')
    return vals_sorted[i] if i < len(vals_sorted) else np.inf
def cheap(u1, u2, po):
    """Intervals of r = b1/b2 certified by closed-form prices, per PO allocation index."""
    nb = len(u1); s1 = np.sort(u1); s2 = np.sort(u2); out = {}
    for k in po:
        a = u1[k]; c = u2[nb - 1 - k]; ivs = []
        if 0 < a < 1:
            lo, hi = sorted([a / (1 - a), (1 - c) / c if c > 0 else np.inf]); ivs.append((lo, hi, 'combo'))
            ivs.append((a / (1 - a), nextabove(s1, a) / (1 - a), 'agent1'))
        if 0 < c < 1:
            ivs.append(((1 - c) / nextabove(s2, c) if np.isfinite(nextabove(s2, c)) else 0, (1 - c) / c, 'agent2'))
        m = int(round(np.log2(nb)))
        if a >= 1 - 1e-12: ivs.append((m, np.inf, 'all1'))
        if c >= 1 - 1e-12: ivs.append((0, 1 / m, 'all2'))
        out[k] = ivs
    return out
def gaps(ivs, tol=1e-9):
    ivs = sorted((lo, hi) for lo, hi in ivs); cur = 0.0; g = []
    for lo, hi in ivs:
        if lo > cur + tol: g.append((cur, lo))
        cur = max(cur, hi)
    if cur < 1e5: g.append((cur, np.inf))
    return g
