"""Adversarial local search: push the budget-interval chain toward a gap.
F(v1,v2) = min over finite right endpoints x of the best margin any other allocation's interval gives at x.
F<0 means an open interval of budget ratios with no CE."""
import numpy as np, sys, time, json
from ce import bundles, interval
m, iters, seed, tlim = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
rng = np.random.default_rng(seed); B = bundles(m)
def ivs(v1, v2):
    out = []
    for S in B:
        iv = interval(v1, v2, S, B)
        if iv: out.append(iv)
    return out
def F(v1, v2):
    I = ivs(v1, v2)
    if not I: return -1e9, I
    best = np.inf
    xs = sorted(set(round(h, 9) for lo, h in I if h < 1e5))
    lo_min = min(lo for lo, h in I)
    if lo_min > 1e-6: return -lo_min, I
    for x in xs:
        s = max(min(x - lo, h - x) for lo, h in I if not (abs(h - x) < 1e-9))  if any(abs(h-x) >= 1e-9 for lo,h in I) else -1
        best = min(best, s)
    return best, I
t0 = time.time(); restarts = 0; bestever = np.inf
while time.time() - t0 < tlim:
    restarts += 1
    v1 = np.exp(rng.normal(0, 1, m)); v2 = np.exp(rng.normal(0, 1, m))
    f, I = F(v1, v2); T = 0.05
    for it in range(iters):
        sd = rng.choice([0.05, 0.2, 0.6])
        w1, w2 = v1.copy(), v2.copy()
        if rng.random() < .5: w1 *= np.exp(rng.normal(0, sd, m))
        else: w2 *= np.exp(rng.normal(0, sd, m))
        g, J = F(w1, w2)
        if g <= f or rng.random() < np.exp(-(g - f) / T):
            v1, v2, f, I = w1, w2, g, J
        T *= 0.97
        if f < -1e-6:
            print('GAP', json.dumps({'v1': list(v1), 'v2': list(v2), 'F': f, 'ivs': sorted(I)}), flush=True); break
    bestever = min(bestever, f)
    print(f'restart {restarts} final F={f:.4g} best={bestever:.4g} t={time.time()-t0:.0f}', flush=True)
