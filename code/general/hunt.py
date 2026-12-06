"""Counterexample hunt: steer valuations toward instances where simple prices leave the widest uncovered budget range,
then check that range with the exact LP over all Pareto-optimal allocations."""
import numpy as np, sys, time, json
from po import *
from combslack import cs_intervals
m, seed, tlim = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); rng = np.random.default_rng(seed)
alphas = np.linspace(0, 1, 101)
def cheap_gap(v1, v2):
    _, a, b, B, u1, u2 = setup(v1, v2); po = pareto(u1, u2)
    iv = [(x, y) for x, y, _, _ in cs_intervals(B, u1, u2, po, alphas)]
    for k in po:
        iv += [(lo, hi) for lo, hi, _ in cheap(u1, u2, [k])[k] if hi > lo]
    g = [x for x in gaps(iv) if x[1] - x[0] > 1e-9]
    w = max([np.log(x[1] / max(x[0], 1e-9)) for x in g], default=0.0)
    return w, g, (B, u1, u2, po)
def lp_check(data):
    B, u1, u2, po = data
    ivs = [lp_interval(B, u1, u2, k) for k in po]
    return [x for x in gaps([x for x in ivs if x]) if x[1] - x[0] > 1e-7]
t0 = time.time(); restarts = 0; checks = 0; best = 0
while time.time() - t0 < tlim:
    restarts += 1
    v1 = np.exp(rng.normal(0, rng.choice([0.5, 1.2, 2.5]), m)); v2 = np.exp(rng.normal(0, rng.choice([0.5, 1.2, 2.5]), m))
    f, g, d = cheap_gap(v1, v2)
    for it in range(150):
        w1, w2 = v1.copy(), v2.copy(); sd = rng.choice([0.03, 0.15, 0.5])
        if rng.random() < .5: w1 *= np.exp(rng.normal(0, sd, m))
        else: w2 *= np.exp(rng.normal(0, sd, m))
        h, gg, dd = cheap_gap(w1, w2)
        if h >= f: v1, v2, f, g, d = w1, w2, h, gg, dd
    if f > 0:
        checks += 1; L = lp_check(d)
        if L:
            print('LPGAP', json.dumps({'v1': list(v1), 'v2': list(v2), 'lpgaps': L, 'cheapgaps': g}), flush=True)
    best = max(best, f)
    if restarts % 10 == 0: print(f'restarts {restarts} lpchecks {checks} best cheap log-gap {best:.3f} t={time.time()-t0:.0f}', flush=True)
print(f'done m={m}: restarts {restarts}, lp checks {checks}, best cheap log-gap {best:.3f}', flush=True)
