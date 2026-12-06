"""Exact certificates for strict CE prices at interval endpoints (used for the claim that only r = 1 can fail)."""
import sys
src = open('certify.py').read().split('t0 = time.time()')[0]; exec(src)
from fractions import Fraction as Fr
ok = fail = 0; t0 = time.time()
for k, u1s, u2s, tab in res:
    for i, U1 in enumerate(u1s):
        for j, U2 in enumerate(u2s):
            lo, hi = tab[i, j]
            if not np.isfinite(lo): continue
            b1, b2 = bits(U1), bits(U2)
            for e in ([lo, hi] if hi < 1e5 else [lo]):
                r = rat(e, 100)
                if r == 0: continue
                x = solve_fixed_r(k, b1, b2, float(r), True)
                if x is None: continue
                Sv = B[k]; Pp = lambda T, p: sum(p[t] for t in range(m) if B[T][t])
                # only endpoints where floating point says strict prices exist
                if min([Pp(T, x) - float(r) for T in b1] + [Pp(T, x) - 1 for T in b2] + [1]) <= 1e-9: continue
                if check(k, b1, b2, r, [rat(v) for v in x], True): ok += 1
                else: fail += 1
print(f'm={m}: strict endpoint prices certified exactly {ok}, failed {fail}, {time.time()-t0:.0f}s')
