import sys
src = open('certify.py').read().split('t0 = time.time()')[0]; exec(src)
n = 0
for k, u1s, u2s, tab in res:
    for i, U1 in enumerate(u1s):
        for j, U2 in enumerate(u2s):
            lo, hi = tab[i, j]
            if not np.isfinite(lo) or hi > 1e5: continue
            b1, b2 = bits(U1), bits(U2); r = rat(hi, 100)
            x = solve_fixed_r(k, b1, b2, float(r), True)
            print(k, float(r), x, [sum(x[t] for t in range(m) if B[T][t]) - float(r) for T in b1][:4]); n += 1
            if n > 4: sys.exit()
