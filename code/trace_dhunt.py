"""Count the shortcut-5 failures in the saved hunt logs and check that the overlap held in each.
Usage: python trace_dhunt.py <logs/general folder>"""
import sys, os, re, glob

L = sys.argv[1]
tot = 0
allok = True
for f in sorted(glob.glob(os.path.join(L, 'dhunt_*.txt'))):
    t = open(f, encoding='utf-8', errors='replace').read()
    rows = re.findall(r"^DFAIL \(np\.float64\(([-0-9.e]+)\), \(\[([0-9, ]*)\], (\d+), np\.float64\(([-0-9.e]+)\), np\.float64\(([-0-9.e]+)\)\)\)",
                      t, flags=re.M)
    n = len(re.findall(r"^DFAIL", t, flags=re.M))
    ok = sum(1 for r in rows if float(r[3]) >= float(r[4]) - 1e-9)
    margins = [float(r[3]) - float(r[4]) for r in rows]
    print(os.path.basename(f), 'DFAIL lines', n, ' parsed', len(rows), ' with hi_A >= lo_B', ok,
          ' smallest hi_A - lo_B', min(margins) if margins else None,
          ' distinct (S, x)', len({(r[1], r[2]) for r in rows}))
    tot += n
    allok = allok and ok == n
print('total DFAIL lines', tot, ' overlap held in all:', allok)
