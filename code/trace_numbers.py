"""Trace the numbers quoted in the paper to the saved logs. Usage: python trace_numbers.py <logs folder>"""
import sys, os, re, glob, ast

L = sys.argv[1]


def read(name):
    return open(os.path.join(L, name), encoding='utf-8', errors='replace').read()


def dicts(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(L, pattern))):
        t = open(f, encoding='utf-8', errors='replace').read()
        for mm in re.finditer(r"\{[^{}]*\}", t):
            try:
                d = ast.literal_eval(mm.group(0))
            except Exception:
                continue
            if isinstance(d, dict):
                out.setdefault(os.path.basename(f), []).append(d)
    return out


def total(pattern, key):
    s = 0
    for f, ds in dicts(pattern).items():
        for d in ds:
            if key in d and isinstance(d[key], int):
                s += d[key]
    return s


print('exact cover: markets  exact*', total('general/exact[0-9]*.txt', 'markets'),
      ' exactB*', total('general/exactB*.txt', 'markets'), ' exactC*', total('general/exactC*.txt', 'markets'))
print('exact cover: failures', total('general/exact*.txt', 'failures'))
for f, ds in dicts('general/exact*.txt').items():
    print('   ', f, ds)
print('exact switching: pairs', total('general/exsw*.txt', 'pairs'), ' exact_ok', total('general/exsw*.txt', 'exact_ok'),
      ' lp_infeasible', total('general/exsw*.txt', 'lp_infeasible'), ' rational_fail', total('general/exsw*.txt', 'rational_fail'))
for f, ds in dicts('general/exsw*.txt').items():
    print('   ', f, ds)
tot = 0
for f in sorted(glob.glob(os.path.join(L, 'general/advwin*.txt'))):
    t = open(f, encoding='utf-8', errors='replace').read()
    mm = re.search(r"markets tested (\d+), smallest margin ([-0-9.]+)", t)
    print('   ', os.path.basename(f), mm.group(0) if mm else 'NO MATCH')
    if mm:
        tot += int(mm.group(1))
print('annealing on window width: markets', tot)
for pat in ['general/sq*.txt', 'general/squeeze*.txt', 'general/tri_*.txt', 'general/movehunt_*.txt', 'general/span4_*.txt',
            'general/hunt*.txt', 'general/xfreehunt_*.txt', 'general/counting*.txt']:
    for f in sorted(glob.glob(os.path.join(L, pat))):
        t = open(f, encoding='utf-8', errors='replace').read().strip().splitlines()
        print('   ', os.path.basename(f), '|', t[-1][:200] if t else '')
print('joint / jointfam / boundary:')
for pat in ['general/joint*.txt', 'general/jf_*.txt', 'general/bt_*.txt']:
    for f, ds in dicts(pat).items():
        print('   ', f, ds)
print('jf moves total', total('general/jf_*.txt', 'moves'), ' bt pairs total', total('general/bt_*.txt', 'pairs'),
      ' joint pairs total', total('general/joint*.txt', 'pairs'))
n = 0
for f in sorted(glob.glob(os.path.join(L, 'general/dhunt_*.txt'))):
    t = open(f, encoding='utf-8', errors='replace').read()
    k = len(re.findall(r"^DFAIL", t, flags=re.M))
    print('   ', os.path.basename(f), 'DFAIL lines', k, '|', t.strip().splitlines()[-1][:120])
    n += k
print('dhunt DFAIL lines total', n)
for pat in ['general/gh_*.txt', 'general/gh2_*.txt', 'general/gh3_*.txt']:
    for f in sorted(glob.glob(os.path.join(L, pat))):
        t = open(f, encoding='utf-8', errors='replace').read().strip().splitlines()
        print('   ', os.path.basename(f), '|', t[-1][:160] if t else '')
for pat in ['exh/*.txt', 'top/*.txt']:
    for f in sorted(glob.glob(os.path.join(L, pat))):
        t = open(f, encoding='utf-8', errors='replace').read().strip().splitlines()
        print('   ', os.path.basename(f), '|', t[-1][:200] if t else '')
