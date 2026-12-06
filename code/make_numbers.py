"""Reads the saved outputs of the second run (outputs/second_run/extra) and writes the numbers quoted in the paper.
Usage: python make_numbers.py <extra folder> <numbers.json to write> <five-good sample size of independent_checks>"""
import ast
import glob
import json
import os
import re
import sys

X, out, sample5 = sys.argv[1], sys.argv[2], sys.argv[3]


def last_dict(name):
    t = open(os.path.join(X, name), encoding="utf-8", errors="replace").read()
    t = re.sub(r"np\.int64\((\d+)\)", r"\1", t)
    ds = re.findall(r"\{[^{}]*\}", t)
    return ast.literal_eval(ds[-1]), t


num = {"SAMPLE5": sample5}

# packing: share of interval ends given exactly by integral packings
shares = []
for f in ("packing5.txt", "packing6.txt"):
    d, _ = last_dict(f)
    shares += [100 * d["hi matches packing"] / d["splits"], 100 * d["lo matches packing"] / d["splits"]]
    print(f, d)
num["PACK_LO"], num["PACK_HI"] = str(int(min(shares))), str(int(max(shares)) + 1)
print("packing shares", [round(s, 1) for s in shares])

# decoupled bounds
for m in (5, 6):
    d, _ = last_dict(f"c1_{m}.txt")
    r1, r2 = 100 * d["C1 fails"] / d["pairs"], 100 * d["C2 fails"] / d["pairs"]
    print(f"c1 m={m}", d, round(r1, 3), round(r2, 3))
    num[f"C1_{m}"] = f"{(r1 + r2) / 2:.1f}" if (r1 + r2) / 2 >= 0.1 else f"{(r1 + r2) / 2:.2f}"

# parity
cnt = {}
zero_at_one = True
for m in (4, 5, 6, 7):
    d, t = last_dict(f"parity{m}.txt")
    for k, v in d.items():
        cnt[k] = cnt.get(k, 0) + v
    for z in re.findall(r"^ZERO \d+ ([0-9.e+-]+)", t, flags=re.M):
        zero_at_one = zero_at_one and abs(float(z) - 1) < 1e-6
    print(f"parity m={m}", dict(sorted(d.items())))
assert zero_at_one, "a zero count away from ratio one"
pos = {k: v for k, v in cnt.items() if k > 0}
num["PAR_MIN"], num["PAR_MAX"] = str(min(pos)), str(max(pos))
num["PAR_EVEN"] = str(round(100 * sum(v for k, v in pos.items() if k % 2 == 0) / sum(pos.values())))
print("parity: zero counts", cnt.get(0, 0), "(all at ratio one); even share among the rest", num["PAR_EVEN"])

# forms of the shared part
worst = 0.0
for m in (5, 6, 7):
    d, _ = last_dict(f"yform{m}.txt")
    fails = {k: round(100 * (d["moves"] - v) / d["moves"], 2) for k, v in d.items() if k != "moves"}
    print(f"yform m={m}", d, fails)
    worst = max(worst, max(fails.values()))
num["YF_MAX"] = f"{worst:.1f}"

# adversarial boundary pairs
pairs = 0
for f in sorted(glob.glob(os.path.join(X, "overlap_adv*.txt"))):
    d, t = last_dict(os.path.basename(f))
    assert "NO OVERLAP" not in d and "empty interval" not in d and "no overlap" not in t, f
    pairs += d["pairs"]
    print(os.path.basename(f), d)
num["ADV_PAIRS"] = f"{pairs:,}"

# touches
n = 0
for m in (4, 5, 6):
    d, _ = last_dict(f"touch{m}.txt")
    assert set(d) <= {"1/2"}, d
    n += sum(d.values())
    print(f"touch m={m}", d)
num["TOUCH_N"] = str(n)

json.dump(num, open(out, "w", encoding="utf-8"), indent=1)
print(num)
