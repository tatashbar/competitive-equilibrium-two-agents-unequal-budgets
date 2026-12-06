#!/usr/bin/env bash
# Reproduce every exact check cited in the paper. Run from code/: bash run_checks.sh
# Output goes to ../outputs/checks/. Needs python3 with numpy and scipy.
set -e
cd "$(dirname "$0")/general"
O=../../outputs/checks; mkdir -p $O
python3 exact_lemmas.py            > $O/exact_lemmas.txt
python3 move_exact.py              > $O/move_exact.txt
python3 counting_exact.py          > $O/counting_exact.txt
for m in 4 5 6; do python3 caseI_exact.py $m 2000 $m; done > $O/caseI_exact.txt
for m in 4 5 6 7; do python3 gamma_both_exact.py $m 300 $m; done > $O/gamma_both_exact.txt
for m in 4 5 6 7; do python3 mirror_exact.py $m 300 $m; done > $O/mirror_exact.txt
python3 cert9.py cand9_1477.pkl    > $O/cert9.txt
python3 overlap9.py cand9_1477.pkl 1 > $O/overlap9.txt
python3 overlap9.py cand9_1477.pkl 1/2 >> $O/overlap9.txt
python3 famfail_exact.py           > $O/famfail_exact.txt
python3 packfail_exact.py          > $O/packfail_exact.txt
python3 xfree_refute_exact.py      > $O/xfree_refute_exact.txt
python3 xfree9_exact.py            > $O/xfree9_exact.txt
python3 dfail_exact.py             > $O/dfail_exact.txt
echo "general checks done"
# Five goods (Theorem 18): slow steps are orders.py and exhaust.py; the .pkl tables are included,
# so certify.py, sweep.py and switch_solve.py can be rerun directly.
cd ../exh
python3 sweep.py 5        > $O/sweep5.txt 2>&1 
python3 switch_solve.py 4 > $O/switch_solve5.txt
echo "five-good checks done"
