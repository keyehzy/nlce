#!/bin/zsh
cd /Users/msousa/Temp/elsnter_series/series
while [ $(ls chi_tri_nb8_v*.pkl 2>/dev/null | wc -l) -lt 6 ]; do sleep 20; done
echo "=== chi done, starting m0 (neutral gap) ==="
python3 -u run_m0.py 8 > log_m0.txt 2>&1
echo "=== m0 done, starting order-9 gap V=0 ==="
python3 -u run_gap.py 9 0 > log_o9.txt 2>&1
echo "=== order-9 done, starting S(q) ==="
python3 -u run_sq.py 8 > log_sq8.txt 2>&1
echo "=== all done ==="
