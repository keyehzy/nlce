#!/bin/zsh
cd /Users/msousa/Temp/elsnter_series/series
while [ $(ls chi_tri_nb8_v*.pkl 2>/dev/null | wc -l) -lt 6 ]; do sleep 20; done
echo "=== chi done, starting S(q) order 8 ==="
python3 -u run_sq.py 8 > log_sq8.txt 2>&1
echo "=== S(q) done ==="
