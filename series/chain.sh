#!/bin/zsh
cd /Users/msousa/Temp/elsnter_series/series
while [ $(ls res_tri_o8_v*.pkl 2>/dev/null | wc -l) -lt 6 ]; do sleep 15; done
echo "=== gap order 8 sweep complete, starting chi nb=8 ==="
python3 -u run_chi.py 8 > log_chi8.txt 2>&1
echo "=== chi nb=8 complete ==="
