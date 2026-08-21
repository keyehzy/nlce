#!/bin/zsh
cd /Users/msousa/Temp/elsnter_series/series
while [ $(ls chi_tri_nb8_v*.pkl 2>/dev/null | wc -l) -lt 6 ]; do sleep 20; done
echo "=== chi done ==="
if [ -f cache/geom_triangular_o9.pkl ]; then
  echo "=== starting order-9 gap, V=0 ==="
  python3 -u run_gap.py 9 0 > log_o9.txt 2>&1
  echo "=== order-9 gap done ==="
fi
echo "=== starting S(q) order 8 ==="
python3 -u run_sq.py 8 > log_sq8.txt 2>&1
echo "=== S(q) done ==="
