#!/bin/bash
# usage: compare_runs.sh OLD_OUTDIR NEW_OUTDIR   (each = <D>/<TAG>/ with steps.csv hf.csv levels.csv, and <D>/<TAG>.out one level up)
# bit-identity of the trajectory-relevant outputs: steps.csv without the wall columns (5,6), levels.csv, hf.csv rows at the steps the new run logged, and the COLLAPSE / DM core / PROFILE / CORE CONC / BARYONFRAME lines.
O=$1; N=$2; ok=1
for f in $O/steps.csv $N/steps.csv $O/hf.csv $N/hf.csv $O/levels.csv $N/levels.csv $O.out $N.out; do [ -s $f ] || { echo "MISSING/EMPTY: $f"; ok=0; }; done
[ $ok = 1 ] || { echo "COMPARE: FAIL (a run has no output)"; exit 1; }
for f in $O.out $N.out; do grep -q "DONE:" $f || { echo "NOT FINISHED: $f"; ok=0; }; done
cut -d, -f1-4,7- $O/steps.csv > /tmp/cmp_o_steps.$$; cut -d, -f1-4,7- $N/steps.csv > /tmp/cmp_n_steps.$$; cmp /tmp/cmp_o_steps.$$ /tmp/cmp_n_steps.$$ && echo "steps.csv identical ($(wc -l < $N/steps.csv) rows)" || ok=0
cmp $O/levels.csv $N/levels.csv && echo "levels.csv identical" || ok=0
awk -F, 'NR==FNR{k[$1]=$0; next} ($1 in k){n++; if(k[$1]!=$0){bad++; print "hf mismatch step "$1}} END{print "hf.csv: "n" rows compared, "bad+0" mismatches"}' $O/hf.csv $N/hf.csv
for pat in "COLLAPSE" "DM core" "PROFILE" "CORE CONC" "BARYONFRAME: p_d" "step [0-9]* z=" "REGION"; do
  grep -E "$pat" $O.out 2>/dev/null | sed 's/^\[[0-9:]*\] //; s/ [0-9.]*s\/step//' > /tmp/cmp_o.$$; grep -E "$pat" $N.out | sed 's/^\[[0-9:]*\] //; s/ [0-9.]*s\/step//' > /tmp/cmp_n.$$
  if cmp -s /tmp/cmp_o.$$ /tmp/cmp_n.$$; then echo "'$pat' lines identical ($(wc -l < /tmp/cmp_n.$$))"; else echo "'$pat' lines DIFFER"; diff /tmp/cmp_o.$$ /tmp/cmp_n.$$ | head -4 | cut -c1-200; ok=0; fi
done
rm -f /tmp/cmp_*.$$; [ $ok = 1 ] && echo "COMPARE: PASS" || echo "COMPARE: FAIL"
