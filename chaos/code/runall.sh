#!/bin/bash
# v2 rerun of all 93 slabs (hex transfer protocol, split certificates, per-box D records)
cd /home/user/chaos/v2
while read lab g0 rg sm sg; do
  t=V2_$lab
  if grep -q "^RESULT" runs/${t}_D.out 2>/dev/null; then continue; fi
  python3 hs7.py des/$lab.json $g0 $rg $sm $sg runs/$t > runs/$t.out 2>&1
  python3 dcheck.py runs/$t.pkl runs/$t > runs/${t}_D.out 2>&1
  echo "$(date -u +%H:%M) $lab $(tail -1 runs/$t.log | cut -c1-40) | $(tail -1 runs/${t}_D.out)" >> runs/progress.txt
done < jobs.txt
echo ALLDONE >> runs/progress.txt
