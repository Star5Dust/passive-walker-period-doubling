# slab table from logs: every slab whose coverings and D are verified; checks contiguity
import re, glob, json
rows=[]
for line in open('summary.txt'):
    tag=line.split()[0]
    if 'ALL COVERINGS VERIFIED' not in line or 'D VERIFIED' not in line: continue
    log=open(tag+'.log').read()
    m=re.search(r'slopes \[([^,]+), ([^\]]+)\]\s+K=(\d+)',log)
    mar=re.search(r"margins \{'A': ([^,]+), 'U': ([^,]+), 'L': ([^}]+)\}",log)
    rows.append((float(m.group(1)),float(m.group(2)),int(m.group(3)),tag,*[float(x) for x in mar.groups()]))
rows.sort(reverse=True)
gaps=[(rows[i][0],rows[i+1][1]) for i in range(len(rows)-1) if rows[i][0]!=rows[i+1][1]]
print("| 坡度区间 | P^K | 程序标签 | 出口余量 | 上面余量 | 下面余量 |")
print("|---|---|---|---|---|---|")
for r in rows: print("| [%.12f, %.12f] | %d | %s | %.2e | %.2e | %.2e |"%r)
print("\ncovered [%r, %r], %d slabs, gaps %s"%(rows[-1][0],rows[0][1],len(rows),gaps))
