import re, json, math
rows=[]
for line in open('summary.txt'):
    tag=line.split()[0]
    if not (tag.startswith('N5') or tag.startswith('M')): continue
    if 'ALL COVERINGS VERIFIED' not in line or 'D VERIFIED' not in line: continue
    log=open(tag+'.log').read()
    m=re.search(r'slopes \[([^,]+), ([^\]]+)\]\s+K=(\d+)',log)
    ns=len(set(re.findall(r'exit edges of set (\d+)',log)))
    mar=re.search(r"margins \{'A': ([^,]+), 'U': ([^,]+), 'L': ([^}]+)\}",log)
    rows.append((float(m.group(1)),float(m.group(2)),int(m.group(3)),ns,tag,*[float(x) for x in mar.groups()]))
rows.sort(reverse=True)
gaps=[(rows[i][0],rows[i+1][1]) for i in range(len(rows)-1) if rows[i][0]!=rows[i+1][1]]
print("| 坡度区间 | P^K | 集数 N | 熵下界 log N/K | 标签 | 出口余量 | 上面余量 | 下面余量 |")
print("|---|---|---|---|---|---|---|---|")
for r in rows: print("| [%.12f, %.12f] | %d | %d | %.4f | %s | %.2e | %.2e | %.2e |"%(r[0],r[1],r[2],r[3],math.log(r[3])/r[2],*r[4:]))
print("\ncovered [%r, %r], %d slabs, gaps %s, min entropy %.4f"%(rows[-1][0],rows[0][1],len(rows),gaps,min(math.log(r[3])/r[2] for r in rows)))
