# table of P^4 slabs from summary4.txt
import re
rows=[]
for l in open('summary4.txt'):
    m=re.match(r"(T4_\d+) slab \[([\d.e-]+), ([\d.e-]+)\] des=(\S+) (.*?) \| (.*?) \| margins \{'A': ([\d.e-]+), 'U': ([\d.e-]+), 'L': ([\d.e-]+)\}",l)
    if not m: print("UNPARSED",l[:80]); continue
    ok="ALL COVERINGS VERIFIED" in m.group(5) and "RESULT D VERIFIED" in m.group(6)
    rows.append((float(m.group(2)),m.group(2),m.group(3),m.group(1),m.group(4),ok,float(m.group(7)),float(m.group(8)),float(m.group(9))))
rows.sort()
out=["| 片 | γ 下端 | γ 上端 | 设计 | 覆盖+定义域 | 出口余量 | 上面余量 | 下面余量 |","|---|---|---|---|---|---|---|---|"]
for r in rows: out.append("| %s | %s | %s | %s | %s | %.2e | %.2e | %.2e |"%(r[3],r[1],r[2],r[4],"通过" if r[5] else "未通过",r[6],r[7],r[8]))
gap=[(rows[i][2],rows[i+1][1]) for i in range(len(rows)-1) if rows[i][2]!=rows[i+1][1]]
out.append(""); out.append("共 %d 片，全部通过：%s；片间缝隙：%s；区间 [%s, %s]；最小余量：出口 %.2e，上面 %.2e，下面 %.2e"%(len(rows),all(r[5] for r in rows),gap or "无",rows[0][1],rows[-1][2],min(r[6] for r in rows),min(r[7] for r in rows),min(r[8] for r in rows)))
open('slabs_table_p4.md','w').write("\n".join(out)+"\n"); print(out[-1])
