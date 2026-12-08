import pickle, json, re, numpy as np, hashlib
L2=['M0.018899_0_0','M0.018922_0_1','M0.018922_0_0','M0.018945_0_0','M0.018968_0_1','M0.018968_0_0','N5b_1','N5b_0','N5a_0']
L1=['T4_%d'%k for k in range(1217,1301)]
rows=[]
for lab in L2+L1:
    R=pickle.load(open('/home/user/chaos/hs7/%s.pkl'%lab,'rb')); d=dict(R['des'])
    if 'gfit' in d:
        path=d.pop('gfit'); a=np.load(path)
        d['gfit_p']=[float(x) for x in a]; d['gfit_source']=path; d['gfit_sha256']=hashlib.sha256(open(path,'rb').read()).hexdigest()
    json.dump(d,open('des/%s.json'%lab,'w'))
    h=open('/home/user/chaos/hs7/%s.log'%lab).readline()
    sm,sg=re.search(r'smax=(\S+) smaxg=(\S+)',h).groups()
    glo,ghi=R['glo'],R['ghi']; g0=(glo+ghi)/2; rg=(ghi-glo)/2
    assert g0-rg==glo and g0+rg==ghi
    rows.append('%s %r %r %s %s'%(lab,g0,rg,sm,sg))
open('jobs.txt','w').write('\n'.join(rows)+'\n')
print(len(rows)); print(rows[0]); print(rows[-1])
