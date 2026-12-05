from flint import arb, ctx
import pw2, crit
crit.setprec(160, 24, 16)
for name,x0 in [('long',[0.200310900544287,-0.199832473004977,3.8824637528]),('short',[0.193937369810184,-0.203866927442010,3.14])]:
    z=[arb(x0[0]),arb(x0[1]),arb('0.009'),arb(x0[2])]
    # Newton on G only (gamma fixed)
    import numpy as np
    x=[z[0],z[1],z[3]]
    if name=='short':
        # get T numerically
        from t4help import numfp
    for it in range(8):
        E=pw2.evaluate(x[0],x[1],arb('0.009'),x[2])
        J=[[E['G'][i].d[c] for c in (0,1,3)] for i in range(3)]
        dx=crit.solve_mid(J,[g.v for g in E['G']]); x=[arb((x[i]-dx[i]).mid()) for i in range(3)]
    for r in (1e-35,1e-30,1e-25):
        R=pw2.verify_fast([x[0],x[1],x[2]] if False else [float(v.mid()) for v in x],[r]*3,'0.009','0.009')
        break
    # high-precision Krawczyk (reuse 4D code with gamma frozen is overkill): do 3D directly
    X=[x[i]+arb(0,1e-30) for i in range(3)]
    A=pw2.evaluate(x[0],x[1],arb('0.009'),x[2]); B=pw2.evaluate(X[0],X[1],arb('0.009'),X[2],keep=True)
    DG=[[B['G'][i].d[c] for c in (0,1,3)] for i in range(3)]
    C=crit.inverse_mid([[A['G'][i].d[c] for c in (0,1,3)] for i in range(3)])
    K=[]
    for i in range(3):
        acc=x[i]-sum((C[i][j]*A['G'][j].v for j in range(3)),arb(0))
        for j in range(3):
            m=(arb(1) if i==j else arb(0))-sum((C[i][k]*DG[k][j] for k in range(3)),arb(0)); acc+=m*(X[j]-x[j])
        K.append(acc)
    ok=all(X[i].contains_interior(K[i]) for i in range(3))
    ok2,tb,thd=pw2.check_no_early_strike(B['steps'],X[2])
    print(name,'krawczyk',ok,'no early strike',ok2)
    print(' theta0',K[0].str(28)); print(' thetadot0',K[1].str(28)); print(' T',K[2].str(28))
    print(' tr',B['tr'].v.str(20),' det',B['det'].v.str(20),' q+',B['q']['q_plus'].v.str(12),' q-',B['q']['q_minus'].v.str(12))
