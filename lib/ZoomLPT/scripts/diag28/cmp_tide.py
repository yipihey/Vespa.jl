# cmp_tide.py <L28 .tide files comma> <L27 .tide>: trace(T)/3 (isotropic part), traceless tide amplitude sqrt(sum S_ij^2), |g0| per r-range and config (repeats averaged)
import pandas as pd, numpy as np, sys
R=['0-0.05','0.05-0.2','0.2-0.5','0.5-1','1-2.3']
def load(fs):
    out={}
    for f in fs.split(','):
        d=pd.read_csv(f)
        for _,r in d.iterrows():
            T=np.array([r[c] for c in ['Txx','Txy','Txz','Tyx','Tyy','Tyz','Tzx','Tzy','Tzz']]).reshape(3,3)
            tr=np.trace(T)/3; S=0.5*(T+T.T)-tr*np.eye(3); w=np.linalg.eigvalsh(S)
            g=np.linalg.norm([r.g0x,r.g0y,r.g0z]); A=0.5*(T-T.T)
            out.setdefault((r.config.split('_',1)[1],int(r.range)),[]).append((tr,np.sqrt((S**2).sum()),w[0],w[2],g,np.sqrt((A**2).sum()),r.n))
    return {k:np.mean(v,0) for k,v in out.items()}
a=load(sys.argv[1]); b=load(sys.argv[2])
print('cfg  range | trT/3 28  27  d% | tide|S| 28 27 d% | S eig min/max 28 | 27 | |g0| 28 27 | antisym 28 27')
for (c,rg) in sorted(a):
    if (c,rg) not in b or c not in ('self','total','self:lm0','self:t0'): continue
    x=a[(c,rg)]; y=b[(c,rg)]
    print('%-9s %-8s | %9.2e %9.2e %6.1f | %9.2e %9.2e %6.1f | %9.2e %9.2e | %9.2e %9.2e | %8.1e %8.1e | %8.1e %8.1e'%(c,R[rg-1],x[0],y[0],100*(x[0]/y[0]-1),x[1],y[1],100*(x[1]/y[1]-1),x[2],x[3],y[2],y[3],x[4],y[4],x[5],y[5]))
