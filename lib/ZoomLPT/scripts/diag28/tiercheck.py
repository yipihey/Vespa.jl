import h5py, numpy as np, sys
d=sys.argv[1]
fi=h5py.File(d+'/ics.h5'); ft=h5py.File(d+'/ics_tiers.h5'); n=fi['V'].shape[0]
tier=ft['tier'][:]; J=int(tier.max())+1
rin=ft['r_in'][:]; rout=ft['r_out'][:]; dd=ft['d'][:]
import toml
cfg=toml.load(d+'/run.toml'); L=cfg['L']; print('n',n,'J',J,'L',L,'RL',cfg['R_L'])
qref=np.array(fi.attrs['q_ref'])
S=np.zeros((J,12)); ch=50_000_000
for i in range(0,n,ch):
    V=fi['V'][i:i+ch]; q=fi['qrel'][i:i+ch]; t=tier[i:i+ch]; x=fi['xrel'][i:i+ch]
    r=np.linalg.norm(q,axis=1)
    for j in range(J):
        m=t==j
        if not m.any(): continue
        S[j,0]+=m.sum(); S[j,1]+=V[m].sum(); S[j,2:5]+=(V[m,None]*q[m]).sum(0); S[j,5:8]+=(V[m,None]*x[m]).sum(0)
        S[j,8]=max(S[j,8],r[m].max()) if S[j,8] else r[m].max(); S[j,9]=r[m].min() if S[j,9]==0 else min(S[j,9],r[m].min())
        S[j,10]+=(V[m]**(1/3)-dd[j]).std() if False else 0
        S[j,11]=max(S[j,11], abs(V[m]**(1/3)/dd[j]-1).max())
print('qrel units?  r_in',rin,'r_out',rout,'d',dd)
vol_prev=0
for j in range(J):
    shell=4/3*np.pi*(rout[j]**3-(rout[j-1] if j else 0)**3)
    print(j,'N',int(S[j,0]),'sumV',S[j,1],'shellvol(rout)',shell,'ratio',S[j,1]/shell,'Nd3',S[j,0]*dd[j]**3,'qrmin/max',S[j,9],S[j,8],'rin/rout',rin[j],rout[j],'CoMq',S[j,2:5]/S[j,1],'CoMx',S[j,5:8]/S[j,1],'maxVdev',S[j,11])
print('total V',S[:,1].sum(), 'sphere',4/3*np.pi*rout[-1]**3)
