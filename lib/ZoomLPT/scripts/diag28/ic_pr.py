import h5py, numpy as np, sys
d=sys.argv[1]; RL=0.012623640761905568; L=1.5
f=h5py.File(d+'/ics.h5'); t=h5py.File(d+'/ics_tiers.h5')['tier']; n=f['V'].shape[0]
edges=10**np.linspace(np.log10(0.05),np.log10(2.5),21)
# pass 1: centre of core
cs=np.zeros(3); cn=0; ch=40_000_000
for i in range(0,n,ch):
    q=f['qrel'][i:i+ch]; r=np.linalg.norm(q,axis=1); m=r<0.5*RL
    if m.any(): cs+=f['xrel'][i:i+ch][m].sum(0); cn+=m.sum()
cen=cs/cn; print('centre (xrel)',cen,cn)
T=np.zeros((20,9))
for i in range(0,n,ch):
    q=f['qrel'][i:i+ch]; r=np.linalg.norm(q,axis=1)/RL; m=r<2.5
    if not m.any(): continue
    x=f['xrel'][i:i+ch][m]-cen; p=f['prel'][i:i+ch][m]
    rr=np.linalg.norm(x,axis=1); u=x/rr[:,None]; b=np.searchsorted(edges,rr/RL)-1
    ok=(b>=0)&(b<20)
    for k in range(20):
        s=ok&(b==k)
        if s.any():
            T[k,0]+=s.sum(); T[k,1:4]+=u[s].sum(0); T[k,4:7]+=p[s].sum(0); T[k,7]+=(p[s]*u[s]).sum()
n_=T[:,0]; a=(T[:,7]-(T[:,1:4]*T[:,4:7]).sum(1)/n_)/(n_-(T[:,1:4]**2).sum(1)/n_)
np.savetxt(d.replace('/','_')+'_pr.txt',np.c_[np.sqrt(edges[:-1]*edges[1:]),n_,a,T[:,7]/n_])
for k in range(20): print('%.4f %d %.6e %.6e'%(np.sqrt(edges[k]*edges[k+1]),n_[k],a[k],T[k,7]/n_[k]))
