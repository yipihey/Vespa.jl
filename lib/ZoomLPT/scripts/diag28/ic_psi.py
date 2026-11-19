# ic_psi.py <prep dir>: Lagrangian linear fit psi = x - q = psi0 + S q/R_L per q-range (tier-0 particles): trace(S)/3 (mean -delta/3 proxy), tide |S_traceless|, and mean V*rho per range
import h5py, numpy as np, sys
d=sys.argv[1]; RL=0.012623640761905568
f=h5py.File(d+'/ics.h5'); n=f['V'].shape[0]; ch=40_000_000
FR=[(0,0.05),(0.05,0.2),(0.2,0.5),(0.5,1.0),(1.0,2.3)]
M=np.zeros((5,4,4)); B=np.zeros((5,4,3)); N=np.zeros(5); Vs=np.zeros(5)
for i in range(0,n,ch):
    q=f['qrel'][i:i+ch].astype(np.float64); r=np.linalg.norm(q,axis=1)/RL; m=r<2.3
    if not m.any(): continue
    q=q[m]; r=r[m]; x=f['xrel'][i:i+ch][m].astype(np.float64); V=f['V'][i:i+ch][m].astype(np.float64)
    psi=x-q; phi=np.c_[np.ones(len(q)),q/RL]
    for k,(a,b) in enumerate(FR):
        s=(r>=a)&(r<b)
        if s.any(): M[k]+=phi[s].T@phi[s]; B[k]+=phi[s].T@psi[s]; N[k]+=s.sum(); Vs[k]+=V[s].sum()
for k in range(5):
    c=np.linalg.solve(M[k],B[k]); S=c[1:].T; tr=np.trace(S)/3; Sd=0.5*(S+S.T)-tr*np.eye(3)
    print('%d-%.2f n=%d trS/3=%.5e tide=%.5e |psi0|=%.3e sumV=%.6e'%(FR[k][0],FR[k][1],N[k],tr,np.sqrt((Sd**2).sum()),np.linalg.norm(c[0]),Vs[k]))
