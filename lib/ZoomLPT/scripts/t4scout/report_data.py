# WP-F: tables + figures from analysis/env.h5.  python3 report_data.py <runname> <outdir-for-figures>
import numpy as np, h5py, sys, json
from missing_power_lib import box_expected
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
run = sys.argv[1]; figdir = sys.argv[2]
base = f'/zpool/nvme/data/tabel_scratch/zoomlpt/wpF/{run}/analysis/'
DM = {40:0.031282, 30:0.0413029, 25:0.0492037, 20:0.0608662}
f = h5py.File(base+'env.h5','r')
radii = f['radii'][:]          # h^-1 Mpc
S1 = f['S_D1'][:].T; T1 = np.transpose(f['T_D1'][:], (2,1,0))
z = f['z'][:]; Np = f['Np'][:]; M = f['M_Msun'][:]; RL = f['RL'][:]; r90 = f['r90'][:]; rmax = f['rmax'][:]
nt = len(z); L = 2.0
lr = np.log(radii)
D = np.array([DM[int(zz)] for zz in z])
RATIOS = np.array([1,1.5,2,3,5,7,10,15,20,30,50.])
def interp(arr, r):    # arr over radii, r array of radii; linear in ln r
    return np.interp(np.log(r), lr, arr)
def eig(t):
    Mx = np.array([[t[0],t[3],t[4]],[t[3],t[1],t[5]],[t[4],t[5],t[2]]]); return np.sort(np.linalg.eigvalsh(Mx))[::-1]
# profiles at fixed r/R_L (nan if r>L/2*0.99 or r<radii[0])
prof = np.full((nt,len(RATIOS)), np.nan); lam = np.full((nt,len(RATIOS),3), np.nan)
for i in range(nt):
    for j,rt in enumerate(RATIOS):
        r = rt*RL[i]
        if r < radii[0] or r > radii[-1]: continue
        prof[i,j] = D[i]*interp(S1[i],r)
        tt = [interp(T1[i,:,c],r) for c in range(6)]
        lam[i,j] = D[i]*eig(tt)
# r_tau (first crossing outward from R_L), fine grid
rf = np.exp(np.linspace(np.log(max(radii[0],1.0*RL.min())), np.log(radii[-1]), 800))
def r_tau(i, tau, kind):
    rr = rf[rf>=RL[i]]
    s = D[i]*np.interp(np.log(rr), lr, S1[i])
    tt = np.array([np.interp(np.log(rr), lr, T1[i,:,c]) for c in range(6)])*D[i]
    l1 = np.array([eig(tt[:,k])[0] for k in range(len(rr))])
    q = {'dbar':s, 'dbar+l1':s+l1, 'l1':l1}[kind]
    if q[0] < tau: return 0.0          # already below tau at R_L
    below = np.where(q < tau)[0]
    if len(below)==0: return np.inf    # never drops below tau within L/2
    k = below[0]
    # linear interpolation of crossing
    if k==0: return rr[0]/RL[i]
    r0,r1,q0,q1 = rr[k-1],rr[k],q[k-1],q[k]
    return (r0+(tau-q0)*(r1-r0)/(q1-q0))/RL[i]
taus = [0.5,0.6,0.7]; kinds = ['dbar','dbar+l1','l1']
rt = {(k,t): np.array([r_tau(i,t,k) for i in range(nt)]) for k in kinds for t in taus}
out = {}
def stats(a):
    a = np.asarray(a,float); ok = np.isfinite(a)
    return dict(n=int(len(a)), nfin=int(ok.sum()), med=float(np.nanmedian(a[ok])) if ok.any() else None,
                p16=float(np.percentile(a[ok],16)) if ok.any() else None, p84=float(np.percentile(a[ok],84)) if ok.any() else None)
lines=[]
def P(*a): 
    s=' '.join(str(x) for x in a); print(s); lines.append(s)
for zz in (30,20):
    s = z==zz
    P(f"\n=== z={zz}: {s.sum()} targets; Np {Np[s].min()}..{Np[s].max()}, M {M[s].min():.3g}..{M[s].max():.3g} Msun; R_L median {np.median(RL[s])*1e3:.2f} h^-1 kpc; r90/R_L median {np.median(r90[s]/RL[s]):.2f}, rmax/R_L median {np.median(rmax[s]/RL[s]):.2f}")
    P("r/R_L   " + "  ".join(f"{x:6.1f}" for x in RATIOS))
    for lab,sel in (('all',s),):
        m = np.nanmedian(prof[sel],axis=0); lo=np.nanpercentile(prof[sel],16,axis=0); hi=np.nanpercentile(prof[sel],84,axis=0)
        nn = np.sum(np.isfinite(prof[sel]),axis=0)
        P("D*dbar med " + "  ".join(f"{x:6.3f}" for x in m)); P("  p16       " + "  ".join(f"{x:6.3f}" for x in lo)); P("  p84       " + "  ".join(f"{x:6.3f}" for x in hi)); P("  n         " + "  ".join(f"{x:6d}" for x in nn))
        for c,nm in enumerate(('l1','l2','l3')):
            P(f"D*{nm} med    " + "  ".join(f"{x:6.3f}" for x in np.nanmedian(lam[sel][:,:,c],axis=0)))
        sh = lam[sel][:,:,0]-prof[sel]/3
        P("D*(l1-dbar/3) " + "  ".join(f"{x:6.3f}" for x in np.nanmedian(sh,axis=0)))
        P("D*(l1)/(D*dbar) " + "  ".join(f"{x:6.3f}" for x in np.nanmedian(lam[sel][:,:,0]/prof[sel],axis=0)))
    for k in kinds:
        for t in taus:
            a = rt[(k,t)][s]; st = stats(np.where(np.isinf(a), np.nan, a))
            P(f"r_tau[{k:8s}] tau={t}: median {st['med']} (16-84%: {st['p16']}-{st['p84']}), finite {st['nfin']}/{st['n']}, 'below at R_L' {int(np.sum(a==0))}, 'never<tau within L/2' {int(np.sum(np.isinf(a)))}")
# per-target table (z=30)
P("\nz  Np  M[Msun]  R_L[h^-1 kpc]  r90/R_L  rmax/R_L  D*dbar(R_L) D*dbar(2) (5) (10) (20) (50) | D*l1(5R_L) | r_tau0.6[dbar] r_tau0.6[dbar+l1] r_tau0.6[l1]")
for i in np.argsort(-M):
    P(f"{int(z[i])} {Np[i]:6d} {M[i]:9.3g} {RL[i]*1e3:6.2f} {r90[i]/RL[i]:5.2f} {rmax[i]/RL[i]:6.2f}  " + " ".join(f"{x:6.3f}" for x in (prof[i,[0,2,4,6,8,10]])) + f" | {lam[i,4,0]:.3f} | {rt[('dbar',0.6)][i]:.1f} {rt[('dbar+l1',0.6)][i]:.1f} {rt[('l1',0.6)][i]:.1f}")
open(base+'report_tables.txt','w').write('\n'.join(lines))
np.savez(base+'derived.npz', RATIOS=RATIOS, prof=prof, lam=lam, z=z, Np=Np, M=M, RL=RL, r90=r90, rmax=rmax, **{f'rt_{k}_{t}':v for (k,t),v in rt.items()})


# ---- box-truncation correction (z=30 sample): expected ratio full-P / box-truncated TH-TH conditional mean
s30 = np.where(z==30)[0]; Rm = np.median(RL[s30])
bx_box, bx_full = box_expected(Rm, RATIOS*Rm, 1.0, 1.0)
ratio = bx_full/bx_box
P("\nz=30 box-truncation: expected mean profile shape (norm. at R_L): box " + " ".join(f"{x:.3f}" for x in bx_box) + "\n   full P " + " ".join(f"{x:.3f}" for x in bx_full) + "\n   full/box " + " ".join(f"{x:.3f}" for x in ratio))
med30 = np.nanmedian(prof[s30],axis=0)
P("measured median / (box-expected normalised at R_L): " + " ".join(f"{x:.3f}" for x in med30/(med30[0]*bx_box)))
corr = med30*ratio
rr = np.exp(np.linspace(0, np.log(50), 2000)); cm = np.interp(np.log(rr), np.log(RATIOS), np.log(np.where(med30>0,med30,1e-9)))
cm = np.exp(cm); cc = np.exp(np.interp(np.log(rr), np.log(RATIOS), np.log(np.where(corr>0,corr,1e-9))))
for t in taus:
    k0 = np.where(cm<t)[0][0]; k1 = np.where(cc<t)[0][0]
    P(f"z=30 median-profile crossing D*dbar={t}: measured {rr[k0]:.1f} R_L; with full-P/box correction {rr[k1]:.1f} R_L (indicative)")
open(base+'report_tables.txt','w').write('\n'.join(lines))

# ---- figures
import matplotlib as mpl
mpl.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':0.25})
Lpred = {2:1.41,5:1.01,10:0.75,20:0.54,50:0.32}

# Fig 1: delta profiles
fig,ax = plt.subplots(1,2,figsize=(11,4.2))
for a,zz in zip(ax,(30,20)):
    s = np.where(z==zz)[0]
    for i in s: a.plot(RATIOS, prof[i], color='0.75', lw=0.8)
    m = np.nanmedian(prof[s],axis=0); lo=np.nanpercentile(prof[s],16,axis=0); hi=np.nanpercentile(prof[s],84,axis=0)
    a.fill_between(RATIOS,lo,hi,color='C0',alpha=0.25); a.plot(RATIOS,m,'C0-o',label=f'median of {len(s)} halos, z={zz}')
    rl_med = np.median(RL[s])
    bx = box_expected(rl_med, RATIOS*rl_med, np.nanmedian(prof[s][:,0])/DM[zz], DM[zz])   # normalised to measured median at R_L
    a.plot(RATIOS, bx[0], 'C3--', label='box-truncated TH-TH conditional mean (k>=2π/L), normalised at R_L')
    a.plot(RATIOS, bx[1], 'C2:', label='same, full P(k)')
    if zz==30: a.plot(list(Lpred.keys()), list(Lpred.values()), 'k*', ms=10, label='report L (1e5 Msun, z=30)')
    a.set_xscale('log'); a.set_xlabel('r / R_L'); a.set_ylabel(r'$D(z)\,\bar\delta_{lin}(<r)$'); a.set_title(f'z={zz} targets'); a.legend(fontsize=7.5)
plt.tight_layout(); plt.savefig(figdir+'/T4_scout_profiles.png',dpi=140); plt.close()
# Fig 2: eigenvalues
fig,ax = plt.subplots(1,2,figsize=(11,4.2))
for a,zz in zip(ax,(30,20)):
    s = np.where(z==zz)[0]
    for c,(nm,col) in enumerate(zip(('λ1','λ2','λ3'),('C3','C1','C0'))):
        m = np.nanmedian(lam[s][:,:,c],axis=0); lo=np.nanpercentile(lam[s][:,:,c],16,axis=0); hi=np.nanpercentile(lam[s][:,:,c],84,axis=0)
        a.fill_between(RATIOS,lo,hi,color=col,alpha=0.2); a.plot(RATIOS,m,'-o',color=col,label=f'D {nm} (TH smoothed)')
    a.plot(RATIOS,np.nanmedian(prof[s],axis=0),'k-',label=r'D $\bar\delta$')
    for t in taus: a.axhline(t,color='0.5',lw=0.6,ls=':')
    a.set_xscale('log'); a.set_xlabel('r / R_L'); a.set_title(f'z={zz} targets'); a.set_ylabel('D × eigenvalue of deformation tensor'); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(figdir+'/T4_scout_eigenvalues.png',dpi=140); plt.close()
# Fig 3: r_tau
fig,ax = plt.subplots(1,3,figsize=(13,4.2),sharey=True)
cols = {0.5:'C0',0.6:'C1',0.7:'C3'}
for a,k in zip(ax,kinds):
    for t in taus:
        for zz,mk in ((30,'o'),(20,'s')):
            s = z==zz; y = rt[(k,t)][s].copy(); y[np.isinf(y)] = np.nan
            a.plot(M[s],y,mk,color=cols[t],ms=4,alpha=0.8,mfc='none' if zz==20 else cols[t],label=f'τ={t}, z={zz}')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('FoF halo mass [Msun]')
    a.set_title({'dbar':r'$D\bar\delta(<r)=\tau$','dbar+l1':r'$D(\bar\delta+\lambda_1)(<r)=\tau$','l1':r'$D\lambda_1(<r)=\tau$'}[k])
ax[0].set_ylabel(r'$r_\tau / R_L$'); ax[0].legend(fontsize=6.5,ncol=2)
plt.tight_layout(); plt.savefig(figdir+'/T4_scout_rtau.png',dpi=140); plt.close()
print('figs done')
