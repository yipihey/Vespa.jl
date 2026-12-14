from ac4 import *
import json
RV=161.8   # R200m of the L29p0 snapshot-1 halo [pc]; same halo (+/-1%) in p1/q20
p0i=csv_state(F+"/L29p0/ana/dmcheck/profdm/L29p0__snap_nH1e+03_z21.4366__dmcen.csv")
p0f=csv_state(F+"/L29p0/ana/dmcheck/profdm/L29p0__snap_nH1e+10_z21.1325__dmcen.csv")
CASES=[("L29p0","p0 (production)",p0i,p0f),("L29p1","p1",npz_state("L29p1","1e+03"),npz_state("L29p1","1e+10")),("L29q20","q20",npz_state("L29q20","1e+10") if False else npz_state("L29p1","1e+03"),npz_state("L29q20","1e+10"))]
E=10**np.arange(-1.7,0.9+1e-9,1/6)     # 1/6 dex bins, 0.02-8 pc
rm=np.sqrt(E[1:]*E[:-1])
fig,axs=plt.subplots(2,3,figsize=(7.1,4.4),sharex=True,gridspec_kw=dict(height_ratios=[2.3,1],hspace=0.06,wspace=0.28))
log=[]
for j,(run,nm,init,fin) in enumerate(CASES):
    a0,a1=axs[0,j],axs[1,j]
    # measured: from the final-state enclosed DM mass (shell differences on its own fine bins, then 1/6 dex via interpolation of M(<r))
    if run=="L29p0": Mm=Menc(fin["r"],fin["Mdm"])
    else:
        # use exact particle counts for q/p1
        d=get(run,"1e+10"); n=np.diff(np.searchsorted(d["rdm"],E)); 
    if run=="L29p0":
        dM=np.diff(Mm(E)); rho=dM/(4*np.pi/3*(E[1:]**3-E[:-1]**3)); n=dM/MP
    else: rho=n*MP/(4*np.pi/3*(E[1:]**3-E[:-1]**3))
    pr=predict(init,fin,E,RV)
    k=(n>=30)
    a0.errorbar(rm[k],rho[k],yerr=rho[k]/np.sqrt(n[k]),fmt="o",ms=2.6,color="k",elinewidth=0.6,zorder=5,label="measured")
    # initial state
    Mi=Menc(init["r"],init["Mdm"]); rho_i=np.diff(Mi(E))/(4*np.pi/3*(E[1:]**3-E[:-1]**3))
    a0.plot(rm,rho_i,color="0.55",lw=0.9,ls=(0,(3,2)),label="initial (nH$\\sim10^{3}$)",zorder=2)
    for kind,lab,c in KINDS:
        a0.plot(rm,pr[lab],color=c,lw=1.3,label=lab,zorder=3); a1.plot(rm[k],pr[lab][k]/rho[k],color=c,lw=1.3,zorder=3)
        for lo,hi in ((0.05,0.3),(0.05,3),(0.3,3)):
            kk=k&(rm>=lo)&(rm<hi); log.append((run,lab,lo,hi,float(np.exp(np.mean(np.log(pr[lab][kk]/rho[kk]))))))
    a1.axhspan(0.9,1.1,color="0.55",alpha=0.25,lw=0); a1.axhline(1,color="k",lw=0.5)
    a0.set_xscale("log"); a0.set_yscale("log"); a1.set_yscale("log"); a1.set_ylim(0.2,2); a1.set_yticks([0.25,0.5,1,2]); a1.set_yticklabels(["0.25","0.5","1","2"]); a1.minorticks_off()
    a0.set_xlim(0.02,8); a0.set_ylim(3,3e5)
    a0.set_title("%s, $n_{\\rm H,max}$=%.2g$\\times10^{10}$"%(nm,fin["nH"]/1e10),fontsize=8)
    a0.axvspan(0.02,SOFT[run],color=COL[run],alpha=0.08,lw=0); a1.axvspan(0.02,SOFT[run],color=COL[run],alpha=0.08,lw=0)
    a1.set_xlabel("$r$ [pc]"); 
    if j==0: a0.set_ylabel(r"$\rho_{\rm DM}$ [M$_\odot$ pc$^{-3}$]"); a1.set_ylabel("predicted / measured"); a0.legend(loc="upper right",fontsize=6.3,handlelength=1.6,labelspacing=0.25)
    if j==2:
        s=a0.secondary_yaxis("right",functions=(lambda y:y*GEV,lambda y:y/GEV)); s.set_ylabel(r"[GeV cm$^{-3}$]"); s.tick_params(direction="in")
save(fig,"fig4_adiabatic_contraction")
open(OUT+"/fig4_ratios.txt","w").write("run model rlo rhi geomean(pred/meas)\n"+"\n".join("%s %s %g-%g %.3f"%t for t in log)+"\n")
for t in log: print(*t)
