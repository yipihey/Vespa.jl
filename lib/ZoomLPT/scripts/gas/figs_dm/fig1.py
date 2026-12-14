from figlib import *
style()
RUNS=["L29q20","L29p1","L29q15"]; TAG="1e+09"
E=10**np.arange(-2.5,1.5+1e-9,1/6)      # 1/6 dex bins
rm=np.sqrt(E[1:]*E[:-1])
fig=plt.figure(figsize=(7.1,5.4)); gs=fig.add_gridspec(2,1,height_ratios=[2.6,1],hspace=0.05)
a0=fig.add_subplot(gs[0]); a1=fig.add_subplot(gs[1],sharex=a0)
D={}
for r in RUNS:
    d=get(r,TAG); n,rho=hist_rho(d["rdm"],E); D[r]=(d,n,rho)
# paper windows (light, alternating) ; softening shading
for ax in (a0,a1):
    for i,(lo,hi,al,e) in enumerate(PAPER): ax.axvspan(lo,hi,color="0.80" if i%2==0 else "0.88",lw=0,zorder=0)
for r in RUNS:
    d,n,rho=D[r]
    for ax in (a0,a1):
        ax.axvspan(SOFT[r]/1.12,SOFT[r]*1.12,color=COL[r],alpha=0.30,lw=0,zorder=1); ax.axvline(SOFT[r],color=COL[r],lw=0.7,zorder=1)
        r1=d["rdm"][99]; ax.axvspan(r1/1.07,r1*1.07,facecolor="none",edgecolor=COL[r],hatch="////",lw=0,alpha=0.55,zorder=1)
    k=n>=10
    a0.errorbar(rm[k],rho[k],yerr=rho[k]/np.sqrt(n[k]),fmt="-",color=COL[r],lw=1.2,elinewidth=0.5,capsize=0,zorder=3,label="%s, $n_{\\rm H,max}$=%.2f$\\times10^{9}$, $z$=%.4f"%(SHORT[r],d["nH"]/1e9,d["z"]))
    # gas
    ok=(d["Mg"]>0)&(d["dxm"]<0.5*d["rl"]); a0.loglog(d["rm"][ok],d["rho_g"][ok],ls=(0,(2.5,1.5)),color=COL[r],lw=0.9,zorder=2)
    # N=100 radius marker
a0.set_xscale("log"); a0.set_yscale("log")
# ratio
ref=D["L29p1"]
ra=np.exp(np.linspace(np.log(1e-2),np.log(30),2))
a1.axhspan(0.9,1.1,color="0.55",alpha=0.25,lw=0,zorder=1); a1.axhline(1,color="k",lw=0.5,zorder=1)
for r in ("L29q20","L29q15"):
    d,n,rho=D[r]; k=(n>=30)&(ref[1]>=30)&(rm<10); q=rho/ref[2]; e=q*np.sqrt(1/np.maximum(n,1)+1/np.maximum(ref[1],1))
    a1.errorbar(rm[k]*(1.02 if r=="L29q15" else 0.98),q[k],yerr=e[k],fmt="o-",ms=2.6,lw=0.9,elinewidth=0.7,capsize=0,color=COL[r],zorder=3)
a1.set_yscale("log"); a1.set_ylim(0.3,3.2); a1.set_yticks([0.5,1,2]); a1.set_yticklabels(["0.5","1","2"]); a1.minorticks_off()
a1.set_xlim(0.003,30); a0.set_ylim(0.3,3e6) if False else None
a0.set_ylim(0.15,1.2e7)
a1.set_xlabel("$r$ [pc, proper; centred on the DM density peak]"); a0.set_ylabel(r"$\rho$ [M$_\odot$ pc$^{-3}$]"); a1.set_ylabel(r"$\rho_{\rm DM}$ / $\rho_{\rm DM}^{\rm p1}$")
plt.setp(a0.get_xticklabels(),visible=False)
sec=a0.secondary_yaxis("right",functions=(lambda y:y*GEV,lambda y:y/GEV)); sec.set_ylabel(r"$\rho$ [GeV cm$^{-3}$]"); sec.tick_params(direction="in")
# direct labels
a0.text(0.3,1e6,"solid: DM,  dashed: gas",fontsize=7.5,va="center",ha="left")
a0.text(np.sqrt(PAPER[0][0]*PAPER[2][1]),6e6,"Bhowmick+ fit windows",fontsize=7,ha="center",va="top",color="0.25")
a0.legend(loc="lower left",bbox_to_anchor=(0.30,0.02),handlelength=1.6,labelspacing=0.3,title="matched $n_{\\rm H,max}$ snapshots",title_fontsize=7,alignment="left")
for r,ha in (("L29q20","right"),("L29p1","right"),("L29q15","left")):
    off=0.9 if ha=="right" else 1.1
    a0.text(SOFT[r]*off*(1/1.12 if ha=="right" else 1.12),3.5e6,"$\\epsilon_{\\rm %s}$"%SHORT[r],color=COL[r],fontsize=7.5,va="top",ha=ha)
a0.text(0.0033,0.2,"solid band: softening $\\epsilon$ (3-cell); hatched: $N(<r)=100$",fontsize=6.8,va="bottom",ha="left")
a1.text(0.0033,2.9,"grey: $\\pm$10%; bars: Poisson",fontsize=7,va="top")
a1.text(25,0.34,"q20 / p1",color=COL["L29q20"],fontsize=7.5,va="bottom",ha="right"); a1.text(25,0.46,"q15 / p1",color=COL["L29q15"],fontsize=7.5,va="bottom",ha="right")
save(fig,"fig1_force_resolution")
for r in RUNS:
    d,n,rho=D[r]; print(r,d["nH"],d["z"],"rN100=%.4f"%d["rdm"][99])
