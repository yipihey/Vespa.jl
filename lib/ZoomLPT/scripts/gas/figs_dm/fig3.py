from figlib import *
import matplotlib.ticker
style()
RUNS=["L29q20","L29p1","L29q15"]; RF=[0.03,0.1,0.3,1.0]
fig,axs=plt.subplots(2,2,figsize=(7.1,5.0),sharex=True,gridspec_kw=dict(hspace=0.10,wspace=0.28))
rows=[]
for ax,rc in zip(axs.flat,RF):
    for r in RUNS:
        x=[];y=[];e=[]
        for t in tags(r):
            d=get(r,t)
            if d["nH"]<2e3: continue
            rho,n=shell_rho(d["rdm"],rc); x.append(d["nH"]); y.append(rho); e.append(rho/np.sqrt(n))
            rows.append((r,rc,d["nH"],d["z"],rho,n))
        ax.errorbar(x,y,yerr=e,fmt="o-",ms=3.2,lw=1.0,elinewidth=0.7,capsize=0,color=COL[r],label=SHORT[r],zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5e3,6e10); ax.set_xticks([1e4,1e6,1e8,1e10]); ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=range(2,10),numticks=20))
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterSciNotation(minor_thresholds=(2.5,0.4))); ax.yaxis.set_minor_formatter(matplotlib.ticker.LogFormatterSciNotation(minor_thresholds=(2.5,0.4),labelOnlyBase=False))
    ax.tick_params(axis="y",which="minor",labelsize=6.2)
    allv=np.array([t[4] for t in rows if t[1]==rc]); c=np.sqrt(allv.min()*allv.max()); sp=max(np.sqrt(allv.max()/allv.min())*1.3,2.6); ax.set_ylim(c/sp,c*sp)
    ax.text(0.04,0.93,"$r=%g$ pc"%rc,transform=ax.transAxes,fontsize=8.5,va="top")
    if rc in (0.03,0.1):
        pass
    ax.axvline(8e11,lw=0) 
axs[0,0].legend(loc="lower right",fontsize=7,handlelength=1.6,title="same IC; DM-force level",title_fontsize=6.5)
for ax in axs[1]: ax.set_xlabel(r"$n_{\rm H,max}$ [cm$^{-3}$]  (collapse proceeds $\rightarrow$)")
for ax in axs[:,0]: ax.set_ylabel(r"$\rho_{\rm DM}$ [M$_\odot$ pc$^{-3}$]")
for ax in axs[:,1]:
    s=ax.secondary_yaxis("right",functions=(lambda y:y*GEV,lambda y:y/GEV)); s.set_ylabel(r"[GeV cm$^{-3}$]"); s.tick_params(direction="in")
save(fig,"fig3_contraction_history")
open(OUT+"/fig3_table.txt","w").write("run r_pc nH z rho_DM N_shell\n"+"\n".join("%s %g %.3e %.4f %.4g %d"%t for t in rows)+"\n")
