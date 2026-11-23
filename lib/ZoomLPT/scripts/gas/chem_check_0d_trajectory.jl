# 0-D H2/x_e check along the run's peak-cell trajectory (gas_smoke.md s12). julia --project=~/Projects/ChemistryKernels.jl zero_d.jl [mode]
using ChemistryKernels, Printf, DelimitedFiles
import ChemistryKernels as CK
const KB=1.380649e-16; const MH=1.6726e-24; mu=1.22; fh=0.76
H0=100*0.6766*1e5/3.0857e24; Om=0.3085; OLm=1-Om
Hz(z)=H0*sqrt(Om*(1+z)^3+OLm)
nHm(z)=fh*0.0488911*0.6766^2*1.87847e-29/1.6735e-24*(1+z)^3
# CLASS thermo
tab=[parse.(Float64,split(l)) for l in eachline("/zpool/nvme/data/tabel_scratch/deepzoom/p7b/class/thermo/th_thermodynamics.dat") if !startswith(l,"#")&&!isempty(strip(l))]
o=sortperm([r[1] for r in tab];rev=true); tz=[tab[i][1] for i in o]; txe=[tab[i][3] for i in o]; tTb=[tab[i][7] for i in o]
itp(z,y)=(j=clamp(searchsortedlast(-tz,-z),1,length(tz)-1);t=(z-tz[j])/(tz[j+1]-tz[j]);y[j]*(1-t)+y[j+1]*t)
# run peak trajectory
D=readdlm("/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/t1/steps.csv",',';header=true)[1]
D2=readdlm("/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/t1b/steps.csv",',';header=true)[1]
S=vcat(D[D[:,1].<440,:],D2)   # step,a,z,dlna,...,rhomax(15),T(16),xH2(17)
sel=S[:,15].>0; pz=S[sel,3]; pr=S[sel,15]; pT=S[sel,16]; px=S[sel,17]; pdl=S[sel,4]
println("peak table z from ",pz[1]," to ",pz[end]," n=",length(pz))
mode=length(ARGS)>0 ? ARGS[1] : "ref"     # ref | u16
function run(; usetraj=true, u16=false, Tscale=1.0, xe_frozen=false)
    # z=200 -> pz[1] : mean-density-ish (delta=rho/mean from first peak ~ ramp), T=CLASS ; then follow peak
    z=200.0; xe0=itp(z,txe); T0=itp(z,tTb)
    rho=nHm(z)*MH/fh; HII=fh*xe0*rho; H2=1e-8*rho; HDI=1e-14*rho
    out=Float64[]; zz=Float64[]; xx=Float64[]; xe=Float64[]
    function step!(z,dz_dt_dt,nHv,Tt)
        rho=nHv*MH/fh
        e=KB*Tt/((5/3-1)*mu*MH)
        a=1/(1+z)
        hii=HII*rho/rhoc[]; h2=H2*rho/rhoc[]      # keep fractions
    end
    # fractions state
    fe=fh*xe0; fH2=1e-8; fHD=1e-14
    zc=200.0
    function adv(zc, znew, delta, Tt)
        dt=(1/Hz(0.5*(zc+znew)))*log((1+zc)/(1+znew))
        rho=delta*nHm(zc)*MH/fh*(1.0)   # gas density (g/cm3)
        e=KB*Tt/((5/3-1)*mu*MH)
        hii=[fe*rho]; h2=[fH2*rho]; hd=[fHD*rho]; ee=[e]; rh=[rho]
        if u16
            hii=[CK.decode_log2sp(Float64,CK.encode_log2sp(fe))*rho]; h2=[CK.decode_log2sp(Float64,CK.encode_log2sp(fH2))*rho]
        end
        solve_chem!(rh,ee,hii,h2,hd; a_value=1/(1+0.5*(zc+znew)),dt=dt,density_units=1.0,length_units=1.0,time_units=1.0,
            hubble=100*0.6766,Om=Om,OL=OLm,fh=fh,deuterium=true,hubble_expansion=false,precision=Float64)
        fe=hii[1]/rho; fH2=h2[1]/rho; fHD=hd[1]/rho
        if u16   # emulate codec quantisation (:full_u16: no sigma-Delta carry)
            fe=CK.decode_log2sp(Float64,CK.encode_log2sp(fe)); fH2=CK.decode_log2sp(Float64,CK.encode_log2sp(fH2)); fHD=CK.decode_log2sp(Float64,CK.encode_log2sp(fHD))
        end
        return
    end
    # phase 1: z 200 -> pz[1]: log-spaced steps, delta ~ small, T=CLASS
    zs=exp.(range(log(201),log(1+pz[1]),length=400)).-1
    for i in 1:length(zs)-1
        adv(zs[i],zs[i+1],1.0,max(itp(zs[i+1],tTb),2.725*(1+zs[i+1])))
        end
    zc=pz[1]; trace=[]
    for i in 2:length(pz)
        # sub-step dlna to match the run's step
        adv(zc,pz[i],pr[i],pT[i]*Tscale); zc=pz[i]
        push!(trace,(pz[i],pr[i],pT[i],px[i],fH2,fe/fh))
    end
    return trace
end
for (lab,kw) in (("ref(f64)",(;)),("u16-codec",(;u16=true)))
    tr=run(; kw...)
    println("== ",lab,"  columns: z  rho/mean  T  xH2_run  xH2_0D  xe_0D")
    for k in 1:max(1,length(tr)÷10):length(tr); @printf("%.2f %8.1f %6.0f  %.2e  %.2e  %.2e\n",tr[k]...); end
    @printf("%.2f %8.1f %6.0f  %.2e  %.2e  %.2e\n",tr[end]...)
end
