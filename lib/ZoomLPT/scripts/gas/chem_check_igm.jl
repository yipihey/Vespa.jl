using ChemistryKernels, Printf
import ChemistryKernels as CK
fh=0.76; MH=1.6726e-24; KB=1.380649e-16; Om=0.3085; OLm=1-Om; h=0.6766
H0=100h*1e5/3.0857e24; Hz(z)=H0*sqrt(Om*(1+z)^3+OLm)
nHm(z)=fh*0.0488911*h^2*1.87847e-29/1.6735e-24*(1+z)^3
tab=[parse.(Float64,split(l)) for l in eachline("/zpool/nvme/data/tabel_scratch/deepzoom/p7b/class/thermo/th_thermodynamics.dat") if !startswith(l,"#")&&!isempty(strip(l))]
o=sortperm([r[1] for r in tab];rev=true); tz=[tab[i][1] for i in o]; txe=[tab[i][3] for i in o]; tTb=[tab[i][7] for i in o]
itp(z,y)=(j=clamp(searchsortedlast(-tz,-z),1,length(tz)-1);t=(z-tz[j])/(tz[j+1]-tz[j]);y[j]*(1-t)+y[j+1]*t)
z=1000.0; fe=fh*itp(z,txe); fH2=1e-13; fHD=1e-18
marks=[500,300,200,150,100,70,50,30,20,14.0]; 
println("IGM from z=1000 (CLASS xe/T_b as inputs, delta=0, full network incl CMB photodetach): z  T  xe(class) xe(solver) xH2(mass) xH2(number/H)")
function main(z,fe,fH2,fHD)
 mi=1
while mi<=length(marks)
    zn=(1+z)*exp(-0.005)-1; dt=log((1+z)/(1+zn))/Hz(0.5*(z+zn)); rho=nHm(z)*MH/fh; T=itp(z,tTb)
    e=KB*T/((2/3)*1.22*MH); r=[rho]; ee=[e]; hh=[fe*rho]; mm=[fH2*rho]; dd=[fHD*rho]
    solve_chem!(r,ee,hh,mm,dd; a_value=1/(1+z),dt=dt,density_units=1.0,length_units=1.0,time_units=1.0,hubble=100h,Om=Om,OL=OLm,fh=fh,deuterium=true,precision=Float64)
    fe=fh*itp(zn,txe)*0+hh[1]/rho; fH2=mm[1]/rho; fHD=dd[1]/rho; z=zn
    if z<=marks[mi]; @printf("%6.0f %7.2f  %.3e %.3e  %.3e  %.3e\n",z,itp(z,tTb),itp(z,txe),fe/fh,fH2,fH2/(2*fh)*1.0 ); mi+=1; end
end
end
main(z,fe,fH2,fHD)
