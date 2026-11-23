using ChemistryKernels, Printf
import ChemistryKernels as CK
fh=0.76; MH=1.6726e-24; KB=1.380649e-16
Om=0.3085; OLm=1-Om; h=0.6766
H0=100h*1e5/3.0857e24; Hz(z)=H0*sqrt(Om*(1+z)^3+OLm)
nHm(z)=fh*0.0488911*h^2*1.87847e-29/1.6735e-24*(1+z)^3
function go(; T=2500.0, delta=900.0, fe0=3.35e-4*fh, fH20=1.8e-5, z0=18.0, z1=14.0, dlna=8e-4, P=Float32, u16=true, hd=true, mode=:u16)
    z=z0; fe=fe0; fH2=fH20; fHD=fH20*3e-5; tot=0.0
    rho=P(delta*nHm(z)*MH/fh); e=P(KB*T/((2/3)*1.22*MH))
    while z>z1
        zn=(1+z)*exp(-dlna)-1; dt=log((1+z)/(1+zn))/Hz(0.5*(z+zn)); rho=P(delta*nHm(z)*MH/fh)
        r=[rho]; ee=[e]
        kw=(; a_value=1/(1+z),dt=dt,density_units=1.0,length_units=1.0,time_units=1.0,hubble=100h,Om=Om,OL=OLm,fh=fh,precision=P,backend=:cpu)
        if u16
            hu=[CK.encode_log2sp(P(fe))]; mu=[CK.encode_log2sp(P(fH2))]
            if hd; du=[CK.encode_log2sp(P(fHD))]; CK.solve_chem_device_u16!(r,ee,hu,mu,du; deuterium=true,kw...) ; fHD=CK.decode_log2sp(Float64,du[1])
            else CK.solve_chem_device_u16!(r,ee,hu,mu; kw...) end
            fe=CK.decode_log2sp(Float64,hu[1]); fH2=CK.decode_log2sp(Float64,mu[1])
        else
            h1=[P(fe)*rho]; m1=[P(fH2)*rho]; CK.solve_chem_device!(r,ee,h1,m1; kw...); fe=h1[1]/rho; fH2=m1[1]/rho
        end
        e=P(KB*T/((2/3)*1.22*MH)); z=zn   # hold T
    end
    return fe/fh, fH2
end
for (lab,kw) in (("f32 u16 +HD",(;)),("f32 u16 noHD",(;hd=false)),("f32 full_f32",(;u16=false)),("f64 full",(;P=Float64,u16=false)))
    for dl in (8e-4,3e-3)
      xe,x2=go(; dlna=dl, kw...); @printf("%-14s dlna=%.0e  z18->14 T=2500 n=0.6: xe=%.3e xH2(mass)=%.3e\n",lab,dl,xe,x2)
    end
end
