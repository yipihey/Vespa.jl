using ChemistryKernels, Printf
fh=0.76; MH=1.6726e-24; KB=1.380649e-16; h=0.6766
function go(x2m; n=0.65, T0=2400.0, fe=2.2e-4, dtMyr=0.2, tend=60.0)
  rho=n*MH/fh; e=KB*T0/((2/3)*1.22*MH); out=String[]
  r=[rho]; ee=[e]; hh=[fe*fh*rho]; mm=[x2m*rho]; dd=[1e-9*rho]
  t=0.0; z=14.0
  while t<tend
    solve_chem!(r,ee,hh,mm,dd; a_value=1/(1+z),dt=dtMyr*3.156e13,density_units=1.0,length_units=1.0,time_units=1.0,hubble=100h,Om=0.3085,OL=0.6915,fh=fh,deuterium=true,precision=Float64)
    t+=dtMyr
    abs(t-round(t/10)*10)<1e-9 && push!(out,@sprintf("t=%2.0f Myr T=%5.0f xH2=%.1e",t,ee[1]*(2/3)*1.22*MH/KB,mm[1]/rho))
  end; println(join(out," | "))
end
println("start xH2(mass)=1.7e-5 (run):"); go(1.7e-5)
println("start xH2(mass)=7e-4 (0-D):"); go(7e-4)
