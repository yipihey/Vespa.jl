using ZoomLPT, DiscoDJNative, Statistics, LinearAlgebra, Random, FFTW, Printf
const ZL=ZoomLPT
pk(k)= 40.0*(k/0.3)^(-1.5)*exp(-(k/3.0)^2)
for (nm,Np,L,sig,RN,w,mf,as,Nt) in (("T1(L=128) s0.6 pcs mf3",64,128.0,0.6,0.25*128,0.12*128,3,:pcs,16),("T1(L=128) s0.05 pcs mf3",64,128.0,0.05,0.25*128,0.12*128,3,:pcs,16),("WP-E geom (L=64) s0.05 pcs mf3",64,64.0,0.05,16.0,10.24,3,:pcs,16))
  f0=ZL.linear_field_from_seed(Np,L,pk; seed=3); f=ZL.linear_field(f0.delta.*(sig/std(f0.delta));L)
  S=ZL.ZoomSetup(f;q_c=[L/2,L/2,L/2],R_N=RN,w=w,order=3,l_max=24,R_out=0.4L,mesh_factor=mf,assign=as)
  t0=time(); tab=ZL.generate_table(S;N_t=Nt,Drange=(0.05,1.0)); tt=time()-t0
  rng=MersenneTwister(2); pts=zeros(3,30); for i in 1:30; v=randn(rng,3); pts[:,i]=RN.*v./norm(v); end
  errs=Float64[]
  for D in (0.137,0.52,0.93)
    ex=ZL.far_field(S,D)[1]; a_t=ZL.table_eval(tab,D)[1]
    g=ZL.eval_accel(ex,pts); gt=ZL.eval_accel(a_t,pts)
    push!(errs,maximum(norm.(eachcol(g.-gt)))/sqrt(mean(sum(abs2,g;dims=1))))
  end
  @printf("CHEB %-24s table %.1fs  off-node rel err %s\n",nm,tt,join([@sprintf("%.1e",e) for e in errs]," "))
end
