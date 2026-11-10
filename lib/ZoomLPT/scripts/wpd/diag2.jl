using ZoomLPT, DiscoDJNative, Statistics, LinearAlgebra, Random, FFTW, Printf
const ZL=ZoomLPT
Np=64; L=128.0; h=L/Np
pk(k)= 40.0*(k/0.3)^(-1.5)*exp(-(k/3.0)^2)
f0=ZL.linear_field_from_seed(Np,L,pk; seed=3)
f=ZL.linear_field(f0.delta.*(0.05/std(f0.delta)); L)
q_c=[L/2,L/2,L/2]
mk(; kw...) = ZL.ZoomSetup(f; q_c, R_N=0.25L, w=0.12L, t=4h, order=3, l_max=24, R_out=0.4L, kw...)
rng=MersenneTwister(5); pts=zeros(3,16)
for i in 1:16; v=randn(rng,3); v./=norm(v); pts[:,i]=v.*(32*rand(rng)^(1/3)); end
S0=mk(mesh_factor=1)
for (mf,as) in ((1,:cic),(1,:pcs),(2,:pcs),(3,:pcs))
  S=mk(; mesh_factor=mf, assign=as, shapes=S0.shapes)
  alm,_,info=ZL.far_field(S,1e-9)   # undisplaced lattice: exact answer is ~0
  g=ZL.eval_accel(alm,pts); gi=ZL.eval_accel(info.a_direct.+info.a_img,pts); gr=ZL.eval_accel(info.a_rem,pts)
  @printf("D~0 mf=%d %s: |g| max %.2e  (inner+img %.2e, rem %.2e)\n",mf,as,maximum(norm.(eachcol(g))),maximum(norm.(eachcol(gi))),maximum(norm.(eachcol(gr))))
end
