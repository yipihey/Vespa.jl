using ZoomLPT, DiscoDJNative, SpecialFunctions, Statistics, LinearAlgebra, Random, FFTW, Printf
const ZL=ZoomLPT
FFTW.set_num_threads(1)
include("/zpool/nvme/data/tabel_scratch/zoomlpt/wpD/ewald_thr.jl")
Np=64; L=128.0; h=L/Np
case=ARGS[1]; D=1.0
pk(k)= 40.0*(k/0.3)^(-1.5)*exp(-(k/3.0)^2)
f0=ZL.linear_field_from_seed(Np,L,pk; seed=3)
sig = case=="s06" ? 0.6 : 0.05
f=ZL.linear_field(f0.delta.*(sig/std(f0.delta)); L)
q_c=[L/2,L/2,L/2]
mk(; kw...) = ZL.ZoomSetup(f; q_c, R_N=0.25L, w=0.12L, t=4h, order=3, l_max=24, R_out=0.4L, kw...)
S0=mk(assign=:pcs, mesh_factor=1)
shared=S0.shapes
zs=S0.zs
println("case $case sigma=$sig  N/S/F=",length(zs.idxN)," ",length(zs.idxS)," ",length(zs.idxF), " inner/rem ",length(S0.inner_idx)," ",length(S0.rem_idx)); flush(stdout)
xc,_,_=ZL.frame_center(S0,D); shiftv=xc.-zs.q_c
rng=MersenneTwister(5); npts=16; pts=zeros(3,npts)
for i in 1:npts; v=randn(rng,3); v./=norm(v); pts[:,i]=v.*(zs.R_N*rand(rng)^(1/3)); end
Ψ=ZL.displacement(S0.shapes,zs.idxF,D)
# analytic-profile reference: F elements (k=0 dropped) + periodic field of the W_S ball (iso ball + image part of its monopole)
Qb = 4π*ZL.TaperProfile(zs.R_S, zs.t).Q
gball_iso = -(pts)./3
gpt = ewald_accel(reshape(xc,3,1), [Qb], pts.+xc, L)
giso_pt = -Qb .* pts ./ (4π .* reshape(sqrt.(sum(abs2,pts;dims=1)),1,:).^3)
t0=time(); gref=ewald_accel(zs.q[:,zs.idxF].+Ψ, zs.V.*zs.wF, pts.+xc, L) .+ gball_iso .+ (gpt .- giso_pt); println("ewald F ",time()-t0); flush(stdout)
Ψa=ZL.displacement(S0.shapes,collect(1:Np^3),D)
gfull=ewald_accel(hcat(zs.q.+Ψa, zs.q.+shiftv), vcat(fill(zs.V,Np^3),fill(-zs.V,Np^3)), pts.+xc, L)
rms(g)=sqrt(mean(sum(abs2,g;dims=1)))
println("rms g_full=",rms(gfull)," rms g_F=",rms(gref)); flush(stdout)
for mf in (1,2,3), as in (:cic,:tsc,:pcs)
  S=mk(assign=as, mesh_factor=mf, shapes=shared)
  t0=time(); alm,Rv,info=ZL.far_field(S,D); dt=time()-t0
  g=ZL.eval_accel(alm,pts)
  e=maximum(norm.(eachcol(g.-gref)))
  @printf("RESULT %s mf=%d %s  max|dg|/rms(g_N)=%.2e  /rms(gF)=%.2e  far_field %.1fs Rproj=%.1f Rzero=%.1f\n",case,mf,as,e/rms(gfull),e/rms(gref),dt,info.R_proj,info.R_zero); flush(stdout)
end
