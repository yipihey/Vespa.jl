include(joinpath(@__DIR__, "load.jl"))
using ZoomLPT: growth_D
bg, lt = load_lin()
println("z range ", lin_zrange(lt), " na=", length(lt.lna), " kmax c ", lin_kmax(lt,:c), " b ", lin_kmax(lt,:b))
for a in (1/1001, 1/101, 1/31, 1.0)
    @printf("a=%.5f E=%.6f  Epure=%.6f (matter+L)\n", a, lin_E(bg,a), sqrt(0.3085/a^3+1-0.3085))
end
# check extension continuity and ODE vs CLASS at k=1e3,1e4
for k in (1e2,1e3,5e3,1e4)
  r = [lin_T(lt,:c,k,a)/lin_T(lt,:c,k,1/1001) for a in (1/101,1/31)]
  @printf("k=%g g(z=100)=%.5f g(z=30)=%.5f  dlnT(z=1000)=%.4f\n", k, r[1], r[2], lin_dlnT(lt,:c,k,1/1001))
end
for k in (1.1e4, 1e5, 1e7)
  @printf("ext k=%g g(30)=%.5f T(z30)=%.4e\n", k, lin_T(lt,:c,k,1/31)/lin_T(lt,:c,k,1/1001), lin_T(lt,:c,k,1/31))
end
