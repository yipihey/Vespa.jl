using ZoomLPT, Printf
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
bg, lt = load_lin13()
dn = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/species/noise25"
io = open(joinpath(dn, "tf1.bin")); hd = Vector{Float64}(undef, 3); read!(io, hd); n = Int(hd[3]); t = Vector{Float64}(undef, n); read!(io, t); close(io)
println("hdr ", hd, " T[1]=", t[1], " T[end]=", t[end])
a0 = 1/201; h = 0.67742; As = 2.1064e-9; ns = 0.96822
Din = ZoomLPT.lcdm_growth_ratio(200.0; Om=0.3099)
for k in (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 5000.0)
    u = log(k); x = (u - hd[1]) / ((hd[2]-hd[1])/(n-1)); i0 = floor(Int, x); f = x - i0
    Tm = exp((1-f)*log(t[i0+1]) + f*log(t[i0+2]))
    dR = As * (k*h/0.05)^(ns-1); amp = lin_T(lt, :m, k, a0)
    Ta = sqrt(2π^2/k^3*dR) * amp
    @printf("k=%8.3g  tf1=%.5e analytic=%.5e  ratio tf1/analytic = %.6f   (1/Din=%.6f)  dc/dm=%.4f db/dm=%.4f Gc/dc=%.4e Gb/Gc=%.4f\n", k, Tm, Ta, Tm/Ta, 1/Din, lin_T(lt,:c,k,a0)/amp, lin_T(lt,:b,k,a0)/amp,
            -lin_theta(lt,:c,k,a0)/lin_T(lt,:c,k,a0), lin_theta(lt,:b,k,a0)/lin_theta(lt,:c,k,a0))
end
