# H1: PM growth deficit spectrum. Parent alone (periodic PM, 2LPT ICs at a=0.02, 160 steps) vs exact 3LPT displacement at D=1,
# per |k| shell: ratio R(k) = <Re(conj(Ψ̂_exact) d̂_PM)> / <|Ψ̂_exact|²>, with and without CIC deconvolution.
include(joinpath(@__DIR__, "t1bc_lib.jl"))
const OUT = joinpath(@__DIR__, "..", "..", "..", "..", "reports", "zoomlpt")
Np = 64; L = 64.0; Ωm = parse(Float64, get(ENV, "OM", "0.31")); SIG = parse(Float64, get(ENV, "SIG", "0.04"))
BAND = get(ENV, "BAND", "0") == "1"
NST = parse(Int, get(ENV, "NSTEPS", "160"))
δ = gaussian_delta(Np, 1.0, SIG, 11; kcut_h = BAND ? 0.3 : Inf)
f = ZL.linear_field(δ; L)
sh = ZL.lpt_shapes(f; order = 3, k_c = Inf)
Ψ = zeros(3, Np^3)    # exact 3LPT displacement at D = 1, element order
for n in 1:3
    P = reshape(sh.psi[n], :, 3)
    for c in 1:3; Ψ[c, :] .+= P[:, c] .* L; end      # shapes are in units of L? check by comparing with parent_ics below
end
ics = ZL.parent_ics(f; a_start = 0.02, Omega_m = Ωm, order = 2)
q = ZL.lattice(Np, L)
Dst = ZL.growth_D(0.02; Ωm)
Ψ1chk = (ics[1] .- q) ./ Dst           # ≈ ψ1 (+Dψ2)
scale = sqrt(sum(abs2, Ψ1chk)) / sqrt(sum(abs2, Ψ ))
Ψ .*= (abs(scale - 1) < 0.2 ? 1.0 : scale)            # units guard
a_list = exp.(range(log(0.02), 0.0; length = NST + 1))
kf = 2π / L
function shells(d, Ψ)
    out = Dict{Int,Vector{Float64}}()
    num = zeros(Np ÷ 2 + 1); den = zeros(Np ÷ 2 + 1); cnt = zeros(Int, Np ÷ 2 + 1)
    for c in 1:3
        a = rfft(reshape(Ψ[c, :], Np, Np, Np)); b = rfft(reshape(d[c, :], Np, Np, Np))
        for kz in 0:Np-1, ky in 0:Np-1, kx in 0:Np÷2
            kk(i) = (i <= Np ÷ 2 ? i : i - Np)
            kmag = sqrt(kk(kx)^2 + kk(ky)^2 + kk(kz)^2)
            b0 = round(Int, kmag)
            (kmag == 0 || b0 > Np ÷ 2) && continue
            w = kx == 0 || kx == Np ÷ 2 ? 1.0 : 2.0
            num[b0+1] += w * real(conj(a[kx+1, ky+1, kz+1]) * b[kx+1, ky+1, kz+1])
            den[b0+1] += w * abs2(a[kx+1, ky+1, kz+1]); cnt[b0+1] += 1
        end
    end
    return num ./ max.(den, eps()), den
end
res = Dict()
for dec in (BAND ? (:ha,) : (false, true, :ha))
    sim = ZL.PMSim(; mode = :periodic, N = Np, h = 1.0, Ωm, x = copy(ics[1]), p = copy(ics[2]), V = copy(ics[3]), a = 0.02,
                   deconvolve = (dec === true), operator = (dec === :ha ? :pcs_spectral : :cic_fd4))
    ZL.run!(sim, a_list[2:end])
    d = sim.x .- q; d .-= L .* round.(d ./ L)            # wrapped displacement
    r, den = shells(d, Ψ)
    res[dec] = r
end
_, den = shells(Ψ, Ψ)
!BAND && open(joinpath(OUT, "T1bc_growth_spectrum.csv"), "w") do io
    println(io, "k_shell,k_h,power_weight,ratio_plain,ratio_deconv,ratio_pmha")
    for b in 1:Np÷2
        println(io, join([b, b * kf, den[b+1] / sum(den), res[false][b+1], res[true][b+1], res[:ha][b+1]], ","))
    end
end
@printf("%5s %8s %10s %12s %12s %14s\n", "shell", "k h", "power frac", "PM/exact", "PM(deconv)", "PM-HA")
for b in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 31)
    @printf("%5d %8.3f %10.3e %12.5f %12.5f %14.8f\n", b, b * kf, den[b+1] / sum(den), get(res, false, res[:ha])[b+1], get(res, true, res[:ha])[b+1], res[:ha][b+1])
end
tot(r) = sum(den[2:Np÷2+1] .* (1 .- r[2:Np÷2+1]) .^ 2) / sum(den)
BAND || @printf("power-weighted rms deficit: plain %.4f  deconv %.4f  PM-HA %.5f\n", sqrt(tot(res[false])), sqrt(tot(res[true])), sqrt(tot(res[:ha])))
println("populated shells (power fraction > 1e-9): max |ratio-1| = ", maximum(abs(res[:ha][b+1] - 1) for b in 1:Np÷2 if den[b+1] / sum(den) > 1e-9), "  ; shells 1-3: ", [round(res[:ha][b+1] - 1; sigdigits = 3) for b in 1:3])
