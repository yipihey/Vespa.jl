# P13c task 1c: predicted infall (Lagrangian) region of the chosen target.  Same truncated-2LPT predictor as PeakPatch.predict_infall, applied to a 256^3 sub-cube of the
# (non-periodic) search patch around the target, PLUS a linear external-tide displacement  psi_ext = -(T_full(q_c) - T_cube(q_c)) (q - q_c)  where T_full is the stored DeepDisp
# tide (includes the outside tide) and T_cube the tide of the periodic sub-cube delta alone (their difference is smooth over the cube).  Library function unchanged.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 infall13c.jl
using ZoomLPT, CUDA, StreamFFT, HDF5, Printf, Statistics, LinearAlgebra, TOML
const ZL = ZoomLPT; const PP = ZL.PeakPatch; const DD = ZL.DeepDisp
const OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
logio = open(joinpath(OUT, "infall13c.log"), "w"); say(args...) = (s = string(args...); println(s); println(logio, s); flush(logio))
tg = TOML.parsefile(joinpath(OUT, "target13c.toml")); dx = 2.0^-9; n = 256
qc_crop = Float64.(tg["q_crop_hMpc"]); Rp = tg["R_p_hMpc"]; Zend = 15.0
bg, lt = load_lin13(); a_s = 1 / 201.0; Dm = 0.00633891; RL0 = rl_of_mass(1e6)
lna = collect(range(log(a_s), 0.0; length = 240)); keff = 2.5 / RL0
growth = PP.GrowthTable(lna, [log(Dm * ZL.lin_T(lt, :m, keff, exp(l)) / ZL.lin_T(lt, :m, keff, a_s)) for l in lna])
D = PP.growth_at(growth, Zend)
cell_c = qc_crop ./ dx                       # continuous crop-cell coordinate
c0 = clamp.(round.(Int, cell_c) .- n ÷ 2, 0, 1024 - n)       # 0-based crop index of the cube's first cell
say(@sprintf("target q_crop = %s Mpc/h = cell %s ; cube cells %s .. %s ; R_p = %.3f kpc/h = %.2f cells ; D_eff(z_end=%g) = %.5f", string(qc_crop), string(round.(cell_c, digits = 2)), string(c0), string(c0 .+ n .- 1), Rp * 1e3, Rp / dx, Zend, D))
src = "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/search1024/search_patch.h5"
sl = (c0[1]+2:c0[1]+n+1, c0[2]+2:c0[2]+n+1, c0[3]+1:c0[3]+n)       # file indices (the crop skipped cell 1 in x and y)
δ, Tf = h5open(src, "r") do f
    (Float64.(f["delta"][sl...]), cat([Float64.(f[nm][sl...]) for nm in ("T11", "T22", "T33", "T12", "T13", "T23")]...; dims = 4))
end
Lc = n * dx; qc = (cell_c .- c0) .* dx            # centre in the cube frame [0, Lc)
say(@sprintf("cube mean delta(D=1) = %.3f, rms = %.3f", mean(δ), std(δ)))
eng = StreamFFT.Engine(Float32; budget = Int(20 * 2^30)); 
ψu, Tu, _, _ = DD.with_engine(eng) do; DD.solve_periodic(δ, Lc; filter = nothing); end
# sign check: d psi_x / dx (finite difference) vs -T11
i0 = round.(Int, qc ./ dx .+ 0.5); i0 = clamp.(i0, 3, n - 2)
dpsi = (ψu[i0[1]+1, i0[2], i0[3], 1] - ψu[i0[1]-1, i0[2], i0[3], 1]) / (2dx)
say(@sprintf("sign check at the centre cell: d psi_x/dx = %.4f   -T_cube,11 = %.4f   (psi = -grad Phi => dpsi/dq = -T)", dpsi, -Tu[i0..., 1]))
ic = Tuple(i0); 
sym(T6) = [T6[1] T6[4] T6[5]; T6[4] T6[2] T6[6]; T6[5] T6[6] T6[3]]
Text = sym([Tf[ic..., q] - Tu[ic..., q] for q in 1:6])
# smoothness of the difference over +-R_p
dd = [norm(sym([Tf[ic[1]+a, ic[2]+b, ic[3]+c, q] - Tu[ic[1]+a, ic[2]+b, ic[3]+c, q] for q in 1:6]) - Text) for a in (-6, 0, 6), b in (-6, 0, 6), c in (-6, 0, 6)]
say(@sprintf("external tide T_ext (D=1 units): eigenvalues %s, trace %.3f, |T_ext| = %.3f ; variation over +-6 cells: max %.3f ; local T_full at centre eigenvalues %s",
             string(round.(eigvals(Symmetric(Text)), digits = 3)), tr(Text), norm(Text), maximum(dd), string(round.(eigvals(Symmetric(sym([Tf[ic..., q] for q in 1:6]))), digits = 3))))
function predict(order, Rs_frac, region_factor, use_ext; rE_frac = 0.178, core_frac = 0.5)
    hc = dx; Rs = Rs_frac * Rp; filt = k -> exp(-0.5 * (k * Rs)^2)
    ψ, _, ψ2, _ = DD.with_engine(eng) do; DD.solve_periodic(δ, Lc; filter = filt); end
    function disp(i, j, k)
        d = ntuple(m -> D * ψ[i, j, k, m] + (order >= 2 ? D^2 * ψ2[i, j, k, m] : 0.0), 3)
        if use_ext
            qq = ((i - 0.5) * hc - qc[1], (j - 0.5) * hc - qc[2], (k - 0.5) * hc - qc[3])
            d = ntuple(m -> d[m] - D * (Text[m, 1] * qq[1] + Text[m, 2] * qq[2] + Text[m, 3] * qq[3]), 3)
        end
        return d
    end
    xc = zeros(3); ncore = 0; rc = ceil(Int, core_frac * Rp / hc) + 1; cc = ntuple(d -> floor(Int, qc[d] / hc), 3)
    for dk in -rc:rc, dj in -rc:rc, di in -rc:rc
        i = cc[1] + di + 1; j = cc[2] + dj + 1; k = cc[3] + dk + 1
        qq = ((i - 0.5) * hc - qc[1], (j - 0.5) * hc - qc[2], (k - 0.5) * hc - qc[3])
        qq[1]^2 + qq[2]^2 + qq[3]^2 <= (core_frac * Rp)^2 || continue
        dsp = disp(i, j, k); for d in 1:3; xc[d] += qq[d] + dsp[d]; end; ncore += 1
    end
    xc ./= ncore; rsel = region_factor * rE_frac * Rp
    locks = [(Int[], Float64[], Float64[], Float64[], Float64[]) for _ in 1:n]
    Threads.@threads for k in 1:n
        lk = locks[k]
        for j in 1:n, i in 1:n
            q1 = (i - 0.5) * hc - qc[1]; q2 = (j - 0.5) * hc - qc[2]; q3 = (k - 0.5) * hc - qc[3]
            dsp = disp(i, j, k); x1 = q1 + dsp[1] - xc[1]; x2 = q2 + dsp[2] - xc[2]; x3 = q3 + dsp[3] - xc[3]
            if x1 * x1 + x2 * x2 + x3 * x3 < rsel^2; push!(lk[1], i + n * (j - 1) + n * n * (k - 1)); push!(lk[2], q1); push!(lk[3], q2); push!(lk[4], q3); end
        end
    end
    idx = reduce(vcat, [l[1] for l in locks]); qrel = vcat(reduce(vcat, [l[2] for l in locks])', reduce(vcat, [l[3] for l in locks])', reduce(vcat, [l[4] for l in locks])')
    return (; idx, qrel, xc, rsel)
end
function summ(p, label)
    r = vec(sqrt.(sum(abs2, p.qrel; dims = 1))); c = p.qrel .- mean(p.qrel; dims = 2); ev = eigvals(Symmetric(c * c' / size(p.qrel, 2)))
    m = length(r) * RHO_M * dx^3 / H13
    say(@sprintf("%-34s cells %7d  mass %.3e Msun  |q|[kpc/h] p50 %.2f p90 %.2f p99 %.2f max %.2f  (R_p units p99 %.2f)  semi-axes sqrt(5 eig) [kpc/h] %.1f %.1f %.1f ; centre offset <q> = %s kpc/h",
                 label, length(r), m, quantile(r, 0.5) * 1e3, quantile(r, 0.9) * 1e3, quantile(r, 0.99) * 1e3, maximum(r) * 1e3, quantile(r, 0.99) / Rp, (sqrt.(5 .* reverse(ev)) .* 1e3)..., string(round.(vec(mean(p.qrel; dims = 2)) .* 1e3, digits = 2))))
    r
end
res = Dict()
for (order, rf, ext) in ((2, 3.0, true), (2, 3.0, false), (1, 3.0, true), (2, 2.0, true), (2, 4.0, true))
    p = predict(order, 0.1, rf, ext); res[(order, rf, ext)] = p
    summ(p, "order $order, region_factor $rf, ext tide $ext")
end
p = res[(2, 3.0, true)]
h5open(joinpath(OUT, "infall13c.h5"), "w") do f
    f["qrel"] = Float32.(p.qrel); f["idx_cube"] = Int32.(p.idx)
    a = HDF5.attributes(f); a["Rp"] = Rp; a["c0"] = c0; a["qc_cube"] = qc; a["q_crop"] = qc_crop; a["cube_n"] = n; a["dx"] = dx; a["D_zend"] = D; a["Text"] = vec(Text); a["note"] = "order 2, region_factor 3, external tide on; qrel = q - q_c [h^-1 Mpc]"
end
r = vec(sqrt.(sum(abs2, p.qrel; dims = 1)))
open(joinpath(OUT, "infall13c.toml"), "w") do io
    TOML.print(io, Dict("n_cells" => length(r), "p50" => quantile(r, 0.5), "p90" => quantile(r, 0.9), "p99" => quantile(r, 0.99), "max" => maximum(r), "Rp" => Rp, "mass_Msun" => length(r) * RHO_M * dx^3 / H13))
end
