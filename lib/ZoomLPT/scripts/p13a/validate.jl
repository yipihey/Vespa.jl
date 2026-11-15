# P13a validation (a) mass function and (b) matching vs FoF at z=20 (and z=30,25 where a catalogue file exists).  julia --project=../p10 validate.jl p10|t4 [patchfile-tag]
include("common.jl")
parname = ARGS[1]; tag = length(ARGS) >= 2 ? ARGS[2] : ""
par = PARENTS[parname]; L = par.L; mp = mpart(par)
fofpath = parname == "p10" ? "/zpool/nvme/data/tabel_scratch/deepzoom/p10/halos_z20.h5" : "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/halos_z20.h5"
fNp = h5open(f -> read(f["Np"]), fofpath, "r"); fq = h5open(f -> read(f["q_c"]), fofpath, "r")
fq = size(fq, 1) == 3 ? fq : permutedims(fq)      # 3 x n
Np_complete = parname == "p10" ? 3824 : 300
fM = fNp .* mp
wrap(d) = d - L * round(d / L)
patchfile = joinpath(OUT, "patches_$(parname)$(tag).h5")
function load_fof(z)
    if z == 20; return fNp, fq; end
    fn = joinpath(OUT, "fof_$(parname)_z$(Int(z)).h5")
    isfile(fn) || return nothing
    h5open(fn, "r") do f; return read(f["Np"]), read(f["q_c"]); end
end
function nearest_within(qc, qlist, rad)         # indices of qlist columns within rad (periodic) of qc
    [j for j in 1:size(qlist, 2) if sqrt(wrap(qc[1] - qlist[1, j])^2 + wrap(qc[2] - qlist[2, j])^2 + wrap(qc[3] - qlist[3, j])^2) < rad]
end
function report_z(z, grp = "z$(Int(z))")
    Npc = z == 20 ? Np_complete : (parname == "p10" ? 524 : 180)
    p = load_patches(patchfile, grp); n = length(p.R)
    println("\n===== $parname $grp z_end=$(Int(z)): $n patches, mp=$mp Msun/h =====")
    pq = p.q; pM = p.M; pN = pM ./ mp
    # (a) mass function, 0.25 dex bins in Np
    println("(a) mass function dn/dlnM ratio patch/FoF  [FoF only at z=20 here]")
    F = load_fof(z); F === nothing && (println("   (no FoF catalogue at this z; patch counts only)"); return nothing)
    fNp, fq = F; fM = fNp .* mp
    edges = 10 .^ (log10(Npc):0.25:log10(maximum(fNp) * 1.3 + 1))
    ratios = Float64[]
    for b in 1:length(edges)-1
        cf = count(x -> edges[b] <= x < edges[b+1], fNp); cp = count(x -> edges[b] <= x < edges[b+1], pN)
        r = cf == 0 ? NaN : cp / cf
        @printf("   Np %9.0f-%9.0f  M %.3g-%.3g  FoF %5d  patch %5d  ratio %.2f\n", edges[b], edges[b+1], edges[b] * mp, edges[b+1] * mp, cf, cp, r)
        cf >= 20 && push!(ratios, r)
    end
    isempty(ratios) || @printf("   bins with >=20 FoF: %d, median ratio %.2f, min %.2f max %.2f\n", length(ratios), median(ratios), minimum(ratios), maximum(ratios))
    # (b) matching, FoF descending in mass, nearest unused patch
    used = falses(n)
    function match(i)
        best = 0; bd = Inf
        for j in 1:n
            used[j] && continue
            d = sqrt(wrap(fq[1, i] - pq[1, j])^2 + wrap(fq[2, i] - pq[2, j])^2 + wrap(fq[3, i] - pq[3, j])^2)
            d < bd && (bd = d; best = j)
        end
        return best, bd
    end
    res = Dict{Int,Any}()
    for i in sortperm(fNp; rev=true)
        fNp[i] < Npc && continue
        j, d = match(i)
        j == 0 && continue
        if d < 1.0 * p.R[j]; used[j] = true; res[i] = (j, d / p.R[j], pM[j] / fM[i], p.zc[j]); else res[i] = (0, d / p.R[j], NaN, NaN); end
    end
    function summarize(name, idxs)
        idxs = filter(i -> haskey(res, i), idxs); isempty(idxs) && return println("   $name: empty")
        m = filter(i -> res[i][1] > 0, idxs)
        @printf("   %-34s n=%3d matched(<1 R_p) %3d = %.0f%%", name, length(idxs), length(m), 100 * length(m) / length(idxs))
        if !isempty(m)
            dq = [res[i][2] for i in m]; mr = [res[i][3] for i in m]
            @printf("  median |dq|/R_p %.2f  mass ratio median %.2f 16-84%% [%.2f, %.2f]  zc median %.1f\n", median(dq), median(mr), quantile(mr, 0.16), quantile(mr, 0.84), median([res[i][4] for i in m]))
        else println() end
    end
    println("(b) matching (FoF Lagrangian centre -> nearest unused patch)")
    byM = sortperm(fNp; rev=true)
    summarize("20 most massive", byM[1:min(20, end)])
    summarize("Np in [300,3000] (all)", [i for i in 1:length(fNp) if 300 <= fNp[i] <= 3000])
    sel2 = [i for i in 1:length(fNp) if 0.5e6 <= fM[i] <= 2e6]
    summarize("M in 0.5-2e6 Msun/h", sel2)
    if parname == "p10"; summarize("all catalogue (Np>=3824)", collect(1:length(fNp))); end
    # mass-ratio trend with mass
    mm = [(fNp[i], res[i][3]) for i in keys(res) if res[i][1] > 0]
    if length(mm) > 10
        x = log10.(first.(mm)); y = log.(last.(mm)); b = cov(x, y) / var(x)
        @printf("   ln(M_patch/M_FoF) slope vs log10 Np: %.3f (mean %.3f)\n", b, mean(y))
    end
    return res
end
for z in (30.0, 25.0, 20.0); report_z(z); end
# first-appearance class agreement (z = 20 FoF halos, Np >= Np_complete): observed = FoF present at 30 / 25 / 20 ; predicted = a patch (same group suffix) present at 30 / 25 / 20
function classes(suffix)
    p20 = load_patches(patchfile, "z20$suffix"); p25 = load_patches(patchfile, "z25$suffix"); p30 = load_patches(patchfile, "z30$suffix")
    F30 = load_fof(30.0); F25 = load_fof(25.0)
    (F30 === nothing || F25 === nothing) && return println("   no FoF at 30/25")
    conf = zeros(Int, 3, 3)       # rows observed (30,25,20), cols predicted
    for i in 1:length(fNp)
        fNp[i] < Np_complete && continue
        Rl = (3 * fNp[i] / 4π)^(1 / 3) * L / par.N
        obs = !isempty(nearest_within(fq[:, i], F30[2][:, F30[1] .>= 32], Rl)) ? 1 : !isempty(nearest_within(fq[:, i], F25[2][:, F25[1] .>= 32], Rl)) ? 2 : 3
        pr = !isempty(nearest_within(fq[:, i], p30.q, Rl)) ? 1 : !isempty(nearest_within(fq[:, i], p25.q, Rl)) ? 2 : 3
        conf[obs, pr] += 1
    end
    @printf("   first-appearance class confusion (rows observed 30/25/20, cols predicted 30/25/20), group suffix '%s':\n", suffix); show(stdout, "text/plain", conf); println()
    @printf("   agreement %.0f%% of %d\n", 100 * sum(conf[i, i] for i in 1:3) / max(sum(conf), 1), sum(conf))
end
println("\n===== (b) z_c first-appearance classes ====="); for suf in ("", "_bs0.84", "_bs0.8"); classes(suf); end
if get(ENV, "BS", "1") == "1"
    for bs in (0.9, 0.84, 0.8, 0.7); report_z(20.0, "z20_bs$(bs)"); end
    for bs in (0.84, 0.8), z in (25.0, 30.0); report_z(z, "z$(Int(z))_bs$(bs)"); end
end
