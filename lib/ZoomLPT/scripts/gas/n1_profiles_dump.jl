# NB V is in (Mpc/h)^3 (=> *1e9 to (kpc/h)^3), DM mass = V rho_bar_m.
# n1_profiles_dump.jl <out.h5> <members.i32> <snap1.jls> ...  (n1: centre = mean position of the FIXED particle set `members` = the R200 members of the final n_H=1e6 minihalo, i.e. the object is followed back in z)
# (from t3_profiles_dump.jl) <out.h5> <snap1.jls> [snap2.jls ...] : spherically averaged rho_DM(r), rho_gas(r) (units of mean-matter density) around the densest tier-0-region gas cell
# (snap.cpeak) of each snapshot, + DM-centre offset, R200m (same finder as c9d_slices.jl), finest cell size.  Tier-weighting: DM uses V (tier mass), ALL tiers (a tier-0-only cut undercounts);
# particles (V <= 1.5 Vmin) are counted, outside it all tiers.  Gas: sum(rho dx^3)/sum(dx^3) over leaf cells in each shell (cell-centre radius).  CPU only.
using Serialization, HDF5, LinearAlgebra, Printf
h5open(ARGS[1], "w") do f
  MEM = Int.(reinterpret(Int32, read(ARGS[2]))) .+ 1
  for fn in ARGS[3:end]
    s = deserialize(fn); L = s.L; kb = L * 1000.0; cp = collect(s.cpeak)
    px, py, pz, Vp = Float64.(s.px), Float64.(s.py), Float64.(s.pz), Float64.(s.V); Vall = Vp ./ s.fc; Vmin = minimum(Vp)
    function shrink(c, r0, w; nmin = 200)
        r = r0
        while true
            m = (px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2 .< r^2
            count(m) < nmin && return c
            c = [sum(w[m] .* p[m]) / sum(w[m]) for p in (px, py, pz)]; r *= 0.9
        end
    end
    cp = [sum(p[MEM]) / length(MEM) for p in (px, py, pz)]; cdm = shrink(cp, 0.0005, Vall)
    dp = sqrt.((px .- cdm[1]) .^ 2 .+ (py .- cdm[2]) .^ 2 .+ (pz .- cdm[3]) .^ 2); o = sortperm(dp); dsr = dp[o]; cmm = cumsum(Vall[o]) ./ L^3
    rr = (cmm ./ (4π / 3 .* max.(dsr, 1e-12) .^ 3))[201:end]; j0 = findfirst(>=(200.0), rr); R200 = NaN
    if j0 !== nothing; bel = findfirst(<(200.0), rr[j0:end]); R200 = dsr[200 + j0 + (bel === nothing ? length(rr) - j0 : bel - 2)] * kb; end
    # DM profile about cp (periodic wrap)
    w1(x, c) = (d = x - c; d - round(d)); rp = [sqrt(w1(px[i], cp[1])^2 + w1(py[i], cp[2])^2 + w1(pz[i], cp[3])^2) for i in eachindex(px)] .* kb
    Rreg = s.region.radius * kb; keep = trues(length(Vp))   # ALL tiers, V-mass weighted: a tier-0-only cut undercounts (z=100: 0.66 vs 0.87 within 10 ckpc/h)
    dxmin = isempty(s.cells) ? NaN : minimum(c.dx for c in s.cells) * kb
    lo = isnan(dxmin) ? 0.003 : dxmin; edges = 10 .^ range(log10(lo), log10(10.0), length = 41)
    mD = zeros(40); nD = zeros(Int, 40); mG = zeros(40); vG = zeros(40); nG = zeros(Int, 40)
    for i in eachindex(px); keep[i] || continue; b = searchsortedlast(edges, rp[i]); (1 <= b <= 40) && (mD[b] += Vp[i]; nD[b] += 1); end
    for c in s.cells, i in eachindex(c.X)
        r = sqrt(w1(c.X[i], cp[1])^2 + w1(c.Y[i], cp[2])^2 + w1(c.Z[i], cp[3])^2) * kb; b = searchsortedlast(edges, r)
        (1 <= b <= 40) && (v = (c.dx * kb)^3; mG[b] += c.rho[i] * s.fb * v; vG[b] += v; nG[b] += 1)
    end
    shellV = [(4π / 3) * (edges[b+1]^3 - edges[b]^3) for b in 1:40]
    g = create_group(f, replace(basename(fn), ".jls" => "") * "_" * basename(dirname(fn)))
    g["edges"] = edges; g["rhoDM"] = mD .* 1e9 ./ shellV; g["nDM"] = nD; g["rhoGas"] = [vG[b] > 0 ? mG[b] / vG[b] : NaN for b in 1:40]; g["nGas"] = nG
    a = attributes(g); a["z"] = s.z; a["R200"] = R200; a["dmoff"] = norm(cdm .- cp) * kb; a["dxmin"] = dxmin; a["fb"] = s.fb; a["fc"] = s.fc; a["region_R"] = Rreg; a["nHmax"] = s.nHmax
    @printf("%s z=%.3f R200=%.3f dmoff=%.3f dxmin=%.4f nDM=%d nGas=%d\n", fn, s.z, R200, norm(cdm .- cp) * kb, dxmin, sum(nD), sum(nG))
  end
end
