# conv_analyze.jl  <snap1.jls> [snap2.jls ...]  -- one-line convergence metrics per run_gas.jl leaf-cell snapshot (docs/zoomlpt/reports/collapse_convergence.md).  CPU only.
# FIXED clump definition (all runs and snapshots): clump = the connected set of leaf cells (face/edge/corner touching) with n_H > 1e3 cm^-3 that contains the densest cell (= 'clump B' of baryon_frame.md);
# M_gas = sum f_b rho dx^3; M_BE = 1.18 c_s^3 / (G^1.5 sqrt(rho_edge)), rho_edge = 0.1 rho_max, c_s^2 = kT/(1.22 m_H) with the mass-weighted clump T (as c9d_slices.jl).  A (rho > 0.1 rho_max) is also printed (M_A).
# Core values = the densest cell (n_H, T, x_H2, x_HD) and the mass-weighted mean over the cells with n_H > 0.5 n_H,max.  lamJ/dx: lamJ = sqrt(pi gamma k T /(mu m_H G rho_gas)), gamma = 5/3, mu = 1.22 (neutral molecular-ish);
# minimum over the cells with n_H > 0.01 n_H,max ("core") and over all cells with n_H > 100 ("any").  |v|: gas speed in the run's frame [km/s]: mass-weighted bulk |<v>| and mean speed within 1 / 4 ckpc/h of the peak.
using Serialization, Printf, LinearAlgebra, Statistics
const kB = 1.380649e-16; const mH = 1.6735e-24; const G = 6.674e-8; const Msun = 1.989e33; const XH = 0.76
function analyze(fn)
    snap = deserialize(fn); L = snap.L; box = L * 1000.0; cells = snap.cells
    gx = vcat((c.X for c in cells)...); gy = vcat((c.Y for c in cells)...); gz = vcat((c.Z for c in cells)...); gdx = vcat((fill(c.dx, length(c.X)) for c in cells)...)
    grho = vcat((Float64.(c.rho) for c in cells)...); gT = vcat((Float64.(c.T) for c in cells)...); gh2 = vcat((Float64.(c.xH2) for c in cells)...); ghd = vcat((Float64.(c.xHD) for c in cells)...)
    glev = vcat((fill(c.l, length(c.X)) for c in cells)...)
    kms = 100 * L * (1 + snap.z); vx = vcat((Float64.(c.vx) for c in cells)...) .* kms; vy = vcat((Float64.(c.vy) for c in cells)...) .* kms; vz = vcat((Float64.(c.vz) for c in cells)...) .* kms
    Mu = snap.Omega_m * 2.775366e11 * L^3; gm = snap.fb .* grho .* gdx .^ 3; nH = snap.nHm .* grho; ipk = argmax(grho); rmax = grho[ipk]
    function comp(sel)
    idx = findall(sel); h = maximum(gdx[idx]); bucket = Dict{NTuple{3,Int},Vector{Int}}()
    for n in idx; push!(get!(bucket, (floor(Int, gx[n] / h), floor(Int, gy[n] / h), floor(Int, gz[n] / h)), Int[]), n); end
    seen = Set{Int}([ipk]); stack = [ipk]
    while !isempty(stack)
        n = pop!(stack); b = (floor(Int, gx[n] / h), floor(Int, gy[n] / h), floor(Int, gz[n] / h))
        for di in -1:1, dj in -1:1, dk in -1:1, m in get(bucket, (b[1] + di, b[2] + dj, b[3] + dk), Int[])
            m in seen && continue; t = 1.0001 * (gdx[n] + gdx[m]) / 2
            (abs(gx[n] - gx[m]) <= t && abs(gy[n] - gy[m]) <= t && abs(gz[n] - gz[m]) <= t) && (push!(seen, m); push!(stack, m))
        end
    end
    return collect(seen)
    end
    cn = comp(nH .> 1e3); m = gm[cn]; Mc = sum(m) * Mu / snap.h; Tw = sum(m .* gT[cn]) / sum(m); cs = sqrt(kB * Tw / (1.22 * mH)); MA = sum(gm[comp(grho .> 0.1 * rmax)]) * Mu / snap.h
    MBE = 1.18 * cs^3 / (G^1.5 * sqrt(0.1 * rmax * snap.nHm * mH / XH)) / Msun
    core = findall(nH .> 0.5 * nH[ipk]); mc = gm[core]; mw(f) = sum(mc .* f[core]) / sum(mc)
    # lamJ/dx: dx physical = dx*L/h/(1+z) Mpc; rho_gas physical = rho/mean_b * rho_b,mean(z) = nH/(XH/mH)... use rho = nH mH / XH
    lamJ = sqrt.(π * (5 / 3) * kB .* gT ./ (1.22 * mH * G .* nH .* mH ./ XH)); dxp = gdx .* box .* 1000 / snap.h / (1 + snap.z) * 3.0857e18          # cm
    lj = lamJ ./ dxp; cm_ = findall(nH .> 0.01 * nH[ipk]); an_ = findall(nH .> 100)
    d = sqrt.((gx .- gx[ipk]) .^ 2 .+ (gy .- gy[ipk]) .^ 2 .+ (gz .- gz[ipk]) .^ 2) .* box
    function vstats(r); s = findall(d .<= r); w = gm[s]; vb = [sum(w .* v[s]) / sum(w) for v in (vx, vy, vz)]; return norm(vb), sum(w .* sqrt.(vx[s] .^ 2 .+ vy[s] .^ 2 .+ vz[s] .^ 2)) / sum(w); end
    v1 = vstats(1.0); v4 = vstats(4.0)
    return (; tag = snap.tag, z = snap.z, step = snap.step, nHmax = snap.nHmax, T = gT[ipk], xH2 = gh2[ipk], xHD = ghd[ipk], Tc = mw(gT), xH2c = mw(gh2), xHDc = mw(ghd), nA = length(cn), MA = Mc, MA0 = MA, MBE, ratio = Mc / MBE,
            ljcore = minimum(lj[cm_]), ljany = minimum(lj[an_]), Lpk = glev[ipk], dxpk_pc = gdx[ipk] * box * 1000 / snap.h / (1 + snap.z), vb1 = v1[1], vm1 = v1[2], vb4 = v4[1], vm4 = v4[2], rho10 = snap.core.ρ10)
end
println("file,tag,z,step,nHmax,T_pk,xH2_pk,xHD_pk,T_core,xH2_core,xHD_core,nB,M_B,M_BE,M_over_MBE,lamJdx_core,lamJdx_any,L_pk,dx_pk_pc,vbulk1,vmean1,vbulk4,vmean4,rho10,M_A")
for fn in ARGS
    r = analyze(fn)
    @printf("%s,%s,%.5f,%d,%.4e,%.1f,%.3e,%.3e,%.1f,%.3e,%.3e,%d,%.3e,%.3e,%.3f,%.2f,%.2f,%d,%.4f,%.3f,%.3f,%.3f,%.3f,%.2f,%.3e\n", basename(fn), r.tag, r.z, r.step, r.nHmax, r.T, r.xH2, r.xHD, r.Tc, r.xH2c, r.xHDc, r.nA, r.MA, r.MBE, r.ratio, r.ljcore, r.ljany, r.Lpk, r.dxpk_pc, r.vb1, r.vm1, r.vb4, r.vm4, r.rho10, r.MA0)
end
