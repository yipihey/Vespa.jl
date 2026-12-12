# core_profiles.jl <out_dir> <snap.jls> [...] -- spherically averaged gas/DM profiles about (a) the densest cell and (b) the gas centre of mass within RC pc (iterated), per run_gas.jl leaf-cell snapshot.
# Output <out_dir>/<run>__<snapname>__{peak,com}.csv (per log-r bin, proper pc) + header line "# key=val ..." with z, nHmax, dxmin_pc, centre offset.  CPU only; see collapse_convergence.md section 9.
# Columns: r_lo,r_hi,r_mid (pc, proper), nH (shell mean = shell gas mass/shell volume), T, xH2, vr (km/s, + = outflow, mass-weighted, bulk of gas within RB pc subtracted), vrot (|<rhat x v>|), vt_rms, cs (isothermal,
# mu=1.22, from shell T), Mgas_in, Mdm_in (Msun, enclosed within r_hi), ncell.  Bins thinner than 2 finest dx at the peak are masked later in python (dxmin_pc is in the header).
using Serialization, Printf, LinearAlgebra
const kB = 1.380649e-16; const mH = 1.6735e-24; const Gc = 6.674e-8; const Msun = 1.989e33; const XH = 0.76
const RC = parse(Float64, get(ENV, "CP_RC", "1.0")); const RB = parse(Float64, get(ENV, "CP_RB", "0.5"))   # pc proper
w1(d) = d - round(d)
function run1(fn, outdir)
    s = deserialize(fn); L = s.L; h = s.h; z = s.z; pcbox = L * 1e6 / h / (1 + z)        # proper pc per unit box
    cl = s.cells; n = sum(length(c.X) for c in cl)
    X = Vector{Float64}(undef, n); Y = similar(X); Z = similar(X); DX = similar(X); R = similar(X); TT = similar(X); H2 = similar(X); VX = similar(X); VY = similar(X); VZ = similar(X)
    kms = 100 * L * (1 + z); j = 0
    for c in cl, i in eachindex(c.X); j += 1
        X[j] = c.X[i]; Y[j] = c.Y[i]; Z[j] = c.Z[i]; DX[j] = c.dx; R[j] = c.rho[i]; TT[j] = c.T[i]; H2[j] = c.xH2[i]; VX[j] = c.vx[i] * kms; VY[j] = c.vy[i] * kms; VZ[j] = c.vz[i] * kms
    end
    cl = nothing
    Mu = s.Omega_m * 2.775366e11 * L^3 / h; gm = s.fb .* R .* DX .^ 3 .* Mu               # Msun
    ipk = argmax(R); cpk = (X[ipk], Y[ipk], Z[ipk]); dxmin_pc = minimum(DX) * pcbox
    px = Float64.(s.px); py = Float64.(s.py); pz = Float64.(s.pz); mdm = Float64.(s.V) .* (s.Omega_m * 2.775366e11 / h)    # DM mass = V rho_bar_m
    function dists(c, x, y, z_); [sqrt(w1(x[i] - c[1])^2 + w1(y[i] - c[2])^2 + w1(z_[i] - c[3])^2) for i in eachindex(x)] .* pcbox; end
    edges = 10 .^ range(parse(Float64, get(ENV, "CP_LOGRMIN", "-2.5")), 3.6, step = 1 / 12); nb = length(edges) - 1
    for (name, c0) in (("peak", cpk), ("com", nothing))
        (name == "peak" && get(ENV, "CP_SKIPPEAK", "0") == "1") && continue
        (name == "com" && get(ENV, "CP_SKIPCOM", "0") == "1") && continue
        c = c0
        if c === nothing
            c = collect(cpk)
            for it in 1:8
                d = sqrt.(w1.(X .- c[1]) .^ 2 .+ w1.(Y .- c[2]) .^ 2 .+ w1.(Z .- c[3]) .^ 2) .* pcbox; m = findall(d .< RC); w = gm[m]
                c = [c[1] + sum(w .* w1.(X[m] .- c[1])) / sum(w), c[2] + sum(w .* w1.(Y[m] .- c[2])) / sum(w), c[3] + sum(w .* w1.(Z[m] .- c[3])) / sum(w)]
            end
        end
        dX = w1.(X .- c[1]) .* pcbox; dY = w1.(Y .- c[2]) .* pcbox; dZ = w1.(Z .- c[3]) .* pcbox; r = sqrt.(dX .^ 2 .+ dY .^ 2 .+ dZ .^ 2)
        sb = findall(r .< RB); isempty(sb) && (sb = [argmin(r)]); wb = gm[sb]; vb = (sum(wb .* VX[sb]) / sum(wb), sum(wb .* VY[sb]) / sum(wb), sum(wb .* VZ[sb]) / sum(wb))
        rd = dists(c, px, py, pz)
        bi = [clamp(searchsortedlast(edges, r[i]), 0, nb + 1) for i in eachindex(r)]
        M = zeros(nb); MT = zeros(nb); MH = zeros(nb); MVR = zeros(nb); MVT2 = zeros(nb); N = zeros(Int, nb); Rho = zeros(nb); Rx = zeros(nb); Ry = zeros(nb); Rz = zeros(nb)
        for i in eachindex(r)
            b = bi[i]; (1 <= b <= nb) || continue; rr = max(r[i], 1e-12); ux, uy, uz = dX[i] / rr, dY[i] / rr, dZ[i] / rr
            vx, vy, vz = VX[i] - vb[1], VY[i] - vb[2], VZ[i] - vb[3]; vr = vx * ux + vy * uy + vz * uz; m = gm[i]
            M[b] += m; MT[b] += m * TT[i]; MH[b] += m * H2[i]; MVR[b] += m * vr; MVT2[b] += m * (vx^2 + vy^2 + vz^2 - vr^2); N[b] += 1; Rho[b] += R[i] * DX[i]^3
            Rx[b] += m * (uy * vz - uz * vy); Ry[b] += m * (uz * vx - ux * vz); Rz[b] += m * (ux * vy - uy * vx)
        end
        # enclosed masses at edges (cell / particle centres)
        o = sortperm(r); cm = cumsum(gm[o]); rs = r[o]; od = sortperm(rd); cdm = cumsum(mdm[od]); rds = rd[od]
        enc(cs_, rs_, x) = (k = searchsortedlast(rs_, x); k == 0 ? 0.0 : cs_[k])
        mkpath(outdir); tag = basename(dirname(fn)) * "__" * replace(basename(fn), ".jls" => "") * "__" * name * (name == "com" ? string(RC) : "")
        open(joinpath(outdir, tag * ".csv"), "w") do io
            @printf(io, "# z=%.5f nHmax=%.4e dxmin_pc=%.5f off_pc=%.5f vb=%.3f,%.3f,%.3f RC=%.2f RB=%.2f step=%d\n", z, s.nHmax, dxmin_pc, norm(collect(c) .- collect(cpk)) * pcbox, vb..., RC, RB, s.step)
            println(io, "r_lo,r_hi,r_mid,nH,T,xH2,vr,vrot,vt_rms,cs,Mgas_in,Mdm_in,ncell")
            for b in 1:nb
                M[b] > 0 || continue; Vsh = (4π / 3) * (edges[b+1]^3 - edges[b]^3) / pcbox^3; nHs = s.nHm * Rho[b] / Vsh; Tm = MT[b] / M[b]
                @printf(io, "%.5e,%.5e,%.5e,%.5e,%.2f,%.4e,%.4f,%.4f,%.4f,%.4f,%.5e,%.5e,%d\n", edges[b], edges[b+1], sqrt(edges[b] * edges[b+1]), nHs, Tm, MH[b] / M[b], MVR[b] / M[b],
                        norm((Rx[b], Ry[b], Rz[b])) / M[b], sqrt(MVT2[b] / M[b]), sqrt(kB * Tm / (1.22 * mH)) / 1e5, enc(cm, rs, edges[b+1]), enc(cdm, rds, edges[b+1]), N[b])
            end
        end
        @printf("%s %s z=%.4f nHmax=%.3e dxmin=%.4f pc off=%.4f pc\n", basename(dirname(fn)), name, z, s.nHmax, dxmin_pc, norm(collect(c) .- collect(cpk)) * pcbox); flush(stdout)
    end
end
out = ARGS[1]; for fn in ARGS[2:end]; run1(fn, out); GC.gc(); end
println("===== EXIT 0 =====")
