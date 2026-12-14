# slicesdm_extract.jl <snap.jls> <out.h5> -- reduce a run_gas.jl snapshot to the region needed for slice images about the densest gas cell:
# gas leaf cells within SD_RC pc (proper) and DM particles within SD_RP pc, positions as box coords (cells) / proper-pc offsets from the peak (particles),
# DM particle mass = V*rho_bar_m (V includes f_c; see core_profiles.jl).  Gas v in km/s (code v * 100 L (1+z)).  CPU only, one process, ~22 GB RAM.
using Serialization, HDF5, Printf
const RC = parse(Float64, get(ENV, "SD_RC", "900")); const RP = parse(Float64, get(ENV, "SD_RP", "800"))
w1(d) = d - round(d)
snap = deserialize(ARGS[1]); outh5 = ARGS[2]
L = snap.L; h = snap.h; z = snap.z; pcbox = L * 1e6 / h / (1 + z); kms = 100 * L * (1 + z)
cl = snap.cells
function findpeak(cl)
    best = -Inf; cpk = (0.0, 0.0, 0.0); lpk = 0; dxmin = Inf
    for c in cl; dxmin = min(dxmin, c.dx); i = argmax(c.rho); if c.rho[i] > best; best = c.rho[i]; cpk = (Float64(c.X[i]), Float64(c.Y[i]), Float64(c.Z[i])); lpk = c.l; end; end
    return best, cpk, lpk, dxmin
end
best, cpk, lpk, dxmin = findpeak(cl)
@printf("z=%.5f nHmax=%.4e peak %s level %d dxmin=%.3e pc ncells=%d npart=%d\n", z, snap.nHm * best, cpk, lpk, dxmin * pcbox, sum(length(c.X) for c in cl), length(snap.px)); flush(stdout)
function pick_cells(cl, cpk, pcbox, kms, RC)
    X = Float64[]; Y = Float64[]; Z = Float64[]; DX = Float64[]; LV = Int32[]; R = Float32[]; T = Float32[]; H2 = Float32[]; HD = Float32[]; VX = Float32[]; VY = Float32[]; VZ = Float32[]
    for c in cl, i in eachindex(c.X)
        a = w1(Float64(c.X[i]) - cpk[1]); b = w1(Float64(c.Y[i]) - cpk[2]); d = w1(Float64(c.Z[i]) - cpk[3])
        if (a * a + b * b + d * d) * pcbox^2 < RC^2
            push!(X, c.X[i]); push!(Y, c.Y[i]); push!(Z, c.Z[i]); push!(DX, c.dx); push!(LV, c.l); push!(R, c.rho[i]); push!(T, c.T[i]); push!(H2, c.xH2[i]); push!(HD, c.xHD[i])
            push!(VX, c.vx[i] * kms); push!(VY, c.vy[i] * kms); push!(VZ, c.vz[i] * kms)
        end
    end
    return X, Y, Z, DX, LV, R, T, H2, HD, VX, VY, VZ
end
# DM particles: ~1e9 inside 800 pc, so thin by shell with a deterministic hash (kept particle carries mass x s):  r<R1 all, R1<=r<R2 every S2-th, R2<=r<RP every S3-th.
const R1 = parse(Float64, get(ENV, "SD_R1", "40")); const R2 = parse(Float64, get(ENV, "SD_R2", "150")); const S2 = parse(Int, get(ENV, "SD_S2", "8")); const S3 = parse(Int, get(ENV, "SD_S3", "64"))
@inline hsel(i, s) = s == 1 || (((UInt64(i) * 0x9E3779B97F4A7C15) >> 20) % UInt64(s)) == 0
function pick_parts(px, py, pz, cpk, pcbox, RP)
    n = length(px); nt = Threads.nthreads(); parts = [Int[] for _ in 1:nt]; ss = [Int8[] for _ in 1:nt]
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * n ÷ nt + 1; hi = t * n ÷ nt; v = parts[t]; sv = ss[t]
        @inbounds for i in lo:hi
            a = w1(Float64(px[i]) - cpk[1]); b = w1(Float64(py[i]) - cpk[2]); d = w1(Float64(pz[i]) - cpk[3])
            r = sqrt(a * a + b * b + d * d) * pcbox; r >= RP && continue
            st = r < R1 ? 1 : (r < R2 ? S2 : S3)
            hsel(i, st) && (push!(v, i); push!(sv, Int8(st)))
        end
    end
    return reduce(vcat, parts), reduce(vcat, ss)
end
X, Y, Z, DX, LV, R, T, H2, HD, VX, VY, VZ = pick_cells(cl, cpk, pcbox, kms, RC)
cl = nothing; GC.gc()
mfac = snap.Omega_m * 2.775366e11 / h
sel, sst = pick_parts(snap.px, snap.py, snap.pz, cpk, pcbox, RP); println("selected idx ", length(sel)); flush(stdout)
function gather(px, py, pz, V, sel, sst, cpk, pcbox, mfac)
    PX = [w1(Float64(px[i]) - cpk[1]) * pcbox for i in sel]; PY = [w1(Float64(py[i]) - cpk[2]) * pcbox for i in sel]; PZ = [w1(Float64(pz[i]) - cpk[3]) * pcbox for i in sel]
    return PX, PY, PZ, [Float64(V[i]) * mfac * sst[k] for (k, i) in enumerate(sel)]
end
PX, PY, PZ, PM = gather(snap.px, snap.py, snap.pz, snap.V, sel, sst, cpk, pcbox, mfac)
@printf("selected %d cells (levels %d..%d), %d particles (mass %.4g .. %.4g Msun)\n", length(X), minimum(LV), maximum(LV), length(sel), minimum(PM), maximum(PM))
h5open(outh5, "w") do f
    for (k, v) in (("X", X), ("Y", Y), ("Z", Z), ("dx", DX), ("lev", LV), ("rho", R), ("T", T), ("xH2", H2), ("xHD", HD), ("vx", VX), ("vy", VY), ("vz", VZ), ("pxp", PX), ("pyp", PY), ("pzp", PZ), ("pm", PM)); f[k] = v; end
    a = attributes(f)
    a["z"] = z; a["pcbox"] = pcbox; a["nHm"] = snap.nHm; a["nHmax"] = snap.nHm * best; a["fb"] = snap.fb; a["fc"] = snap.fc; a["L"] = L; a["h"] = h; a["cpk"] = collect(cpk); a["dxmin_pc"] = dxmin * pcbox
    a["Mu_msun"] = snap.Omega_m * 2.775366e11 * L^3 / h; a["step"] = snap.step; a["lpk"] = lpk; a["thin"] = [R1, R2, S2, S3, RP]
end
println("wrote ", outh5)
