# Compare finished initial conditions with stored samples of ours: every N/8192-th particle and the means of the species.
#   julia -t 32 --project=../p10 check_ics.jl <directory with ics/ and species/> <reference .h5>            (write a reference: append "write")
using ZoomLPT, HDF5, Serialization, Printf, Statistics, LinearAlgebra
const TOL = 1e-3                                  # rms difference / rms of the field, per level
function samples(dir; m=8192)
    r = Dict{String,Any}()
    h5open(joinpath(dir, "ics", "ics.h5"), "r") do h
        a = HDF5.attributes(h); N = Int(read(a["n"])); r["n"] = N; r["level_count"] = Int64.(read(a["level_count"])); r["q_ref_idx2"] = read(a["q_ref_idx2"])
        I = unique(round.(Int, range(1, N; length=min(m, N)))); r["index"] = I
        r["level"] = Int64[h["level"][i] for i in I]; r["qidx"] = reduce(hcat, [Int64.(h["qidx"][:, i]) for i in I])
    end
    S = deserialize(joinpath(dir, "species", "species.jls")); I = r["index"]
    r["x_dm"] = Float64.(S.xrel_new[:, I]); r["p_dm"] = Float64.(S.prel_new[:, I]); r["v_bc"] = collect(Float64.(S.vbc)); r["d_b"] = collect(Float64.(S.db_shift))
    ic = ZoomLPT.read_deep_zoom_ics(joinpath(dir, "ics", "ics.h5")); r["x_m"] = Float64.(ic.xrel[:, I]); r["p_m"] = Float64.(ic.prel[:, I]); r["q"] = Float64.(ic.q[:, I])
    return r
end
function main(dir, ref, write_ref)
    A = samples(dir)
    if write_ref; h5open(h -> foreach(k -> h[k] = A[k], sort!(collect(keys(A)))), ref, "w"); println("REFERENCE WRITTEN: ", ref); return true; end
    B = h5open(h -> Dict{String,Any}(k => read(h[k]) for k in keys(h)), ref, "r"); ok = true
    for k in ("n", "level_count", "q_ref_idx2", "level", "qidx"); e = A[k] == B[k]; ok &= e; @printf("%-12s %s\n", k, e ? "identical" : "DIFFERENT"); end
    ok || (println("ICS DIFFER: other particle layout"); return false)
    for k in ("v_bc", "d_b"); e = norm(A[k] - B[k]) / norm(B[k]); ok &= e < TOL; @printf("%-12s %s  relative difference %.2e\n", k, string(A[k]), e); end
    println("rms difference / rms, per level: displacement and momentum of the total matter (m) and of the dark matter (dm)")
    for l in unique(B["level"]); s = findall(==(l), B["level"]); length(s) < 2 && continue
        e = map((("x_m", true), ("p_m", false), ("x_dm", true), ("p_dm", false))) do (k, isx)
            b = isx ? B[k][:, s] .- B["q"][:, s] : B[k][:, s]; sqrt(sum(abs2, A[k][:, s] .- B[k][:, s]) / sum(abs2, b)); end
        ok &= all(<(TOL), e); @printf("  L%d %5d samples  x_m %.1e  p_m %.1e  x_dm %.1e  p_dm %.1e\n", l, length(s), e...)
    end
    println(ok ? "ICS AGREE with the stored reference (tolerance $TOL)" : "ICS DIFFER"); return ok
end
exit(main(ARGS[1], ARGS[2], length(ARGS) > 2 && ARGS[3] == "write") ? 0 : 1)
