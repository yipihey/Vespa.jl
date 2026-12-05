# Cross-level internal gate for ICs without a dense reference (L29): particles of the same lattice cell (same level, same q) in two block-local runs of DIFFERENT particle level (e.g. l28bl_c as the
# reference, l29bl_prod as the new set) carry the same noise and the same law, so their displacements / momenta must agree up to the physical content that the finer run adds (<= ~1e-3 of rms) and a
# per-level rigid offset (frame).   julia -t 8 --project=../p10 l29_gate.jl <run_ref.toml> <run_new.toml> [out.txt] [max sample per level = 4000000]
using ZoomLPT, TOML, Statistics, Printf, Random
const ZL = ZoomLPT; cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); out = length(ARGS) >= 3 ? open(ARGS[3], "w") : devnull; NS = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 4_000_000
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"]); L = 16384.0
lg("ref ", size(A.q, 2), " particles (levelmax ", maximum(A.level), "), new ", size(B.q, 2), " particles (levelmax ", maximum(B.level), ")")
pk(q, dx) = hash((floor(Int, q[1] / dx + 0.5), floor(Int, q[2] / dx + 0.5), floor(Int, q[3] / dx + 0.5)))
Random.seed!(7); qs = (0.5, 0.9, 0.99, 0.999); bad = false
for l in sort(collect(intersect(unique(A.level), unique(B.level))))
    idB = findall(==(l), B.level); idA = findall(==(l), A.level); dx = L / 2.0^l
    length(idB) > NS && (idB = sort!(randperm(length(idB))[1:NS]) |> s -> idB[s])
    tab = Dict{UInt64,Int}(); for j in idB; tab[pk(view(B.q, :, j), dx)] = j; end
    pa = Int[]; pb = Int[]; lock_ = ReentrantLock(); ch = Iterators.partition(idA, 1 << 20) |> collect
    Threads.@threads for c in ch
        la = Int[]; lb = Int[]
        for i in c; j = get(tab, pk(view(A.q, :, i), dx), 0); j > 0 && (push!(la, i); push!(lb, j)); end
        lock(lock_) do; append!(pa, la); append!(pb, lb); end
    end
    length(pa) < 1000 && (lg(@sprintf("level %2d: %d matched (ref %d, new sample %d): skipped", l, length(pa), length(idA), length(idB))); continue)
    dA = A.xrel[:, pa] .- A.q[:, pa]; dB = B.xrel[:, pb] .- B.q[:, pb]; d = dB .- dA; off = vec(mean(d; dims=2)); d0 = d .- off
    r = sqrt(mean(abs2, d0)) / sqrt(mean(abs2, dA .- vec(mean(dA; dims=2)))); a = sort(vec(sqrt.(sum(abs2, d0; dims=1)))) ./ dx; qd = [a[clamp(ceil(Int, q * length(a)), 1, length(a))] for q in qs]
    p = B.prel[:, pb] .- A.prel[:, pa]; p0 = p .- vec(mean(p; dims=2)); prm = sqrt(mean(abs2, A.prel[:, pa])); rp = sqrt(mean(abs2, p0)) / prm
    lg(@sprintf("level %2d: %9d matched | dx: rms diff/rms %.2e (rigid offset removed), rigid %.3f cells, quantiles 50/90/99/99.9 %% in cells %s | p: rms diff/rms %.2e, rigid p %.2f %% of p rms", l, length(pa), r, sqrt(sum(abs2, off)) / dx,
                join([@sprintf("%.1e", x) for x in qd], " "), rp, 100 * sqrt(sum(abs2, vec(mean(p; dims=2)))) / prm))
end
