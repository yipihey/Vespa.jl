# R1 measure-first (CPU): (A) baryon truncation: level-l (l>cut) crops of a species file vs the prolongation of its level-`cut` crop;
# (B) CDM identity: xrel_new - xrel_old = -f_b (sb(q) - <sb>) at the particles of a species file (needs the prep's ics).
# julia --project=../p10 ab_r1.jl <species.jls> <cut level> <ics.h5 or ''>
using ZoomLPT, Serialization, FFTW, Statistics, Printf, HDF5, TOML; const SP = ZoomLPT.Species; const ZL = ZoomLPT
S = deserialize(ARGS[1]); cut = parse(Int, ARGS[2]); L = 16384.0
lag(m) = (s = m ÷ 2; nodes = collect(-s+1:s); (nodes))
function w1(t, m)   # Lagrange weights for offset t (in coarse cells, relative to nodes floor(u)+nodes), m taps
    nodes = lag(m); [prod((t - nodes[b]) / (nodes[a] - nodes[b]) for b in 1:m if b != a) for a in 1:m], nodes
end
function sample(arr, u, m, comp)   # u = continuous 1-based cell-centre coordinates
    i0 = floor.(Int, u); t = u .- i0; W = [w1(t[d], m) for d in 1:3]; s = 0.0
    for c in 1:m, b in 1:m, a in 1:m
        idx = (i0[1] + W[1][2][a], i0[2] + W[2][2][b], i0[3] + W[3][2][c])
        all(1 .<= idx .<= size(arr)[1:3]) || return NaN
        v = comp == 0 ? arr[idx...] : arr[idx..., comp]; isfinite(v) || return NaN
        s += W[1][1][a] * W[2][1][b] * W[3][1][c] * v
    end
    s
end
function findcube(A, n)   # origin of an n^3 cube fully stored (stride search on block centres)
    sz = size(A)[1:3]; B = A.B; g = A.grid
    for k0 in 1:B:sz[3]-n, j0 in 1:B:sz[2]-n, i0 in 1:B:sz[1]-n
        ok = true
        for (i, j, k) in ((i0, j0, k0), (i0 + n - 1, j0, k0), (i0, j0 + n - 1, k0), (i0, j0, k0 + n - 1), (i0 + n - 1, j0 + n - 1, k0 + n - 1), (i0 + n ÷ 2, j0 + n ÷ 2, k0 + n ÷ 2))
            ok &= g[(i - 1) ÷ B + 1, (j - 1) ÷ B + 1, (k - 1) ÷ B + 1] !== nothing; end
        ok && return (i0, j0, k0)
    end
    nothing
end
function pk(X, dx)
    n = size(X); hw(m) = [sin(π * (i - 0.5) / m)^2 for i in 1:m]; W = hw(n[1]) .* reshape(hw(n[2]), 1, :) .* reshape(hw(n[3]), 1, 1, :)
    F = rfft(Float64.(X) .* W); fx(i, m) = i - 1 > m ÷ 2 ? i - 1 - m : i - 1
    nb = 8; kf = 2π / (n[1] * dx); ed = exp.(range(log(3kf), log(0.8π / dx); length=nb + 1)); P = zeros(nb); Fa = F
    (ed, F, fx)
end
function binned(F1, F2, n, dx, ed, fx)
    nb = length(ed) - 1; a = zeros(nb); b = zeros(nb)
    for k3 in 1:n[3], k2 in 1:n[2], k1 in 1:size(F1, 1)
        kk = 2π / dx * sqrt((fx(k1, n[1]) / n[1])^2 + (fx(k2, n[2]) / n[2])^2 + (fx(k3, n[3]) / n[3])^2); (kk >= ed[1] && kk < ed[end]) || continue
        j = clamp(searchsortedlast(ed, kk), 1, nb); a[j] += abs2(F1[k1, k2, k3]); b[j] += abs2(F2[k1, k2, k3])
    end
    a, b
end
println("== (A) $(ARGS[1]): baryon fields at levels > $cut vs prolongation of the level-$cut crop")
for l in (cut + 1):maximum(keys(S.levels)), (key, comp) in ((:rb, 0), (:sb, 1), (:vb, 1))
    haskey(S.levels, l) && haskey(S.levels, cut) || continue
    A = getfield(S.levels[l], key); C = getfield(S.levels[cut], key); (A isa SP.BlockArr) || continue
    a = S.levels[l]; c = S.levels[cut]; n = 96; o = findcube(A, n); o === nothing && (println("level $l $key: no stored cube"); continue)
    T = fill(NaN, n, n, n); P = Dict(m => fill(NaN, n, n, n) for m in (4, 8))
    Threads.@threads for k in 1:n; for j in 1:n, i in 1:n
        idx = (o[1] + i - 1, o[2] + j - 1, o[3] + k - 1); T[i, j, k] = comp == 0 ? A[idx...] : A[idx..., comp]
        x = ntuple(d -> a.first[d] + (idx[d] - 0.5) * a.dx, 3); u = ntuple(d -> (x[d] - c.first[d]) / c.dx + 0.5, 3)
        for m in (4, 8); P[m][i, j, k] = sample(C, u, m, comp); end
    end; end
    for m in (4, 8)
        ok = isfinite.(T) .& isfinite.(P[m]); no = count(ok); no < n^3 ÷ 2 && (@printf("level %d %s m=%d: only %d finite cells\n", l, key, m, no); continue)
        t = T[ok]; p = P[m][ok]; mu = mean(t)
        Tz = replace(T .- mu, NaN => 0.0) .* ok; Pz = replace(P[m] .- mu, NaN => 0.0) .* ok; Dz = Tz .- Pz
        ed, Ft, fx = pk(Tz, a.dx); _, Fp, _ = pk(Pz, a.dx); _, Fd, _ = pk(Dz, a.dx)
        pt, pp = binned(Ft, Fp, (n, n, n), a.dx, ed, fx); _, pd = binned(Ft, Fd, (n, n, n), a.dx, ed, fx)
        @printf("level %d %-2s m=%d: rms true %.4e, rms(prolong - true) %.3e (%.2e rel), corr %.6f | k[h/Mpc]: %s\n   P_prolong/P_true: %s\n   P_diff/P_true: %s\n", l, key, m, sqrt(mean(abs2, t .- mu)), sqrt(mean(abs2, t .- p)), sqrt(mean(abs2, t .- p)) / sqrt(mean(abs2, t .- mu)), cor(t, p),
                join([@sprintf("%.2e", sqrt(ed[j] * ed[j+1])) for j in 1:8], " "), join([@sprintf("%.4f", pp[j] / pt[j]) for j in 1:8], " "), join([@sprintf("%.1e", pd[j] / pt[j]) for j in 1:8], " "))
    end
end
if length(ARGS) >= 3 && !isempty(ARGS[3])
    ic = ZL.read_deep_zoom_ics(ARGS[3]); fb = S.fb; println("== (B) CDM identity, f_b = $fb, particles ", size(ic.q, 2))
    for l in sort(collect(keys(S.levels)))
        cr = S.levels[l]; cr.sb isa SP.BlockArr || cr.sb isa Array || continue
        ids = findall(==(l), ic.level); isempty(ids) && continue; ids = ids[1:max(1, length(ids) ÷ 20000):end]
        dold = [ic.xrel[:, p] .- ic.q[:, p] for p in ids]; dnew = [S.xrel_new[:, p] .- ic.q[:, p] for p in ids]
        pred = Vector{Float64}[]; keep = Int[]
        for (n_, p) in enumerate(ids)
            ii = ntuple(d -> round(Int, (ic.q[d, p] - cr.first[d]) / cr.dx) + 1, 3)
            all(1 .<= ii .<= cr.n) || continue; v = [cr.sb[ii..., d] for d in 1:3]; all(isfinite, v) || continue; push!(pred, v); push!(keep, n_)
        end
        length(keep) < 50 && (@printf("level %d: %d/%d particles inside finite sb cells\n", l, length(keep), length(ids)); continue)
        D = hcat([dnew[k] .- dold[k] for k in keep]...); Pm = hcat(pred...); D .-= mean(D; dims=2); Pm .-= mean(Pm; dims=2)
        # xrel_new - xrel_old = psi_c - psi_m = -f_b (psi_b - psi_c) = -f_b sb  (both mean-removed)
        sl = sum(D .* (-fb .* Pm)) / sum((fb .* Pm) .^ 2)
        @printf("level %d: %d particles; rms(xrel_new-xrel_old) %.4e; rms(+f_b sb) %.4e; rms residual %.3e (%.2e rel); slope %.5f; corr %.6f\n", l, length(keep), sqrt(mean(abs2, D)), sqrt(mean(abs2, fb .* Pm)), sqrt(mean(abs2, D .+ fb .* Pm)), sqrt(mean(abs2, D .+ fb .* Pm)) / sqrt(mean(abs2, D)), sl, cor(vec(D), vec(-fb .* Pm)))
    end
end
