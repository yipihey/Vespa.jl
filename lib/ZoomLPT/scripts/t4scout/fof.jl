# Grid-linked friends-of-friends (periodic) on a particle lattice displaced by Psi.  Julia threads.
using HDF5, Printf
"""
    fof_halos(Psi, L; b=0.2, minnp=32) -> (halos::Vector{Vector{UInt32}} of member linear indices (1-based, Lagrangian lattice))

Linking length b * L/N.  Cell size = L/floor(L/ell) >= ell, so a pair within ell lies in neighbouring cells.
"""
function fof_halos(Psi::AbstractArray{Float32,4}, L::Real; b=0.2, minnp=32)
    N = size(Psi, 1); np = N^3
    ell = b * L / N; nc = floor(Int, L / ell); cs = L / nc
    idxbits = 64 - leading_zeros(UInt64(np - 1)); keybits = 3 * (64 - leading_zeros(UInt64(nc - 1)))
    idxbits + 2 * ceil(Int, log2(nc)) + ceil(Int, log2(nc)) <= 63 || error("key overflow")
    sh = ceil(Int, log2(nc))
    Lf = Float32(L)
    X = Matrix{Float32}(undef, 3, np)
    q1 = Float32[(i - 1) * (L / N) for i in 1:N]
    Threads.@threads for l in 1:N
        for j in 1:N, i in 1:N
            p = i + (j - 1) * N + (l - 1) * N^2
            x = q1[i] + Psi[i, j, l, 1]; y = q1[j] + Psi[i, j, l, 2]; z = q1[l] + Psi[i, j, l, 3]
            X[1, p] = mod(x, Lf); X[2, p] = mod(y, Lf); X[3, p] = mod(z, Lf)
        end
    end
    cell(v) = min(nc - 1, floor(Int, v / cs))
    S = Vector{UInt64}(undef, np)
    Threads.@threads for p in 1:np
        cx, cy, cz = cell(X[1, p]), cell(X[2, p]), cell(X[3, p])
        key = UInt64((cx << (2sh)) | (cy << sh) | cz)
        S[p] = (key << idxbits) | UInt64(p - 1)
    end
    sort!(S)
    nkeys = UInt64(1) << (3sh)
    occ = zeros(UInt64, Int(nkeys >> 6) + 1)
    @inbounds for s in S
        k = s >> idxbits; occ[(k >> 6) + 1] |= UInt64(1) << (k & 63)
    end
    isocc(k) = (occ[(k >> 6) + 1] >> (k & 63)) & 1 == 1
    # range of sorted entries with given key
    function range_of(k)
        lo = searchsortedfirst(S, k << idxbits); hi = searchsortedfirst(S, (k + 1) << idxbits) - 1
        return lo, hi
    end
    mask = (UInt64(1) << idxbits) - 1
    ell2 = Float32(ell)^2
    nth = Threads.nthreads()
    pairs = [Tuple{UInt32,UInt32}[] for _ in 1:nth]
    # forward half-space of the 26 neighbours + same cell
    offs = [(dx, dy, dz) for dx in -1:1, dy in -1:1, dz in -1:1 if (dx, dy, dz) > (0, 0, 0)]
    Threads.@threads :static for t in 1:nth
        out = pairs[t]
        for s in (1+(t-1)*cld(np, nth)):min(np, t * cld(np, nth))
            p = Int(S[s] & mask) + 1; k = S[s] >> idxbits
            cx = Int(k >> (2sh)); cy = Int((k >> sh) & ((1 << sh) - 1)); cz = Int(k & ((1 << sh) - 1))
            xp, yp, zp = X[1, p], X[2, p], X[3, p]
            # same cell: later entries of the sorted run
            s2 = s + 1
            while s2 <= np && (S[s2] >> idxbits) == k
                p2 = Int(S[s2] & mask) + 1
                dx = abs(X[1, p2] - xp); dx = min(dx, Lf - dx); dy = abs(X[2, p2] - yp); dy = min(dy, Lf - dy); dz = abs(X[3, p2] - zp); dz = min(dz, Lf - dz)
                dx^2 + dy^2 + dz^2 < ell2 && push!(out, (UInt32(p - 1), UInt32(p2 - 1)))
                s2 += 1
            end
            for (ox, oy, oz) in offs
                kk = UInt64((mod(cx + ox, nc) << (2sh)) | (mod(cy + oy, nc) << sh) | mod(cz + oz, nc))
                isocc(kk) || continue
                lo, hi = range_of(kk)
                for s3 in lo:hi
                    p2 = Int(S[s3] & mask) + 1
                    dx = abs(X[1, p2] - xp); dx = min(dx, Lf - dx); dy = abs(X[2, p2] - yp); dy = min(dy, Lf - dy); dz = abs(X[3, p2] - zp); dz = min(dz, Lf - dz)
                    dx^2 + dy^2 + dz^2 < ell2 && push!(out, (UInt32(p - 1), UInt32(p2 - 1)))
                end
            end
        end
    end
    npairs = sum(length, pairs)
    parent = UInt32.(0:np-1)
    function find(i)
        r = i
        while parent[r+1] != r; r = parent[r+1]; end
        while parent[i+1] != r; nx = parent[i+1]; parent[i+1] = r; i = nx; end
        return r
    end
    for v in pairs, (a, bb) in v
        ra, rb = find(a), find(bb)
        ra != rb && (parent[max(ra, rb)+1] = min(ra, rb))
    end
    cnt = zeros(UInt32, np)
    for i in 0:np-1; cnt[find(UInt32(i))+1] += 1; end
    roots = [r for r in 0:np-1 if cnt[r+1] >= minnp]
    rid = Dict(UInt32(r) => i for (i, r) in enumerate(roots))
    halos = [UInt32[] for _ in roots]
    for i in 0:np-1
        cnt[find(UInt32(i))+1] >= minnp && push!(halos[rid[find(UInt32(i))]], UInt32(i + 1))
    end
    sort!(halos; by=length, rev=true)
    return halos, X, npairs
end
