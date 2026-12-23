# fixtures_edm.jl — helpers of test_evolve_dm.jl (M21 S3b-1) that are also run against the S3a base commit (the "options unset = bitwise unchanged" reference).  No tests here.
# Needs the prelude fixtures (set_ic!, _ev_hier from fixtures_evolve.jl).
@isdefined(BA) || (const BA = BlockAMR)

# radix-2 FFT (no dependency)
function _ed_fft!(a::Vector{ComplexF64}, inv::Bool)
    n = length(a); j = 0
    for i in 1:n-1
        bit = n >> 1
        while j & bit != 0; j ⊻= bit; bit >>= 1; end
        j ⊻= bit
        i < j && ((a[i + 1], a[j + 1]) = (a[j + 1], a[i + 1]))
    end
    len = 2
    while len <= n
        w = exp((inv ? 2π : -2π) * im / len)
        for i in 0:len:n-1
            wk = 1.0 + 0.0im
            for k in 0:len÷2-1
                u = a[i + k + 1]; v = a[i + k + len ÷ 2 + 1] * wk
                a[i + k + 1] = u + v; a[i + k + len ÷ 2 + 1] = u - v; wk *= w
            end
        end
        len <<= 1
    end
    return a
end
function _ed_fft3!(c::Array{ComplexF64,3}, inv::Bool)
    N = size(c, 1); buf = Vector{ComplexF64}(undef, N)
    for d in 1:3, j in 1:N, i in 1:N
        for k in 1:N; buf[k] = d == 1 ? c[k, i, j] : d == 2 ? c[i, k, j] : c[i, j, k]; end
        _ed_fft!(buf, inv)
        for k in 1:N; d == 1 ? (c[k, i, j] = buf[k]) : d == 2 ? (c[i, k, j] = buf[k]) : (c[i, j, k] = buf[k]); end
    end
    return c
end
# periodic root: lap(phi) = coef (rho - mean), spectral, box = 1.  dm = true adds the level-0 DM deposit (BA.add_dm_level0!) to the gas density.
function _ed_periodic_root(hier; dm::Bool = false)
    N = hier.nbase[1]; g = BA.device_zeros(hier.be, Float32, (N^3,))
    kk = [2π * (m <= N ÷ 2 ? m : m - N) for m in 0:N-1]
    return (h, coef) -> begin
        BA.global_from_level0!(h, g; f = :D)
        dm && BA.add_dm_level0!(h, g)
        c = reshape(ComplexF64.(Float64.(Array(g))), N, N, N)
        _ed_fft3!(c, false)
        for k in 1:N, j in 1:N, i in 1:N
            k2 = kk[i]^2 + kk[j]^2 + kk[k]^2
            c[i, j, k] = k2 == 0 ? 0.0im : -coef * c[i, j, k] / k2
        end
        _ed_fft3!(c, true)
        return BA.to_device(h.be, Float32.(real.(vec(c)) ./ N^3), Float32)
    end
end

# the reference of "every existing path stays bitwise unchanged with the new options unset": a gas-only, self-gravitating, 2-level evolve run
# (periodic root, patch refined, variable steps); hash of every field and of phi.  Run at the S3a commit 198a46a4 (see _ED_BIT_REF in test_evolve_dm.jl).
function _ed_bit_hash()
    h = _ev_hier(32, 16; gamma = 5 / 3, cfl = 0.3, patch = true)
    prof = x -> (1.0 + 0.5 * exp(-sum((x .- (0.45, 0.5, 0.55)) .^ 2) / (2 * 0.08^2)), 0.3, 0.1, 0.0, 1.0)
    for l in 0:1; set_ic!(h, l, prof); end
    M0 = total_conserved(h)[1]
    BA.set_evolve!(h; grav = (; coef = 4.0, root = _ed_periodic_root(h), solve = (; rho_mean = M0)))
    BA.evolve_root!(h, 0.004); BA.evolve_root!(h, 0.008)
    BA.clear_evolve!()
    hv = UInt(0)
    for lev in h.levels, f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi)
        isempty(lev.live) && continue
        hv = hash(Array(getfield(lev, f)), hv)
    end
    return (hv, copy(h.nstep))
end
