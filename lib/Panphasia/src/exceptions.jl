# exceptions.jl — the inputs where glibc 2.28's log / sincos (what MUSIC's Fortran gets) are NOT the correctly rounded values that ddmath.jl
# computes.  PANPHASIA's uniforms are u_Z = (Z - 0.5) / (2^31 - 1), Z = 1 .. 2^31 - 1: Box-Muller takes log(u_Z) and sincos(2 pi u_Z).  The table
# is built once by an exhaustive scan of all 2^31 - 1 values of Z (`build_exceptions`, ~1 min on 48 threads), cached on disk, and used on the
# device as an open-addressing hash Z -> (glibc log, glibc sin, glibc cos).  Uniforms refined below 1e-6 (the superjump branch, probability
# 1e-6 per draw) are not of the form u_Z; for those the correctly rounded value is used (see Panphasia_GPU.md for the measured agreement).

"Transcendental context: glibc (CPU reference)"
struct LibmTr end
"Transcendental context: double-double + exception hash (any backend)"
struct DDTr{K,V}
    keys::K          # UInt32, 0 = empty
    vals::V          # Float64 3 x nslots: glibc log(u_Z), sin(2 pi u_Z), cos(2 pi u_Z)
    mask::UInt32
end

"Transcendental context: Ziv fast path + double-double fallback + exception hash (bit-identical to glibc for Z-keyed uniforms)"
struct ZivTr{K,V}
    keys::K
    vals::V
    mask::UInt32
end
ZivTr(t::DDTr) = ZivTr(t.keys, t.vals, t.mask)

@inline uz(z::UInt32) = (Float64(z == 0 ? UInt32(M31) : z) - 0.5) * INVMP1
@inline _hash(z::UInt32, mask::UInt32) = ((z * 0x9E3779B1) >> 7) & mask

@inline trlog(::LibmTr, u, z) = _log(u)
@inline trsincos(::LibmTr, a, z) = _sincos(a)
@inline function _slot(t::Union{DDTr,ZivTr}, z::UInt32)
    z == 0 && return 0
    h = _hash(z, t.mask)
    @inbounds while true
        k = t.keys[h+1]
        k == z && return Int(h) + 1
        k == 0 && return 0
        h = (h + UInt32(1)) & t.mask
    end
end
@inline function trlog(t::DDTr, u, z)
    s = _slot(t, z)
    return s == 0 ? dd_log(u) : @inbounds t.vals[1, s]
end
@inline function trsincos(t::DDTr, a, z)
    s = _slot(t, z)
    return s == 0 ? dd_sincos(a) : @inbounds (t.vals[2, s], t.vals[3, s])
end

default_exceptions_path() = get(ENV, "PANPHASIA_EXCEPTIONS", isdir("/zpool/nvme/data/tabel_scratch/icfast/panphasia") ?
                                 "/zpool/nvme/data/tabel_scratch/icfast/panphasia/exceptions_glibc228.bin" : joinpath(homedir(), ".cache", "panphasia_exceptions.bin"))

"""
    build_exceptions(; path, zrange=1:2^31-1) -> Vector{UInt32}

Exhaustive scan (multi-threaded): every Z with glibc log(u_Z) != dd_log(u_Z) or glibc sincos(2 pi u_Z) != dd_sincos.  Writes `path` (UInt32 count,
then the sorted Z) and returns the Z.
"""
function build_exceptions(; path=default_exceptions_path(), zrange=1:(2^31-1))
    nt = Threads.nthreads()
    chunks = collect(Iterators.partition(zrange, cld(length(zrange), 64 * nt)))
    found = [UInt32[] for _ in chunks]
    Threads.@threads :dynamic for c in eachindex(chunks)
        loc = found[c]
        for z in chunks[c]
            u = (Float64(z) - 0.5) * INVMP1
            a = _m(TWOPI_F, u)
            s1, c1 = _sincos(a); s2, c2 = dd_sincos(a)
            if _log(u) !== dd_log(u) || s1 !== s2 || c1 !== c2
                push!(loc, UInt32(z))
            end
        end
    end
    zs = sort!(reduce(vcat, found))
    if path !== nothing
        mkpath(dirname(path))
        open(path, "w") do io; write(io, UInt32(length(zs))); write(io, zs); end
    end
    return zs
end
function load_exceptions(path=default_exceptions_path())
    isfile(path) || return nothing
    open(path) do io
        n = read(io, UInt32); zs = Vector{UInt32}(undef, n); read!(io, zs); zs
    end
end
"the exception hash on the host (keys, vals, mask) for the Z list `zs` (load factor <= 1/2)"
function exception_hash(zs::Vector{UInt32})
    ns = max(16, nextpow(2, 2 * length(zs) + 1))
    keys = zeros(UInt32, ns); vals = zeros(Float64, 3, ns); mask = UInt32(ns - 1)
    for z in zs
        h = _hash(z, mask)
        while keys[h+1] != 0; h = (h + UInt32(1)) & mask; end
        keys[h+1] = z
        u = uz(z); s, c = _sincos(_m(TWOPI_F, u))
        vals[1, h+1] = _log(u); vals[2, h+1] = s; vals[3, h+1] = c
    end
    return DDTr(keys, vals, mask)
end
"the host DDTr (built and cached on first use)"
function dd_tables(; path=default_exceptions_path())
    zs = load_exceptions(path)
    if zs === nothing
        @info "Panphasia: building the glibc exception table (exhaustive scan of 2^31 uniforms, once) -> $path"
        zs = build_exceptions(; path)
    end
    return exception_hash(zs)
end

"Transcendental context: the backend's native log/sincos (libdevice on CUDA, Julia's Base on the CPU) -- fast, NOT bit-identical to glibc (1-ulp differences in 1e-4 .. 3e-1 of the Gaussians)"
struct NativeTr end
@inline trlog(::NativeTr, u, z) = log(u)
@inline trsincos(::NativeTr, a, z) = sincos(a)
"Transcendental context: double-double, no exception table (correctly rounded; differs from glibc where glibc is not, 0.3 % of Z)"
struct CRTr end
@inline trlog(::CRTr, u, z) = dd_log(u)
@inline trsincos(::CRTr, a, z) = dd_sincos(a)


@inline function trlog(t::ZivTr, u, z)
    s = _slot(t, z)
    return s == 0 ? ziv_log(u) : @inbounds t.vals[1, s]
end
@inline function trsincos(t::ZivTr, a, z)
    s = _slot(t, z)
    return s == 0 ? ziv_sincos(a) : @inbounds (t.vals[2, s], t.vals[3, s])
end
