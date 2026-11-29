# particle_lean.jl — the LEAN streamed particle store (l29-run): virtual per-particle classes.
#
# The streamed store (particle_stream.jl) held, per particle, three Float32 mass classes (:mass, :mmain, :mfine) and, for every
# static refinement level l < lstatic, a frozen copy (px, py, pz, mass) of the particles that drive that level (≈100 B/particle in
# all at level 28, 177 B/particle in total).  Both are functions of a few bytes:
#   * MASS CLASSES.  The tuples (mass, mmain, mfine) take few distinct values (one per level / softening class): the store keeps ONE
#     UInt8 class id per particle (:mcls) and a ≤ 255-entry table per mass class.  The tile generator expands :mass / :mmain / :mfine on
#     the device (exact: table lookups of the same Float32 values), instead of three host arrays + three H2D copies.
#   * STATIC SELECTIONS.  Level l's frozen selection is {particles with lj[rtier] ≥ l+1} minus the trimmed rim of the outermost
#     driving tier, evaluated on the FROZEN positions (:fx, :fy, :fz = the positions when set_tier_refinement! was called).  The store
#     keeps the frozen positions (12 B) and the refinement tier (:rtier, 1 B) once; the selection's deposit streams the MAIN store with
#     the virtual mass `selm_l` (the class mass where the particle is a member, 0 elsewhere).  Selections of 6 levels = 96 B → 13 B.
# `BAM_PLEAN=0` restores the previous store (frozen sub-stores, three mass arrays).  Not supported together with S8 streamed grid levels
# (those sort every sub-store by its own frozen positions) nor with S9 particle bins' per-tile plans: both error.

const LEAN = Ref(get(ENV, "BAM_PLEAN", "1") != "0")
const _PSVIRT = IdDict{Any,Dict{Symbol,Any}}()      # PStream -> virtual class key -> spec

struct VMassTab
    tab::Vector{Float32}
    tab_d::Any                                       # device copy
end
struct VSelMass
    tab::Vector{Float32}; tab_d::Any                 # the class-mass table (mass_of the main :mass class)
    mem::Vector{UInt8}; mem_d::Any                   # member table by rtier
    jm::Int; cut::Float64; trim::Bool; L::Float64
end
_virt_deps(::VMassTab) = (:mcls,)
_virt_deps(::VSelMass) = (:mcls, :rtier, :fx, :fy, :fz)

"Host view of a virtual class (readers of the host dict keep working: `Float64.(host[:mass])`, copyto!, …)."
struct VirtVec <: AbstractVector{Float32}
    host::Dict{Symbol,Any}
    spec::Any
    n::Int
end
Base.size(v::VirtVec) = (v.n,)
Base.IndexStyle(::Type{<:VirtVec}) = IndexLinear()
@inline Base.getindex(v::VirtVec, i::Int) = _virt_value(v.spec, v.host, i)
@inline _virt_value(s::VMassTab, H, i) = @inbounds s.tab[Int(H[:mcls][i]) + 1]
@inline function _virt_value(s::VSelMass, H, i)
    @inbounds begin
        rt = H[:rtier][i]; m = s.mem[Int(rt) + 1] != 0x00
        if m && s.trim && Int(rt) == s.jm
            r = sqrt((Float64(H[:fx][i]) - 0.5)^2 + (Float64(H[:fy][i]) - 0.5)^2 + (Float64(H[:fz][i]) - 0.5)^2) * s.L
            r > s.cut && (m = false)
        end
        return m ? s.tab[Int(H[:mcls][i]) + 1] : 0.0f0
    end
end

@kernel function _vmass_k!(out, @Const(mcls), @Const(tab))
    i = @index(Global)
    @inbounds out[i] = tab[Int(mcls[i]) + 1]
end
@kernel function _vselmass_k!(out, @Const(mcls), @Const(rtier), @Const(fx), @Const(fy), @Const(fz), @Const(tab), @Const(mem),
                              jm::Int32, cut::Float64, trim::Bool, L::Float64)
    i = @index(Global)
    @inbounds begin
        rt = rtier[i]; m = mem[Int(rt) + 1] != 0x00
        if m && trim && Int32(rt) == jm
            r = sqrt((Float64(fx[i]) - 0.5)^2 + (Float64(fy[i]) - 0.5)^2 + (Float64(fz[i]) - 0.5)^2) * L
            r > cut && (m = false)
        end
        out[i] = m ? tab[Int(mcls[i]) + 1] : 0.0f0
    end
end
function _virt_gen!(ps::PStream, s::VMassTab, out, t, n::Int)
    _vmass_k!(ps.be)(out, t[:mcls], s.tab_d; ndrange = n)
end
function _virt_gen!(ps::PStream, s::VSelMass, out, t, n::Int)
    _vselmass_k!(ps.be)(out, t[:mcls], t[:rtier], t[:fx], t[:fy], t[:fz], s.tab_d, s.mem_d, Int32(s.jm), s.cut, s.trim, s.L; ndrange = n)
end

# split a load list: real classes (+ the dependencies of the virtual ones) and the virtual keys
function _virt_split(virt, ld)
    vk = Symbol[k for k in ld if haskey(virt, k)]
    isempty(vk) && return collect(Symbol, ld), vk
    real = Symbol[k for k in ld if !haskey(virt, k)]
    for k in vk, d in _virt_deps(virt[k]); push!(real, d); end
    return unique(real), unique(vk)
end

# threaded unique-code scan; returns nothing when more than 255 distinct tuples exist
function _lean_codes(H, ks, n)
    nt = Threads.nthreads(); ch = cld(max(n, 1), nt)
    arrs = [haskey(H, k) ? H[k] : nothing for k in (:mass, :mmain, :mfine)]
    sets = [Set{UInt128}() for _ in 1:nt]; over = Threads.Atomic{Bool}(false)
    f = (a1, a2, a3, lo, hi, S) -> begin
        @inbounds for i in lo:hi
            c = UInt128(reinterpret(UInt32, a1[i])) | (UInt128(reinterpret(UInt32, a2[i])) << 32) | (UInt128(reinterpret(UInt32, a3[i])) << 64)
            c in S || (push!(S, c); length(S) > 255 && (over[] = true; return))
        end
    end
    z = ZeroVec()
    a1 = arrs[1] === nothing ? z : arrs[1]; a2 = arrs[2] === nothing ? z : arrs[2]; a3 = arrs[3] === nothing ? z : arrs[3]
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        lo <= hi && f(a1, a2, a3, lo, hi, sets[t])
    end
    over[] && return nothing
    u = reduce(union, sets); length(u) > 255 && return nothing
    return sort!(collect(u)), (a1, a2, a3)
end
struct ZeroVec <: AbstractVector{Float32}; end
Base.size(::ZeroVec) = (typemax(Int32),)
@inline Base.getindex(::ZeroVec, i::Int) = 0.0f0

"Compress the mass classes of the main store into :mcls + tables (idempotent; a no-op when LEAN is off or > 255 distinct tuples)."
function _ps_lean_prepare!(ps::PStream)
    LEAN[] || return nothing
    st = ps.main; H = st.host; n = st.n
    ks = Symbol[k for k in (:mass, :mmain, :mfine) if haskey(H, k)]
    any(k -> !(H[k] isa VirtVec), ks) || return nothing
    haskey(H, :gst) && return nothing                       # S8 grid streaming: not lean
    r = _lean_codes(H, ks, n)
    r === nothing && (@warn "lean store: > 255 distinct mass tuples; keeping the mass arrays"; return nothing)
    codes, (a1, a2, a3) = r
    mcls = _st_host_alloc(ps.be, UInt8, n)
    nt = Threads.nthreads(); ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        @inbounds for i in lo:hi
            c = UInt128(reinterpret(UInt32, a1[i])) | (UInt128(reinterpret(UInt32, a2[i])) << 32) | (UInt128(reinterpret(UInt32, a3[i])) << 64)
            mcls[i] = UInt8(searchsortedfirst(codes, c) - 1)
        end
    end
    tabs = [Float32[reinterpret(Float32, UInt32((c >> (32 * (j - 1))) & 0xffffffff)) for c in codes] for j in 1:3]
    pad(v) = (w = zeros(Float32, 256); w[1:length(v)] .= v; w)
    H[:mcls] = mcls
    for (j, k) in enumerate((:mass, :mmain, :mfine))
        haskey(H, k) || continue
        tb = pad(tabs[j])
        H[k] = VirtVec(H, VMassTab(tb, to_device(ps.be, tb, Float32)), n)
        get!(() -> Dict{Symbol,Any}(), _PSVIRT, ps)[k] = H[k].spec
    end
    GC.gc(false)
    return nothing
end

"Register the lean static selections: frozen positions, the refinement tier, the per-level virtual masses (called from set_tier_refinement!)."
function _ps_lean_freeze!(ps::PStream, rt::AbstractVector)
    st = ps.main; H = st.host; n = st.n; be = ps.be
    _ps_flush!(ps; positions = true); _ps_sync!(ps)
    for (k, s) in ((:fx, :px), (:fy, :py), (:fz, :pz))
        h = _st_host_alloc(be, Float32, n); _psg_tcopy!(h, H[s]); H[k] = h
    end
    r8 = _st_host_alloc(be, UInt8, n); nt = Threads.nthreads(); ch = cld(max(n, 1), nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch)
        @inbounds for i in lo:hi; r8[i] = UInt8(rt[i]); end
    end
    H[:rtier] = r8
    return nothing
end

"The lean frozen selection of level l (same members and order-free content as the sub-store gather of `_ps_set_tier_refinement!`)."
function _ps_lean_sel!(ps::PStream, hz, l::Int, lj, rt, r_out, nbuf, marg_fac)
    H = ps.main.host; n = ps.main.n; htop = hz.L / hz.N
    key = Symbol(:selm_, l)
    virt = get!(() -> Dict{Symbol,Any}(), _PSVIRT, ps)
    haskey(virt, key) || begin
        # the tiers present, their members
        nt = Threads.nthreads(); ch = cld(max(n, 1), nt); hist = zeros(Int, 256, nt); r8 = H[:rtier]
        Threads.@threads :static for t in 1:nt
            lo = (t - 1) * ch + 1; hi = min(n, t * ch)
            @inbounds for i in lo:hi; hist[Int(r8[i]) + 1, t] += 1; end
        end
        cnt = vec(sum(hist; dims = 2))
        mem = zeros(UInt8, 256)
        for t in 0:length(lj) - 1; (cnt[t + 1] > 0 && lj[t + 1] >= l + 1) && (mem[t + 1] = 0x01); end
        any(!=(0x00), mem) || (mem[1] = 0x01)               # the reference's empty-selection fallback: the tier-0 particles
        jm = maximum(t for t in 0:255 if mem[t + 1] != 0 && cnt[t + 1] > 0; init = 0)
        trim = false; cut = 0.0
        if r_out !== nothing
            hl = htop / 2.0^l; marg = marg_fac * (hz.hier.B ÷ 2 - 1 + nbuf) * hl; cut = r_out[jm + 1] - marg; L = Float64(hz.L)
            fx = H[:fx]; fy = H[:fy]; fz = H[:fz]; kept = Threads.Atomic{Int}(0); tot = Threads.Atomic{Int}(0)
            Threads.@threads :static for t in 1:nt
                lo = (t - 1) * ch + 1; hi = min(n, t * ch); k = 0; tt = 0
                @inbounds for i in lo:hi
                    mem[Int(r8[i]) + 1] != 0 || continue
                    tt += 1
                    (Int(r8[i]) == jm && sqrt((Float64(fx[i]) - 0.5)^2 + (Float64(fy[i]) - 0.5)^2 + (Float64(fz[i]) - 0.5)^2) * L > cut) || (k += 1)
                end
                Threads.atomic_add!(kept, k); Threads.atomic_add!(tot, tt)
            end
            trim = kept[] > 0                                   # the reference trims only when something is kept
        end
        mt = H[:mass].spec.tab
        spec = VSelMass(mt, H[:mass].spec.tab_d, mem, to_device(ps.be, mem, UInt8), jm, cut, trim, Float64(hz.L))
        virt[key] = spec; H[key] = VirtVec(H, spec, n)
    end
    return PSel(ps, ps.main, (:fx, :fy, :fz), key)
end
