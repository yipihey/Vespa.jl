# schema.jl — HDF5 storage `zoomlpt-table/1` (ADR-0007 draft layout). WP-A.
#
# Layout (exactly the ADR draft):
#   /            attrs: schema="zoomlpt-table/1", created, checksum
#   /units       attrs: length, potential, time   (fixed strings, see `UNITS`)
#   /cosmology   attrs: free-form scalar/string/vector attributes (Omega_m, ...)
#   /provenance  attrs: panphasia_descriptor, music2_build, music2_config_inside/outside, zoomlpt_git, ...
#   /region      attrs: q_c[3], R_N, R_S, taper_t (S/F taper width), + criterion attrs (free-form)
#   /filter      attrs: kind, n, k_c
#   /lpt         attrs: order, level_offsets[], level_sizes[], level_dx[]
#   /time        datasets D[N_t], lna[N_t]; attrs interp, domain[2], var
#   /frame       datasets x_c[3,N_t], dx_c_dD[3,N_t], frame_accel[3,N_t]
#   /far         dataset alm[(l_max+1)^2, N_t], R_valid[N_t]; attr l_max
#   /shell       datasets q[3,N_S], V[N_S], psi1[3,N_S], psi2[3,N_S] (+ psi3, psi4, ... optional)
#   /inside_lpt  (optional) same datasets as /shell
#   /growth      (optional, P7a) scale-dependent growth law: datasets a, D, W[nord,na], dWda, aE, E, Bk, B; attrs ncomp, nord, order2, kref, scale, species, kband, err, ... (see lincosmo.jl `law_dict`)
#                psi_n of /shell are then the r growth COMPONENTS ψ^(i) (+ the 2LPT ψ₂ last if order2): x = q + Σ_o W_o(D) ψ_o, time var D := W_1
#
# Checksum: SHA-256 over every dataset in the file in sorted-path order; each contributes
# its path, element type, dims and raw little-endian bytes.  CONSERVATIVE EXTENSION (deviation
# from "datasets only"): every attribute of every group/dataset except the root `checksum` is
# also hashed (path@name, type, dims, bytes), so tampering with provenance/cosmology/region
# attributes is detected as well.  The hash is computed from the file contents (not from the
# in-memory struct), identically on write and read.

const SCHEMA = "zoomlpt-table/1"
const UNITS = (length="comoving Mpc/h", potential="reduced: lap(Phi)=delta", time="D (D(a=1)=1)")

"Zone-S (or optional zone-N) LPT mass elements: Lagrangian q, volume weights V, ψ1, ψ2, optional higher orders."
struct ShellData
    q::Matrix{Float64}
    V::Vector{Float64}
    psi1::Matrix{Float64}
    psi2::Matrix{Float64}
    psi_higher::Vector{Matrix{Float64}}   # psi3, psi4, ...
end
ShellData(q, V, psi1, psi2) = ShellData(q, V, psi1, psi2, Matrix{Float64}[])

"""
    ZoomTable

All content of a `zoomlpt-table/1` file. `cosmology`, `provenance`, `criterion` and `region_extra`-style
dictionaries hold HDF5 attributes (values: Integer, Float64, String, or Vectors thereof).

Slot semantics (WP-D generator): `x_c` = frame centre x_c(D); `dx_c_dD` = dx_c/dD; **`frame_accel`
holds d²x_c/dD²** (derivative wrt the growth factor, NOT a physical acceleration; the zoom driver
converts it with the D(a) chain rule). `taper_t` = width t of the C² S/F Lagrangian taper
(`taper_weight(s; R=R_S, t)`), 0 for a sharp interface.
"""
Base.@kwdef struct ZoomTable
    cosmology::Dict{String,Any}
    provenance::Dict{String,Any}
    # region
    q_c::Vector{Float64}
    R_N::Float64
    R_S::Float64
    criterion::Dict{String,Any} = Dict{String,Any}()
    taper_t::Float64 = 0.0     # S/F interface taper width t (Lagrangian; 0 = sharp), /region attr `taper_t`
    # filter
    filter_kind::String = "supergauss"
    filter_n::Float64
    filter_kc::Float64
    # lpt
    lpt_order::Int
    level_offsets::Vector{Int} = Int[]
    level_sizes::Vector{Int} = Int[]
    level_dx::Vector{Float64} = Float64[]
    # time
    D::Vector{Float64}
    lna::Vector{Float64}
    interp::String = "chebyshev"
    time_var::String = "D"
    domain::Vector{Float64} = Float64[]
    # frame
    x_c::Matrix{Float64}
    dx_c_dD::Matrix{Float64}
    frame_accel::Matrix{Float64}
    # far
    alm::Matrix{Float64}
    l_max::Int
    R_valid::Vector{Float64}
    alm_lattice::Union{Nothing,Matrix{Float64}} = nothing   # ADR-0008 P6b: a_lm of the UNPERTURBED element lattice (Ψ = 0: same elements, weights, taper, evaluated at the same frame position/mesh alignment x_c(D)
                                                            # and projection as `alm`), ALREADY SUBTRACTED from `alm` ((l_max+1)² × N_t; `alm + alm_lattice` is the raw far field).  `nothing` = not subtracted (old files).
    # shell
    shell::ShellData
    inside_lpt::Union{Nothing,ShellData} = nothing
    shell_q_frame::String = "absolute"   # "absolute": /shell/q = Lagrangian position in the box frame (adequate to level ~30);
                                         # "relative": /shell/q = q − q_c (Float64, = (n + ½ − f)·dx from exact integer lattice offsets n and
                                         # the fraction f of q_c/dx: exact to 1e-16 of the DISTANCE, i.e. ≥ 1e-3 of a cell at ANY level up to 48
                                         # because |q − q_c| ≲ 10³ cells); /shell attr `q_frame`.  Old files (no attr) read as "absolute".
    x_c_frame::String = "absolute"       # "absolute": /frame/x_c = x_c(D) in the box frame;  "relative": x_c(D) − q_c (Float64, magnitude of the frame's own motion, so the
                                         # cancellation against the absolute q_c is never done in the consumers);  /frame attr `x_c_frame`.  Old files read as "absolute".
    shell_psi_frame::String = "absolute" # "absolute": /shell/psi_n = ψ_n(q) of the LPT element;  "relative": ψ_n − m_n with m_n = criterion `mean_psi` (3×order, the frame's own
                                         # V-weighted mean ψ), so that x − x_c(D) = qrel + Σ Dⁿ ψ_rel_n exactly as stored (no big-number cancellation, ADR-0008 P6a);
                                         # /shell attr `psi_frame`.  Old files read as "absolute".
    growth::Union{Nothing,Dict{String,Any}} = nothing   # ADR-0008 P7a: scale-dependent growth law (`law_dict`): x = q + Σ_o W_o(D) ψ_o with θ-based dW_o/da; nothing = legacy x = q + Σ Dⁿψ_n
    created::String = string(Dates_now_string())
end

Dates_now_string() = Libc.strftime("%Y-%m-%dT%H:%M:%SZ", time())   # UTC wall clock, no Dates dependency

function _validate(t::ZoomTable)
    Nt = length(t.D)
    Nt >= 2 || error("ZoomTable: need at least 2 time nodes")
    length(t.lna) == Nt || error("ZoomTable: lna length ≠ N_t")
    length(t.q_c) == 3 || error("ZoomTable: q_c must have 3 components")
    for (nm, A) in (("x_c", t.x_c), ("dx_c_dD", t.dx_c_dD), ("frame_accel", t.frame_accel))
        size(A) == (3, Nt) || error("ZoomTable: $nm must be 3×N_t = (3,$Nt), got $(size(A))")
    end
    size(t.alm) == ((t.l_max + 1)^2, Nt) ||
        error("ZoomTable: alm must be ((l_max+1)^2, N_t) = ($((t.l_max+1)^2),$Nt), got $(size(t.alm))")
    length(t.R_valid) == Nt || error("ZoomTable: R_valid length ≠ N_t")
    for (nm, s) in (("shell", t.shell), ("inside_lpt", t.inside_lpt))
        s === nothing && continue
        n = length(s.V)
        # (psi_higher may be empty: order ≤ 2 tables carry no ψ₃…)
        fields = Any[("q", s.q), ("psi1", s.psi1), ("psi2", s.psi2)]
        for (i, A) in enumerate(s.psi_higher)
            push!(fields, ("psi$(i + 2)", A))
        end
        for (f, A) in fields
            size(A) == (3, n) || error("ZoomTable: /$nm/$f must be 3×$n, got $(size(A))")
        end
    end
    length(t.level_offsets) == length(t.level_sizes) == length(t.level_dx) ||
        error("ZoomTable: lpt level arrays must have equal length")
    return t
end

# ---------------------------------------------------------------------------
# checksum
# ---------------------------------------------------------------------------
_le_bytes(A::AbstractArray{T}) where {T<:Union{Integer,AbstractFloat}} =
    Base.ENDIAN_BOM == 0x04030201 ? copy(reinterpret(UInt8, vec(collect(A)))) :
    copy(reinterpret(UInt8, htol.(vec(collect(A)))))
_le_bytes(x::Union{Integer,AbstractFloat}) = _le_bytes([x])
_le_bytes(s::AbstractString) = Vector{UInt8}(codeunits(String(s)))
_le_bytes(v::AbstractArray{<:AbstractString}) =
    reduce(vcat, [vcat(_le_bytes(length(codeunits(String(s)))), _le_bytes(s)) for s in v]; init=UInt8[])
_eltype_name(x::AbstractString) = "String"
_eltype_name(x::AbstractArray{<:AbstractString}) = "String"
_eltype_name(x::AbstractArray) = string(eltype(x))
_eltype_name(x::Number) = string(typeof(x))
_dims_of(x::AbstractArray) = collect(size(x))
_dims_of(x) = Int[]

function _hash_item!(ctx, path::String, x)
    SHA.update!(ctx, Vector{UInt8}(codeunits(path)))
    SHA.update!(ctx, UInt8[0])
    SHA.update!(ctx, Vector{UInt8}(codeunits(_eltype_name(x))))
    SHA.update!(ctx, UInt8[0])
    SHA.update!(ctx, _le_bytes(Int64.(_dims_of(x))))
    b = _le_bytes(x)
    SHA.update!(ctx, _le_bytes(Int64(length(b))))
    SHA.update!(ctx, b)
end

function _walk!(items::Vector{Tuple{String,Any}}, obj, path::String)
    for an in sort!(collect(keys(HDF5.attributes(obj))))
        path == "/" && an == "checksum" && continue
        push!(items, (path * "@" * an, read(HDF5.attributes(obj)[an])))
    end
    if obj isa HDF5.Group || obj isa HDF5.File
        for k in sort!(collect(keys(obj)))
            child = obj[k]
            cp = path == "/" ? "/" * k : path * "/" * k
            if child isa HDF5.Dataset
                push!(items, (cp, read(child)))
                for an in sort!(collect(keys(HDF5.attributes(child))))
                    push!(items, (cp * "@" * an, read(HDF5.attributes(child)[an])))
                end
            else
                _walk!(items, child, cp)
            end
        end
    end
end

"SHA-256 (hex) over all datasets and attributes of an open HDF5 file, canonical sorted-path order."
function table_checksum(f)
    items = Tuple{String,Any}[]
    _walk!(items, f, "/")
    sort!(items; by=first)
    ctx = SHA.SHA2_256_CTX()
    for (p, x) in items
        _hash_item!(ctx, p, x)
    end
    return bytes2hex(SHA.digest!(ctx))
end

# ---------------------------------------------------------------------------
# write / read
# ---------------------------------------------------------------------------
function _setattrs!(g, d::AbstractDict)
    for k in sort!(collect(keys(d)))
        v = d[k]
        v isa Bool && (v = Int(v))
        HDF5.attributes(g)[String(k)] = v
    end
end

function _write_shell!(f, name, s::ShellData, q_frame::AbstractString="absolute", psi_frame::AbstractString="absolute")
    g = HDF5.create_group(f, name)
    HDF5.attributes(g)["q_frame"] = String(q_frame)
    psi_frame == "absolute" || (HDF5.attributes(g)["psi_frame"] = String(psi_frame))      # absent = "absolute": old files and old checksums stay valid
    g["q"] = s.q; g["V"] = s.V; g["psi1"] = s.psi1; g["psi2"] = s.psi2
    for (i, P) in enumerate(s.psi_higher)
        g["psi$(i + 2)"] = P
    end
    HDF5.attributes(g)["n_higher"] = length(s.psi_higher)
end

function _read_shell(g)
    nh = Int(read(HDF5.attributes(g)["n_higher"]))
    ShellData(read(g["q"]), read(g["V"]), read(g["psi1"]), read(g["psi2"]),
              [read(g["psi$(i + 2)"]) for i in 1:nh])
end

"""
    write_table(path, t::ZoomTable)

Write `t` as `zoomlpt-table/1`, then compute and store the root `checksum` attribute.
"""
function write_table(path::AbstractString, t::ZoomTable)
    _validate(t)
    HDF5.h5open(path, "w") do f
        a = HDF5.attributes(f)
        a["schema"] = SCHEMA; a["created"] = t.created
        g = HDF5.create_group(f, "units")
        for k in keys(UNITS)
            HDF5.attributes(g)[String(k)] = getfield(UNITS, k)
        end
        _setattrs!(HDF5.create_group(f, "cosmology"), t.cosmology)
        _setattrs!(HDF5.create_group(f, "provenance"), t.provenance)
        g = HDF5.create_group(f, "region")
        HDF5.attributes(g)["q_c"] = t.q_c; HDF5.attributes(g)["R_N"] = t.R_N; HDF5.attributes(g)["R_S"] = t.R_S
        HDF5.attributes(g)["taper_t"] = t.taper_t
        for k in sort!(collect(keys(t.criterion)))
            HDF5.attributes(g)["criterion_" * k] = t.criterion[k]
        end
        g = HDF5.create_group(f, "filter")
        HDF5.attributes(g)["kind"] = t.filter_kind; HDF5.attributes(g)["n"] = t.filter_n
        HDF5.attributes(g)["k_c"] = t.filter_kc
        g = HDF5.create_group(f, "lpt")
        HDF5.attributes(g)["order"] = t.lpt_order
        HDF5.attributes(g)["level_offsets"] = t.level_offsets
        HDF5.attributes(g)["level_sizes"] = t.level_sizes
        HDF5.attributes(g)["level_dx"] = t.level_dx
        g = HDF5.create_group(f, "time")
        g["D"] = t.D; g["lna"] = t.lna
        HDF5.attributes(g)["interp"] = t.interp; HDF5.attributes(g)["var"] = t.time_var
        HDF5.attributes(g)["domain"] = isempty(t.domain) ? [minimum(t.D), maximum(t.D)] : t.domain
        g = HDF5.create_group(f, "frame")
        g["x_c"] = t.x_c; g["dx_c_dD"] = t.dx_c_dD; g["frame_accel"] = t.frame_accel
        t.x_c_frame == "absolute" || (HDF5.attributes(g)["x_c_frame"] = String(t.x_c_frame))
        g = HDF5.create_group(f, "far")
        g["alm"] = t.alm; g["R_valid"] = t.R_valid; HDF5.attributes(g)["l_max"] = t.l_max
        t.alm_lattice === nothing || (g["alm_lattice"] = t.alm_lattice)
        _write_shell!(f, "shell", t.shell, t.shell_q_frame, t.shell_psi_frame)
        t.inside_lpt === nothing || _write_shell!(f, "inside_lpt", t.inside_lpt, t.shell_q_frame, t.shell_psi_frame)
        if t.growth !== nothing                              # P7a: only written when present, so legacy tables keep their exact bytes/checksum
            g = HDF5.create_group(f, "growth")
            for k in sort!(collect(keys(t.growth)))
                v = t.growth[k]
                v isa AbstractArray ? (g[k] = v) : (HDF5.attributes(g)[k] = v)
            end
        end
    end
    # checksum from the file contents
    HDF5.h5open(path, "r+") do f
        HDF5.attributes(f)["checksum"] = table_checksum(f)
    end
    return path
end

"""
    read_table(path; verify=true) -> ZoomTable

Read a `zoomlpt-table/1` file. Errors if the schema attribute differs, and (with `verify`) if the
stored SHA-256 checksum does not match the recomputed one.
"""
function read_table(path::AbstractString; verify::Bool=true)
    HDF5.h5open(path, "r") do f
        a = HDF5.attributes(f)
        haskey(a, "schema") || error("read_table($path): no `schema` attribute — not a zoomlpt table")
        sch = read(a["schema"])
        sch == SCHEMA || error("read_table($path): schema version mismatch: file has \"$sch\", " *
                               "this ZoomLPT reads \"$SCHEMA\"")
        if verify
            haskey(a, "checksum") || error("read_table($path): no checksum attribute")
            stored = read(a["checksum"]); calc = table_checksum(f)
            stored == calc || error("read_table($path): checksum mismatch (stored $stored, computed $calc) — " *
                                    "file was modified or corrupted")
        end
        gu = HDF5.attributes(f["units"])
        for k in keys(UNITS)
            read(gu[String(k)]) == getfield(UNITS, k) ||
                error("read_table($path): units/$k = \"$(read(gu[String(k)]))\", expected \"$(getfield(UNITS, k))\"")
        end
        rd(g) = Dict{String,Any}(k => read(HDF5.attributes(g)[k]) for k in keys(HDF5.attributes(g)))
        reg = HDF5.attributes(f["region"])
        crit = Dict{String,Any}()
        for k in keys(reg)
            startswith(k, "criterion_") && (crit[k[11:end]] = read(reg[k]))
        end
        flt = HDF5.attributes(f["filter"]); lpt = HDF5.attributes(f["lpt"])
        gt = f["time"]; at = HDF5.attributes(gt); gfar = f["far"]
        return ZoomTable(;
            cosmology=rd(f["cosmology"]), provenance=rd(f["provenance"]),
            q_c=read(reg["q_c"]), R_N=read(reg["R_N"]), R_S=read(reg["R_S"]), criterion=crit,
            taper_t=haskey(reg, "taper_t") ? Float64(read(reg["taper_t"])) : 0.0,
            filter_kind=read(flt["kind"]), filter_n=read(flt["n"]), filter_kc=read(flt["k_c"]),
            lpt_order=read(lpt["order"]), level_offsets=Int.(read(lpt["level_offsets"])),
            level_sizes=Int.(read(lpt["level_sizes"])), level_dx=read(lpt["level_dx"]),
            D=read(gt["D"]), lna=read(gt["lna"]), interp=read(at["interp"]), time_var=read(at["var"]),
            domain=read(at["domain"]),
            x_c=read(f["frame"]["x_c"]), dx_c_dD=read(f["frame"]["dx_c_dD"]),
            frame_accel=read(f["frame"]["frame_accel"]),
            alm=read(gfar["alm"]), alm_lattice=haskey(gfar, "alm_lattice") ? read(gfar["alm_lattice"]) : nothing, l_max=Int(read(HDF5.attributes(gfar)["l_max"])), R_valid=read(gfar["R_valid"]),
            shell=_read_shell(f["shell"]),
            inside_lpt=haskey(f, "inside_lpt") ? _read_shell(f["inside_lpt"]) : nothing,
            shell_q_frame=haskey(HDF5.attributes(f["shell"]), "q_frame") ? String(read(HDF5.attributes(f["shell"])["q_frame"])) : "absolute",
            x_c_frame=haskey(HDF5.attributes(f["frame"]), "x_c_frame") ? String(read(HDF5.attributes(f["frame"])["x_c_frame"])) : "absolute",
            shell_psi_frame=haskey(HDF5.attributes(f["shell"]), "psi_frame") ? String(read(HDF5.attributes(f["shell"])["psi_frame"])) : "absolute",
            growth=haskey(f, "growth") ? _read_growth(f["growth"]) : nothing,
            created=read(a["created"]))
    end
end
function _read_growth(g)
    d = Dict{String,Any}()
    for k in keys(g); d[k] = read(g[k]); end
    for k in keys(HDF5.attributes(g)); d[k] = read(HDF5.attributes(g)[k]); end
    return d
end


"""
    shell_qrel(t::ZoomTable; boxsize=nothing) -> 3×N_S Float64

Zone-S Lagrangian positions RELATIVE to the target q_c, whatever the storage frame: stored as is for `shell_q_frame == "relative"`, else the minimum image of
`q − q_c` in the box (`boxsize`, default `t.cosmology["boxsize"|"box_size"]`).  Consumers (BlockAMR `zoom_spec`) must use this instead of `shell.q − q_c`.
"""
function shell_qrel(t::ZoomTable; boxsize=nothing)
    t.shell_q_frame == "relative" && return t.shell.q
    L = boxsize !== nothing ? Float64(boxsize) : haskey(t.cosmology, "boxsize") ? Float64(t.cosmology["boxsize"]) :
        haskey(t.cosmology, "box_size") ? Float64(t.cosmology["box_size"]) : error("shell_qrel: table has no box size")
    q = t.shell.q .- t.q_c
    return q .- L .* round.(q ./ L)
end


"""
    table_mean_psi(t::ZoomTable) -> Union{Nothing,Matrix{Float64}}

The frame's V-weighted mean ψ_n (3×order; `criterion["mean_psi"]` of nested tables, x_c(D) = q_c + Σ Dⁿ m_n), or `nothing` if the table does not record it.
"""
function table_mean_psi(t::ZoomTable)
    haskey(t.criterion, "mean_psi") || return nothing
    v = Float64.(t.criterion["mean_psi"])
    length(v) == 3 * t.lpt_order || return nothing
    return reshape(v, 3, t.lpt_order)
end

"x_c(D_k) − q_c (3×N_t, Float64), whatever the storage frame: the frame position relative to the target (ADR-0008 P6a; consumers never subtract big absolutes themselves)."
table_xc_rel(t::ZoomTable) = t.x_c_frame == "relative" ? t.x_c : t.x_c .- t.q_c
"Absolute x_c(D_k) (3×N_t), for output bookkeeping only (Float64: exact to ~level 35)."
table_xc_abs(t::ZoomTable) = t.x_c_frame == "relative" ? t.x_c .+ t.q_c : t.x_c

"""
    shell_psi_rel(t::ZoomTable) -> Union{Nothing,Vector{Matrix{Float64}}}

Zone-S displacements relative to the frame, ψ_n − m_n for n = 1..order (ψ1, ψ2, ψ_higher...), whatever the storage frame: as stored for `shell_psi_frame == "relative"`,
else computed from the absolute ψ and `table_mean_psi` (`nothing` if the table has no recorded mean, e.g. the lattice generator's tables: use the absolute path there).
"""
function shell_psi_rel(t::ZoomTable)
    ps = vcat([t.shell.psi1, t.shell.psi2], t.shell.psi_higher)[1:t.lpt_order]
    t.shell_psi_frame == "relative" && return ps
    m = table_mean_psi(t)
    m === nothing && return nothing
    return [ps[o] .- m[:, o] for o in 1:t.lpt_order]
end
