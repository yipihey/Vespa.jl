# memaudit.jl — device-memory inventory of a live object graph (HybridZoom / GasZoom / AMRHierarchy / anything).
#
# `memaudit(roots...; io, top)` walks the object graph (mutable/immutable structs, Dicts, Arrays, tuples, Refs), finds every
# device array (backend != CPU), de-duplicates arrays that are reachable by several paths (counted once, at the first path) and
# prints bytes grouped by a normalised path ("hier.levels[#].Do", indices replaced by #), plus the total against what the CUDA
# pool reports.  Opt-in diagnostic (run_gas.jl: GAS_MEMAUDIT=1); never called on a hot path.
import KernelAbstractions as _KAm

const _AUDIT_SKIP = Union{Module,Type,Symbol,String,Number,Char,Nothing,Missing,Task,Core.TypeName}   # closures (Function structs) ARE walked: their captured arrays (e.g. the shifted tier selections) count

function _is_device_array(x)
    x isa AbstractArray || return false
    x isa Array && return false
    try
        return !(_KAm.get_backend(x) isa _KAm.CPU)
    catch
        return false
    end
end

_audit_key(k::Symbol) = k
_audit_key(k::Tuple) = (i = findfirst(x -> x isa Symbol, k); i === nothing ? (isempty(k) ? "()" : "tuple") : string(k[i]))
_audit_key(k) = "{key}"

function _audit_walk!(acc::Dict{String,Tuple{Int,Int}}, seen::IdDict{Any,Bool}, x, path::String, depth::Int)
    (x isa _AUDIT_SKIP || depth > 12) && return
    if x isa AbstractArray
        if _is_device_array(x)
            # views / reshapes share the parent's memory: count the parent once
            p = x
            while p isa Base.SubArray || p isa Base.ReshapedArray
                p = parent(p)
            end
            haskey(seen, p) && return
            seen[p] = true
            k = replace(path, r"\[\d+\]" => "[#]")
            n, b = get(acc, k, (0, 0))
            acc[k] = (n + 1, b + length(p) * sizeof(eltype(p)))
            return
        end
        if x isa Array && !isbitstype(eltype(x))
            haskey(seen, x) && return
            seen[x] = true
            for (i, v) in enumerate(x)
                isassigned(x, i) && _audit_walk!(acc, seen, v, string(path, "[", i, "]"), depth + 1)
            end
        end
        return
    end
    isbits(x) && return
    if x isa AbstractDict
        haskey(seen, x) && return
        seen[x] = true
        for (k, v) in x
            _audit_walk!(acc, seen, v, string(path, ".", _audit_key(k)), depth + 1)
        end
        return
    end
    T = typeof(x)
    if x isa Ref
        _audit_walk!(acc, seen, x[], path, depth + 1); return
    end
    if x isa Core.Box
        _audit_walk!(acc, seen, x.contents, path, depth + 1); return
    end
    (isstructtype(T) && fieldcount(T) > 0) || return
    if ismutable(x)
        haskey(seen, x) && return
        seen[x] = true
    end
    for f in fieldnames(T)
        isdefined(x, f) || continue
        _audit_walk!(acc, seen, getfield(x, f), string(path, ".", f), depth + 1)
    end
    return
end

"""
    memaudit(roots::Pair{String,<:Any}...; io = stdout, top = 40) -> Dict

Device-memory inventory: `memaudit("hz" => hz, "gs" => gs)`.  Returns path => (narrays, bytes).
"""
function memaudit(roots::Pair...; io = stdout, top::Int = 40)
    acc = Dict{String,Tuple{Int,Int}}(); seen = IdDict{Any,Bool}()
    for (name, r) in roots
        _audit_walk!(acc, seen, r, String(name), 0)
    end
    tot = sum((b for (_, (_, b)) in acc); init = 0)
    println(io, "── memaudit: ", length(acc), " device-array groups, total ", round(tot / 2^30; digits = 3), " GiB ──")
    for (k, (n, b)) in first(sort!(collect(acc); by = p -> -p[2][2]), top)
        println(io, rpad(k, 58), lpad(n, 6), " arrays  ", lpad(round(b / 2^30; digits = 3), 9), " GiB  ", lpad(round(100 * b / max(tot, 1); digits = 1), 5), " %")
    end
    flush(io)
    return acc
end
export memaudit

"`memaudit` over the given roots plus every module-level constant of BlockAMR (and `mods`): caches (`_TOP64BUF`, `_BSMG_SCRATCH`, `PFCACHE`, …) under the prefix `G.`."
function memaudit_all(roots::Pair...; mods = (@__MODULE__,), kw...)
    gl = Pair[]
    for M in mods, n in names(M; all = true)
        (n === :_BACKENDS || n === :_OVL || n === :_AUDIT_SKIP) && continue
        isdefined(M, n) || continue
        isconst(M, n) || continue
        v = getfield(M, n)
        (v isa _AUDIT_SKIP || v isa Module) && continue
        v isa AbstractDict && isempty(v) && continue
        push!(gl, string("G.", nameof(M), ".", n) => v)
    end
    return memaudit(roots..., gl...; kw...)
end
export memaudit_all
