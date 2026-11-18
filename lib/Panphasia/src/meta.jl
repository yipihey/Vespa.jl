# meta.jl — the level geometry from a MUSIC2-deep noise dump's meta.txt (noise_only / noise_external), and the MUSIC noise file reader.

"""
    music_meta(dir) -> (; levelmin, levelmax, margin, levelmin_final, shift, descriptor, lev)

meta.txt of a MUSIC noise dump.  `levelmin_final`, `shift`, `descriptor` are written by music2-deep-fast >= Panphasia-GPU; for older dumps they
are taken from `conflog` (music.conf_log.txt: "Domain will be shifted by (...)") and `descriptor` / `levelmin_final` keywords.
"""
function music_meta(dir; conflog=nothing, descriptor=nothing, levelmin_final=nothing)
    kv = Dict{String,String}(); lev = Dict{Int,Any}()
    for l in readlines(joinpath(dir, "meta.txt"))
        startswith(l, "#") && continue
        t = split(l)
        isempty(t) && continue
        if t[1] == "L"
            v = parse.(Int, t[2:end])
            lev[v[1]] = (; tf_off=Tuple(v[2:4]), tf_abs=Tuple(v[5:7]), tf_n=Tuple(v[8:10]))
        else
            kv[t[1]] = join(t[2:end], " ")
        end
    end
    lmin = parse(Int, kv["levelmin"])
    shift = haskey(kv, "shift") ? Tuple(parse.(Int, split(kv["shift"]))) : nothing
    if shift === nothing
        conflog === nothing && error("Panphasia: meta.txt has no shift; pass conflog = music.conf_log.txt")
        m = match(r"Domain will be shifted by \((-?\d+), (-?\d+), (-?\d+)\)", read(conflog, String))
        shift = (parse(Int, m[1]), parse(Int, m[2]), parse(Int, m[3]))
    end
    desc = haskey(kv, "descriptor") ? kv["descriptor"] : descriptor
    desc === nothing && error("Panphasia: no descriptor")
    lf = haskey(kv, "levelmin_final") ? parse(Int, kv["levelmin_final"]) : (levelmin_final === nothing ? lmin : levelmin_final)
    return (; levelmin=lmin, levelmax=parse(Int, kv["levelmax"]), margin=parse(Int, kv["margin"]), levelmin_final=lf, shift, descriptor=desc, lev)
end
"the LevelGeom of MUSIC level l of a noise dump (the padded TF patch; the whole top grid at levelmin)"
function level_geom(meta, l::Int)
    lv = meta.lev[l]
    n = l == meta.levelmin ? lv.tf_n : lv.tf_n .+ 2 * meta.margin
    return level_geom(Descriptor(meta.descriptor), l; levelmin=meta.levelmin, levelmin_final=meta.levelmin_final, ileft=lv.tf_abs, n,
                      margin=meta.margin, shift=meta.shift)
end
"read MUSIC's noise_LXX.bin (C order [x][y][z_p], Float64) as Julia (z, y, x)"
function read_music_noise(dir, l, n::NTuple{3,Int})
    nzp = 2 * (n[3] ÷ 2 + 1)
    raw = Array{Float64,3}(undef, nzp, n[2], n[1])
    open(io -> read!(io, raw), joinpath(dir, @sprintf("noise_L%02d.bin", l)))
    return raw[1:n[3], :, :]
end
