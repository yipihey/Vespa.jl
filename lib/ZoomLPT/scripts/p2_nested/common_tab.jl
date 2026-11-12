# nested-table helpers shared by the P2 analysis scripts (GPU project)
using ZoomLPT, Printf, Statistics, LinearAlgebra
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common_p2.jl"))

"Read a 1LPT/2LPT MUSIC pair (directories under P2DIR) and build the nested sources about q_ref (Mpc/h)."
function p2_read_nested(name1, name2; q_ref, order=2, near=(37.0, 52.0, 44.0))
    d1 = joinpath(P2DIR, name1); d2 = joinpath(P2DIR, name2)
    sh = ZL.music_domain_shift(joinpath(d1, "music.conf_log.txt"))
    D = ZL.music_dplus_start(joinpath(d1, "music.conf_log.txt"))
    fl = (:delta, :dx, :dy, :dz)
    m1 = ZL.read_music_generic(joinpath(d1, "ic.hdf5"); boxlength=P2_BOX, shift=sh, fields=fl)
    m2 = order >= 2 ? ZL.read_music_generic(joinpath(d2, "ic.hdf5"); boxlength=P2_BOX, shift=sh, fields=fl) : nothing
    if q_ref isa Symbol && q_ref === :finest      # centre of the finest patch (MUSIC quantises the region)
        q_ref = collect(ZL.music_level_center(m1, m1.levelmax; near=near))
    end
    return ZL.nested_sources(m1, m2; q_ref, D), (; shift=sh, D, m1, q_ref)
end
rms_g(g) = sqrt(mean(sum(abs2, g; dims=1)))
