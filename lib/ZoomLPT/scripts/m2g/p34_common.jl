using Printf, Statistics, KernelAbstractions, CUDA
include(joinpath(@__DIR__, "../../src/m2g_ic.jl"))
using .M2GIC
const MG_ = M2GIC.M2GMG
const NB = 4
function read_meta(refdir)
    geo = Dict{Int,MG_.Geo}()
    for l in eachline(joinpath(refdir, "log.txt"))
        p = split(l)
        if length(p) >= 13 && p[1] == "D" && p[2] == "f"
            geo[parse(Int, p[3])] = MG_.Geo((parse(Int, p[4]), parse(Int, p[5]), parse(Int, p[6])), (parse(Int, p[8]), parse(Int, p[9]), parse(Int, p[10])))
        end
    end
    return geo
end
function readref(refdir, tag, l, g; gh=false)
    n = g.n; d = gh ? (n[3]+2NB, n[2]+2NB, n[1]+2NB) : (n[3], n[2], n[1])
    A = Array{Float64,3}(undef, d...)
    open(io -> read!(io, A), joinpath(refdir, @sprintf("%s_L%02d.f64", tag, l)))
    return A
end
# padded host array from an interior one (ghost zeros)
function pad(A)
    P = zeros(eltype(A), size(A) .+ 2NB); P[NB+1:end-NB, NB+1:end-NB, NB+1:end-NB] .= A; P
end
inter(a, g) = Float64.(Array(a)[NB+1:NB+g.n[3], NB+1:NB+g.n[2], NB+1:NB+g.n[1]])
relrms(a, b) = sqrt(sum(abs2, a .- b) / length(a)) / sqrt(sum(abs2, b) / length(b))
dev(be, T, A) = (d = KernelAbstractions.allocate(be, T, size(A)...); copyto!(d, T.(A)); d)
