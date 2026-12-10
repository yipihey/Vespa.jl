# compare two GAS_PDUMP files (BAM_COMPACT gate): positions px+cx in Float64, velocities; units: box, finest cell = 2^-LF (default 28)
# usage: julia cmp_pdump.jl A/pdump.bin B/pdump.bin [LF]
function rd(f)
    open(f) do io
        n = read(io, Int64); nc = read(io, Int64); a = read(io, Float64)
        cols = [read!(io, Vector{Float32}(undef, n)) for _ in 1:nc]
        (; n, nc, a, cols)
    end
end
A = rd(ARGS[1]); B = rd(ARGS[2]); LF = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 28; cell = 2.0^-LF
@assert A.n == B.n && A.nc == B.nc
println("n=$(A.n) a_A=$(A.a) a_B=$(B.a)")
pos(R, d) = R.nc == 9 ? Float64.(R.cols[d]) .+ Float64.(R.cols[3 + d]) : Float64.(R.cols[d])
vo = A.nc == 9 ? 7 : 4
for d in 1:3
    dx = abs.(pos(A, d) .- pos(B, d)); dv = abs.(Float64.(A.cols[vo + d - 1]) .- Float64.(B.cols[vo + d - 1]))
    println("dim $d: max|dx| = $(maximum(dx) / cell) finest cells, rms = $(sqrt(sum(abs2, dx) / A.n) / cell); max|dv| = $(maximum(dv)) (|v|max $(maximum(abs, Float64.(A.cols[vo + d - 1]))))")
end
