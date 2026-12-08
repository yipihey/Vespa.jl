# threaded elementwise kernels of species_post.jl (typed arguments = function barriers; the per-element expressions are those of the original broadcasts)
"sum(w .* P[a, :]) with the product vector built threaded (sum() of the materialised Vector: same pairwise order as the original)"
function wprod_sum!(tmp::Vector{Float64}, w::Vector{Float64}, P::Matrix{Float64}, a::Int)
    Threads.@threads for e in eachindex(tmp); @inbounds tmp[e] = w[e] * P[a, e]; end
    return sum(tmp)
end
"out = ca .* A .+ cb .* B"
function lin2!(out::Matrix{Float64}, ca::Float64, A::Matrix{Float64}, cb::Float64, B::Matrix{Float64})
    Threads.@threads for e in 1:size(out, 2)
        @inbounds for c in 1:3; out[c, e] = ca * A[c, e] + cb * B[c, e]; end
    end
    return out
end
"""
out[c, e] = y * (X - mx): y = (Y - Q) (Q given), Y (Q === nothing, yshift = nothing) or (Y - yshift) (the squared deviation x .* x with x = dpm)
"""
function devprod!(out::Matrix{Float64}, Y::Matrix{Float64}, Q, X::Matrix{Float64}, mx::Vector{Float64}; yshift=nothing)
    Threads.@threads for e in 1:size(out, 2)
        @inbounds for c in 1:3
            y = Q === nothing ? (yshift === nothing ? Y[c, e] : Y[c, e] - yshift[c]) : Y[c, e] - Q[c, e]
            out[c, e] = y * (X[c, e] - mx[c])
        end
    end
    return out
end
"out = Xold .+ k .* ((A - ma) - (B - mb))"
function corr!(out::Matrix{Float64}, Xold::Matrix{Float64}, A::Matrix{Float64}, ma::Vector{Float64}, B::Matrix{Float64}, mb::Vector{Float64}, k::Float64)
    Threads.@threads for e in 1:size(out, 2)
        @inbounds for c in 1:3; out[c, e] = Xold[c, e] + k * ((A[c, e] - ma[c]) - (B[c, e] - mb[c])); end
    end
    return out
end
