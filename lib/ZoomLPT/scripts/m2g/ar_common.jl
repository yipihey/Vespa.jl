# audit_restrict shared helpers
function meta(d)
    lev = Dict{Int,Any}()
    for ln in eachline(joinpath(d, "meta.txt")); t = split(ln); (isempty(t) || t[1] != "L") && continue
        v = parse.(Int, t[2:end]); lev[v[1]] = (; p_abs=Tuple(v[14:16]), p_n=Tuple(v[17:19])); end
    return lev
end
rd(dir, l, n) = (A = Array{Float32,3}(undef, n[3], n[2], n[1]); read!(joinpath(dir, @sprintf("f_L%02d.f32", l)), A); Float64.(A))
R(f) = (n = size(f) .÷ 2; [0.125 * sum(f[2k-1:2k, 2j-1:2j, 2i-1:2i]) for k in 1:n[1], j in 1:n[2], i in 1:n[3]])
# covered index ranges (z,y,x Julia order) of level l inside level l-1 array
cov(m, l) = (o = (m[l].p_abs .÷ 2) .- m[l-1].p_abs; n = m[l].p_n .÷ 2; (o[3]+1:o[3]+n[3], o[2]+1:o[2]+n[2], o[1]+1:o[1]+n[1]))
