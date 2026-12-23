# DIAGNOSTIC: band decomposition of the padding difference D = B - A of a stage on a Hann-windowed cube at the CENTRE of box B (distance >= (n_B - S)/2 from the edge).
#   julia -t 32 --project=../p10 diag_pad_spec.jl <meta A> <out A> <meta B> <out B> <stage> <lo> <hi> [S=128]
# bands in wavelength lambda (cells of the level): [>48), [24,48), [12,24), [6,12), [3,6), [<3];  per band: sqrt(power of D / power of A) and the share of D's power; MUSIC splice: parent for lambda > 24 cells, blend 12-24, own noise below 12.
using Printf, Mmap, FFTW
FFTW.set_num_threads(16)
function rmeta(d)
    lev = Dict{Int,NamedTuple}(); for ln in eachline(joinpath(d, "meta.txt")); t = split(ln); (isempty(t) || t[1] != "L") && continue
        v = parse.(Int, t[2:end]); lev[v[1]] = (; tfa=Tuple(v[5:7]), tfn=Tuple(v[8:10]), pa=Tuple(v[14:16]), pn=Tuple(v[17:19])); end; lev
end
mA, oA, mB, oB, st = ARGS[1:5]; lo = parse(Int, ARGS[6]); hi = parse(Int, ARGS[7]); S = length(ARGS) >= 8 ? parse(Int, ARGS[8]) : 128
CD = parse(Int, get(ENV, "DIAG_CUBE_D", "0"))
NYQ = get(ENV, "DIAG_NYQ", "0") == "1"      # bands of max(|kx|,|ky|,|kz|)/Nyquist: <0.5, 0.5-0.75, 0.75-0.9, 0.9-0.97, 0.97-1, ==1 (the Nyquist planes)
LA = rmeta(mA); LB = rmeta(mB); EDG = [1e9, 48, 24, 12, 6, 3, 0.0]
tfst = st in ("noise", "y0", "y")
function load(dir, L, l)
    n = tfst ? L[l].tfn : L[l].pn; o = tfst ? L[l].tfa : L[l].pa
    st == "x" ? (open(io -> Mmap.mmap(io, Array{Float32,3}, (n[3] + 8, n[2] + 8, n[1] + 8)), joinpath(dir, "icall", "xv", @sprintf("x_0_L%02d.f32", l))), o, 4, n) :
    st == "u1" ? (open(io -> Mmap.mmap(io, Array{Float64,3}, (n[3] + 8, n[2] + 8, n[1] + 8)), joinpath(dir, "stages", @sprintf("u1_L%02d.f64", l))), o, 4, n) :
    (open(io -> Mmap.mmap(io, Array{Float32,3}, (n[3], n[2], n[1])), joinpath(dir, "stages", @sprintf("%s_L%02d.f32", st, l))), o, 0, n)
end
han(n) = [0.5 - 0.5cos(2π * (i - 0.5) / n) for i in 1:n]
@printf("stage %s  A=%s B=%s  cube S=%d at the centre of B\nlevel  dmin | per band lambda[cells] %s : sqrt(P_D/P_A) (share of D power)\n", st, oA, oB, S, join(["$(EDG[i])-$(EDG[i+1])" for i in 1:6], " | "))
for l in lo:hi
    haskey(LA, l) && haskey(LB, l) || continue
    A, oa, ga, na = load(oA, LA, l); B, ob, gb, nb = load(oB, LB, l)
    S_ = min(S, minimum(nb) - 8); c = ntuple(r -> ob[r] + nb[r] ÷ 2, 3); org = ntuple(r -> c[r] - S_ ÷ 2, 3)
    CD > 0 && (org = (ob[1] + CD, org[2], org[3]))      # DIAG_CUBE_D = d: the cube's face nearest to B's x-edge lies d cells inside it (other axes centred)
    ia = ntuple(r -> mod(org[r] - oa[r], 2^l) , 3); ib = ntuple(r -> org[r] - ob[r], 3)
    w = han(S_); a = Array{Float64}(undef, S_, S_, S_); d = similar(a)
    for i in 1:S_, j in 1:S_, k in 1:S_
        va = Float64(A[k+ia[3]+ga, j+ia[2]+ga, i+ia[1]+ga]); vb = Float64(B[k+ib[3]+gb, j+ib[2]+gb, i+ib[1]+gb]); ww = w[i] * w[j] * w[k]
        a[k, j, i] = va * ww; d[k, j, i] = (vb - va) * ww
    end
    a .-= sum(a) / length(a) * 0; Fa = rfft(a); Fd = rfft(d)
    pa = zeros(6); pd = zeros(6); nh = S_ ÷ 2 + 1
    for i in 1:S_, j in 1:S_, k in 1:nh
        kx = i - 1 > S_ ÷ 2 ? i - 1 - S_ : i - 1; ky = j - 1 > S_ ÷ 2 ? j - 1 - S_ : j - 1; kz = k - 1; kk = sqrt(kx^2 + ky^2 + kz^2); kk == 0 && continue
        if NYQ
            q = max(abs(kx), abs(ky), kz) / (S_ ÷ 2); b = q < 0.5 ? 1 : q < 0.75 ? 2 : q < 0.9 ? 3 : q < 0.97 ? 4 : q < 1 ? 5 : 6
        else
            lam = S_ / kk; b = 1; while b < 6 && lam < EDG[b+1]; b += 1; end
        end
        wt = (kz == 0 || kz == S_ ÷ 2) ? 1.0 : 2.0
        pa[b] += wt * abs2(Fa[k, j, i]); pd[b] += wt * abs2(Fd[k, j, i])
    end
    @printf("L%02d %5d | %s\n", l, CD > 0 ? CD : (minimum(nb) - S_) ÷ 2, join([@sprintf("%.2e (%.2f)", sqrt(pd[b] / max(pa[b], 1e-300)), pd[b] / sum(pd)) for b in 1:6], " | ")); flush(stdout)
end
