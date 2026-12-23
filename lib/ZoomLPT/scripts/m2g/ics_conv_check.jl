using ZoomLPT, Printf, Statistics, LinearAlgebra
include("/home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/scripts/m2g/ics_common.jl")
const ZL = ZoomLPT; const NB = 4
function main(dump, outdir)
meta = read_m2g_meta(dump); ip="/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5"
d = dense_cells(ip); ic = ZL.read_deep_zoom_ics(ip)
println("read dense: ", size(ic.xrel), " a_start ", ic.a_start)
Δd = ic.xrel .- ic.q; pd = ic.prel
for l in 27:-1:19
    sel = findall(==(l), d.lev); st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l
    # keep covered, and subsample up to 400k
    cov = Int[]
    for e in sel
        ok = true; for a in 1:3; r = mod(d.tt[a,e]-st[a], nl); (r>=nl÷2) && (r-=nl); (r<0||r>=pn[a]) && (ok=false); end
        ok && push!(cov, e)
    end
    isempty(cov) && (println("L$l: no covered"); continue)
    cov = cov[1:max(1,length(cov)÷300000):end]
    X = zeros(length(cov),3); V = zeros(length(cov),3)
    for c in 0:2
        A = Array{Float32,3}(undef, pn[3]+2NB, pn[2]+2NB, pn[1]+2NB); open(io->read!(io,A), joinpath(outdir, @sprintf("x_%d_L%02d.f32", c, l)))
        B = Array{Float32,3}(undef, pn[3]+2NB, pn[2]+2NB, pn[1]+2NB); open(io->read!(io,B), joinpath(outdir, @sprintf("v_%d_L%02d.f32", c, l)))
        for (n,e) in enumerate(cov)
            i = mod(d.tt[1,e]-st[1],nl); j = mod(d.tt[2,e]-st[2],nl); k = mod(d.tt[3,e]-st[3],nl)
            X[n,c+1] = A[k+1+NB,j+1+NB,i+1+NB]; V[n,c+1] = B[k+1+NB,j+1+NB,i+1+NB]
        end
    end
    s = ""
    for c in 1:3
        y = Δd[c, cov]; x = X[:,c]*16384; xm = mean(x); ym = mean(y)
        slope = sum((x.-xm).*(y.-ym))/sum((x.-xm).^2); res = y .- ym .- slope.*(x.-xm)
        pv = pd[c, cov]; v = V[:,c]; vm=mean(v); pm=mean(pv); sl2 = sum((v.-vm).*(pv.-pm))/sum((v.-vm).^2); res2 = pv.-pm.-sl2.*(v.-vm)
        s *= @sprintf(" c%d: xslope %.5f resid/rms %.2e | pslope %.5e resid/rms %.2e;", c, slope, sqrt(mean(res.^2))/std(y), sl2, sqrt(mean(res2.^2))/std(pv))
    end
    println("L$l n=$(length(cov))", s)
end
end
main(ARGS[1], ARGS[2])
