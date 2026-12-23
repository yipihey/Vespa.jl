# Extract the crop geometry (no field data) of a reference species.jls: <ref species.jls> <out geom.jls>   (the R7 L28 file is 25 GB; species_post needs only q_ref, RT and the per-level windows)
using ZoomLPT, Serialization, Printf
const SPc = ZoomLPT.Species
R = deserialize(ARGS[1])
lv = Dict{Int,Any}()
for (l, Lr) in R.levels
    sparse = Lr.rb isa SPc.BlockArr
    lv[l] = (; dx=Lr.dx, first=Lr.first, n=Lr.n, sparse, B=sparse ? Lr.rb.B : 0, keep=sparse ? BitArray(b !== nothing for b in Lr.rb.grid) : nothing)
    @printf("L%d dx %.4e n %s sparse %s %s\n", l, Lr.dx, string(Lr.n), sparse, sparse ? "blocks kept $(count(lv[l].keep)) of $(length(lv[l].keep))" : "")
end
serialize(ARGS[2], (; q_ref=R.q_ref, RT=R.RT, npart=R.npart, db_shift=R.db_shift, lamr0=R.lamr0, lmax=R.lmax, levels=lv, geom_only=true))
println("===== EXIT 0 =====")
