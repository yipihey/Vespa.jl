# test_stream_layout.jl — layout (a) S1: property test of the segment allocator (pure host data structure).
using Random
@testset "seg layout allocator (S1)" begin
    BA = BlockAMR
    for (seed, cap) in ((1, 8), (2, 16), (3, 5), (4, 64))
        rng = Xoshiro(seed)
        keys0 = sort!(unique(rand(rng, UInt64, 60)))
        L, slots = BA.seg_build(keys0, cap, 0.75)
        @test BA.seg_check(L)
        # model: key => (slot, payload); payload follows the block through moves
        model = Dict{UInt64,Tuple{Int32,Int}}(k => (slots[i], i) for (i, k) in enumerate(keys0))
        data = Dict{Int32,Int}(slots[i] => i for i in eachindex(keys0))      # slot -> payload (the "host pool")
        pid = length(keys0)
        function apply_moves!(moved)
            # all old slots read before any write (a real mover copies through a scratch list)
            vals = [(old, new, data[old]) for (old, new) in moved]
            for (old, _, _) in vals; delete!(data, old); end
            for (_, new, v) in vals; data[new] = v; end
            for k in collect(keys(model))
                c = L.chunks[BA.seg_chunk_of_key(L, k)]; j = searchsortedfirst(c.keys, k)
                model[k] = (Int32(BA._seg_base(L, c) + c.live[j]), model[k][2])
            end
        end
        for it in 1:3000
            r = rand(rng)
            if r < 0.45 || isempty(model)
                k = rand(rng, UInt64); haskey(model, k) && continue
                s = BA.seg_alloc!(L, k)
                apply_moves!(BA.seg_take_moves!(L))
                @test !haskey(data, s)
                pid += 1; data[s] = pid; model[k] = (s, pid)
            elseif r < 0.85
                k = rand(rng, collect(keys(model)))
                s = BA.seg_free!(L, k)
                @test s == model[k][1]
                delete!(model, k); delete!(data, s)
            elseif r < 0.93
                ci = rand(rng, 1:length(L.chunks))
                BA.seg_compact!(L, ci); apply_moves!(BA.seg_take_moves!(L))
            else
                ci = rand(rng, 1:max(length(L.chunks) - 1, 1))
                if ci < length(L.chunks) && length(L.chunks[ci].live) + length(L.chunks[ci + 1].live) <= cap
                    BA.seg_merge!(L, ci); apply_moves!(BA.seg_take_moves!(L))
                end
            end
            it % 97 == 0 && BA.seg_check(L)
            # rank order == key order, slot -> payload intact
            ranks = BA.seg_ranks(L)
            @test length(ranks) == length(model)
            if it % 50 == 0
                ks = sort!(collect(keys(model)))
                @test [model[k][1] for k in ks] == ranks
                @test all(data[model[k][1]] == model[k][2] for k in ks)
            end
        end
        @test BA.seg_check(L)
        @test BA.seg_roff(L)[end] + length(L.chunks[end].live) == length(model)
    end
end

@testset "seg layout: net move composition over a whole regrid (alloc into vacated slots, repeated splits)" begin
    BA = BlockAMR
    for (seed, cap) in ((11, 4), (12, 8), (13, 5))
        rng = Xoshiro(seed)
        keys0 = sort!(unique(rand(rng, UInt64, 40)))
        L, slots = BA.seg_build(keys0, cap, 0.5)
        orig = Dict{UInt64,Int32}(k => slots[i] for (i, k) in enumerate(keys0))     # original block => its slot at the start
        alive = Set(keys0)
        for it in 1:400
            r = rand(rng)
            if r < 0.55
                k = rand(rng, UInt64); k in alive && continue
                BA.seg_alloc!(L, k); push!(alive, k)
            elseif r < 0.9 && !isempty(alive)
                k = rand(rng, collect(alive)); BA.seg_free!(L, k); delete!(alive, k)
            elseif r < 0.95
                BA.seg_compact!(L, rand(rng, 1:length(L.chunks)))
            else
                ci = rand(rng, 1:max(length(L.chunks) - 1, 1))
                ci < length(L.chunks) && length(L.chunks[ci].live) + length(L.chunks[ci + 1].live) <= cap && BA.seg_merge!(L, ci)
            end
        end
        net = Dict{Int32,Int32}(BA.seg_compose(L.moved))
        BA.seg_check(L)
        for (k, s0) in orig
            k in alive || continue
            c = L.chunks[BA.seg_chunk_of_key(L, k)]; j = searchsortedfirst(c.keys, k)
            fin = Int32(BA._seg_base(L, c) + c.live[j])
            @test get(net, s0, s0) == fin
        end
    end
end
