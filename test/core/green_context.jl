using CUDACore: CUDACore, CuGreenContext, split_sm_resources, sm_count, sm_partition_granularity,
                green_ctx_fork_join!, AutoTuneGreenContext, retune!, active_split

if CUDA.driver_version() >= v"12.4"

info = sm_partition_granularity(device())
small = 2 * info.granularity

@testset "splitting SMs" begin
    # equal parts, all groups of SMs in two parts, and unequal parts that leave SMs over
    all_groups = info.sm_count ÷ info.granularity * info.granularity
    for counts in ((small, small), (all_groups - small, small), (2 * small, small))
        resources = split_sm_resources(device(), counts)
        contexts = map(resource -> CuGreenContext(device(), resource), resources)
        @test map(sm_count, contexts) == counts
        foreach(CUDA.unsafe_destroy!, contexts)
    end
end

@testset "leftover SMs" begin
    # 132 SMs in groups of 8 leave 4 over, 40 SMs in groups of 2 leave none
    @test CUDACore._spare_sms(132, 8, (88, 40)) == 4
    @test CUDACore._spare_sms(40, 2, (28, 12)) == 0
    @test CUDACore._spare_sms(132, 8, (64, 56)) == 0    # leaves out a group of 8

    gran = info.granularity
    groups = info.sm_count ÷ gran
    leftover = info.sm_count - groups * gran
    # the largest partition gets them, wherever it is
    for counts in ((groups - 2, 2), (2, groups - 2), (1, groups - 3, 2))
        requested = gran .* counts
        resources = split_sm_resources(device(), requested; backfill=true)
        contexts = map(resource -> CuGreenContext(device(), resource), resources)
        extra = CUDA.driver_version() >= v"13.0" ? leftover : 0
        @test map(sm_count, contexts) == map(n -> n == maximum(requested) ? n + extra : n, requested)
        foreach(CUDA.unsafe_destroy!, contexts)
    end
end

@testset "fork and join" begin
    contexts = map(resource -> CuGreenContext(device(), resource), split_sm_resources(device(), (small, small)))
    streams = map(CuStream, contexts)
    a, b, c = CUDA.ones(Int, 1024), CUDA.ones(Int, 1024), CUDA.zeros(Int, 1024)

    branches = (() -> (a .+= 1; nothing), () -> (b .+= 2; nothing))
    green_ctx_fork_join!(stream(), streams..., branches...)
    c .= a .+ b     # ordered after both branches
    @test Array(c) == fill(5, 1024)

    exec = instantiate(capture(() -> green_ctx_fork_join!(stream(), streams..., branches...)))
    exec()
    c .= a .+ b
    @test Array(c) == fill(8, 1024)
end

@testset "tuned split" begin
    tuned = AutoTuneGreenContext(device())
    @test active_split(tuned) === nothing
    # equally long halves gain the most from overlapping
    @test retune!(tuned, 100, 100)
    @test sum(active_split(tuned)) <= info.sm_count
    # a negligible half is not worth a split
    @test retune!(tuned, 100, 0.001)
    @test active_split(tuned) === nothing
end

end
