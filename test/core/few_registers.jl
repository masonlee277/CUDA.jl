using CUDA, Test
using CUDACore: CUDACore, FEWER_REGISTERS, register_use, warps_that_fit

@testset "warps that fit" begin
    @test warps_that_fit.((16, 32, 40, 48, 64, 72, 80, 88, 96, 128, 160, 255)) ==
          (64, 64, 48, 40, 32, 28, 24, 20, 20, 16, 12, 8)
end

@testset "what `ptxas` says" begin
    log = """
        ptxas info    : (C7519) Overriding maximum register limit 256 for 'gpu_f' with 96 of maxnreg directive
        ptxas info    : Function properties for gpu_f
        ptxas         .     8 bytes stack size, 0 bytes min stack size, 24 bytes spill stores, 16 bytes spill loads
        ptxas info    : Used 80 registers, used 0 barriers, 368 bytes cmem[0]
        ptxas info    : Function properties for part_of_f
        ptxas         .     0 bytes stack size, 0 bytes spill stores, 0 bytes spill loads
        ptxas info    : Used 96 registers
        """
    @test register_use(log) == (96, 40)
    @test register_use(strip(log)) == (96, 40)      # as `run_and_collect` returns it
    @test register_use("") == (0, 0)
end

# all of the N values are needed at the end again, in another order
@inline function mix(x::NTuple{N,Float32}, rounds) where {N}
    y = x
    for _ in 1:rounds
        y = ntuple(@inline(n -> muladd(y[n], x[N + 1 - n], sqrt(abs(y[mod1(n + 7, N)])))), Val(N))
    end
    return sum(y)
end
function hold_values(out, a, ::Val{N}, rounds) where {N}
    i = threadIdx().x
    x = ntuple(@inline(n -> @inbounds a[i + 32 * (n - 1)]), Val(N))
    @inbounds out[i] = mix(x, rounds)
    return
end

@testset "a limit is the most that a kernel may have" begin
    a, out = CuArray(rand(Float32, 32 * 24)), CUDA.zeros(Float32, 32)
    function compiled(switched_off; options...)
        withenv("AEOLUS_INFRA_DISABLE" => switched_off) do
            CUDACore.read_switches!()
            kernel = @cuda launch=false options... hold_values(out, a, Val(24), 3)
            kernel(out, a, Val(24), 3; threads=32)
            return CUDA.registers(kernel), CUDA.memory(kernel).local, Array(out)
        end
    end
    try
        registers, spilled, expected = compiled(nothing)
        # there is room for more warps without a spill, or with the least that has to be spilled
        for maxregs in (128, 40)
            (most, spilled_with_most, same) = compiled("F112"; maxregs)
            (fewer, spilled_with_fewer, same_again) = compiled(nothing; maxregs)
            @test expected == same == same_again
            @test spilled_with_fewer <= spilled_with_most
            @test warps_that_fit(fewer) >= warps_that_fit(most)
        end
        # without a limit nothing changes
        @test compiled("F112") == (registers, spilled, expected)
    finally
        CUDACore.read_switches!()
    end
end
