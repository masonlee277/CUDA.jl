using CUDACore: raised_register_limit, with_register_limit

report(registers, stack) =
    "ptxas info    : Used $registers registers, used 0 barriers, $stack bytes cumulative stack size\n"

@testset "limits that spill" begin
    raise(sm, limit, stack; registers=limit, asm="") =
        raised_register_limit(sm, limit, asm, report(registers, stack))

    # 32 warps of 32 threads with 104 and 184 KiB, of a cache of 256 KiB
    @test raise(sm"90a", 64, 104) === nothing
    @test raise(sm"90a", 64, 184) == 72
    @test raise(sm"100a", 72, 120) === nothing
    @test raise(sm"100a", 72, 128) == 80
    # two kernels that were measured on a device with 64 KiB: the first is fastest with 64 registers,
    # the second with 80 or more
    @test raise(sm"75", 64, 24) === nothing
    @test raise(sm"75", 64, 72) == 72
    @test raise(sm"75", 72, 32) == 80
    @test raise(sm"75", 80, 8) === nothing
    # fewer registers than allowed leave room for more warps
    @test raise(sm"90a", 128, 200) === nothing
    @test raise(sm"90a", 128, 200; registers=96) == 168

    # one or more warps less in each part, up to all registers that a thread can have
    @test raise(sm"90a", 64, 328) == 96
    @test raise(sm"90a", 64, 480) == 128
    @test raise(sm"90a", 64, 4096) == 253
    @test raise(sm"90a", 253, 4096) === nothing
    # 11 and 12 warps in a part have the same number of registers
    @test raise(sm"90a", 40, 70; registers=32) == 48

    # arrays of the kernel don't get smaller with more registers
    @test raise(sm"90a", 128, 300) == 168
    @test raise(sm"90a", 128, 300; asm=".local .align 8 .b8 \t__local_depot0[96];") === nothing
    @test raised_register_limit(sm"90a", 128, "", "") === nothing

    @test with_register_limit(".entry a()\n.maxnreg 64\n{ mov %r64, 64; }", 72) ==
          ".entry a()\n.maxnreg 72\n{ mov %r64, 64; }"
end

@testset "limits from the compiler policy" begin
    # 48 values that are all needed until the end
    @generated function all_at_once(out, a)
        x(n) = Symbol(:x, n)
        loads = [:($(x(n)) = a[i + $n]) for n in 1:48]
        mixed = [:(s = CUDA.sin(s) * $(x(n)) + $(x(49 - n))) for n in 1:48]
        return quote
            i = Int(threadIdx().x)
            @inbounds begin
                $(loads...)
                s = 1f0
                $(mixed...)
                out[i] = s
            end
            return
        end
    end
    a = CuArray(rand(Float32, 128))
    out = CUDA.zeros(Float32, 64)
    limit(source, kw) = merge((; maxregs=32), kw)

    hook, raise = CUDACore.KERNEL_POLICY_HOOK[], CUDACore.RAISE_REGISTER_LIMIT[]
    try
        CUDACore.KERNEL_POLICY_HOOK[] = nothing
        free = @cuda threads=64 all_at_once(out, a)
        expected = Array(out)
        @test CUDA.registers(free) > 48

        # (kernels are cached by the keywords of the caller, so each case has its own)
        CUDACore.KERNEL_POLICY_HOOK[] = limit
        CUDACore.RAISE_REGISTER_LIMIT[] = true
        raised = @cuda threads=64 name="raised" all_at_once(out, a)
        @test CUDA.registers(raised) > 32
        @test Array(out) == expected
        by_hand = @cuda threads=64 name="by_hand" maxregs=32 all_at_once(out, a)
        @test CUDA.registers(by_hand) <= 32
        @test Array(out) == expected

        CUDACore.RAISE_REGISTER_LIMIT[] = false
        as_chosen = @cuda threads=64 name="as_chosen" all_at_once(out, a)
        @test CUDA.registers(as_chosen) <= 32
        @test Array(out) == expected
    finally
        CUDACore.KERNEL_POLICY_HOOK[] = hook
        CUDACore.RAISE_REGISTER_LIMIT[] = raise
    end
end
