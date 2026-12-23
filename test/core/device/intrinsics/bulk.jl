using CUDA.CUDACore: CUDACore, AS, @sm_str, bulk_add!, bulk_load!, bulk_prefetch_l2, bulk_store!, bulk_transfer_bytes,
                     create_l2_evict_last_policy, tma_commit_group, tma_wait_group, tmem_columns, tmem_ld_x8_wait

const GlobalFloats = CUDACore.LLVMPtr{Float32, AS.Global}

# these compile for devices that the machine running the tests need not have
ptx(f, tt, arch) = sprint(io -> CUDA.code_ptx(io, f, tt; arch, raw=true))

# reflection does not check whether the target supports the kernel, but compilation does
compile_for(f, tt, arch) = CUDACore.compile(CUDACore.CompilerJob(CUDACore.methodinstance(typeof(f), tt), CUDACore.compiler_config(device(); arch)))

@testset "bulk memory operations" begin

@testset "transfer sizes" begin
    @test bulk_transfer_bytes(Float32, 128) === Int32(512)
    @test bulk_transfer_bytes(Float64, 2) === Int32(16)
    @test_throws ArgumentError bulk_transfer_bytes(Float32, 0)
    @test_throws ArgumentError bulk_transfer_bytes(Float32, 5)
end

@testset "tensor memory columns" begin
    @test tmem_columns.((1, 32, 33, 104, 208, 256, 257, 512)) == (32, 32, 64, 128, 256, 256, 512, 512)
    @test_throws ArgumentError tmem_columns(0)
    @test_throws ArgumentError tmem_columns(513)
    # together only if the second request fits next to the first
    @test tmem_columns(208, 48) == 256
    @test_throws ArgumentError tmem_columns(256, 64)
end

@testset "copies and additions" begin
    function exchange(dst, src, shared, barrier)
        policy = create_l2_evict_last_policy()
        bulk_prefetch_l2(src, Int32(256))
        bulk_load!(shared, src, Int32(256), barrier)
        bulk_load!(shared, src, Int32(256), barrier, policy)
        bulk_store!(dst, shared, Int32(256))
        bulk_add!(dst, shared, Int32(256))
        tma_commit_group()
        tma_wait_group(Val(0))
        return
    end
    for arch in (sm"90a", sm"100a")
        asm = ptx(exchange, Tuple{GlobalFloats, GlobalFloats, UInt32, UInt32}, arch)
        @test occursin("createpolicy.fractional.L2::evict_last.b64", asm)
        @test occursin("cp.async.bulk.prefetch.L2.global", asm)
        @test occursin("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [", asm)
        @test occursin("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint", asm)
        @test occursin("cp.async.bulk.global.shared::cta.bulk_group", asm)
        @test occursin("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32", asm)
        @test occursin("cp.async.bulk.wait_group 0;", asm)
    end
    @test_throws "requires" compile_for(exchange, Tuple{GlobalFloats, GlobalFloats, UInt32, UInt32}, sm"80")
end

@testset "loads of tensor memory" begin
    # the results only exist after the wait, so nothing may come between them
    function reload(A, address)
        values = tmem_ld_x8_wait((address, address + UInt32(32)))
        unsafe_store!(A, values[1][1] + values[2][8])
        return
    end
    asm = ptx(reload, Tuple{GlobalFloats, UInt32}, sm"100a")
    @test occursin(r"tcgen05\.ld\.sync[^;]*;\s*tcgen05\.ld\.sync[^;]*;\s*tcgen05\.wait::ld\.sync\.aligned;", asm)
end

end
