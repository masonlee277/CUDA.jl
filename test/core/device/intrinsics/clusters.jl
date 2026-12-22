using CUDA.CUDACore: CUDACore, CuDim3, CUlaunchAttribute, MAX_LAUNCH_ATTRIBUTES, @sm_str

@testset "thread block clusters" begin

# the barriers must survive to device IR on every Julia; on LLVM <= 16 they
# used to demote to a silent trap stub (runs on any hardware)
@testset "barrier codegen" begin
    @test @filecheck CUDA.code_llvm(Tuple{}) do
        @check "llvm.nvvm.barrier.cluster.arrive"
        @check "llvm.nvvm.barrier.cluster.wait"
        @check_not "gpu_exception_site"
        cluster_arrive()
        cluster_wait()
    end
end

@testset "alignment of tensor maps" begin
    # the driver wants tensor maps at multiples of 64 bytes, C compilers at multiples of 128
    @test all(_ -> last(CUDACore.with_aligned_tensormap(ptr -> UInt(ptr) % 128)) == 0, 1:100)
end

# what the driver is told about a launch (runs on any hardware)
@testset "launch attributes" begin
    function attributes(; cooperative=false, dependent=false, clusterdim=CuDim3(1), preferred_clusterdim=nothing,
                          policy=nothing, memory_mode=nothing)
        memory = Ref{NTuple{MAX_LAUNCH_ATTRIBUTES,CUlaunchAttribute}}()
        GC.@preserve memory begin
            ptr = Base.unsafe_convert(Ptr{CUlaunchAttribute}, memory)
            n = CUDACore.set_launch_attributes!(ptr; cooperative, dependent, clusterdim, preferred_clusterdim, policy, memory_mode)
            map(1:n) do i
                attribute = ptr + (i - 1) * sizeof(CUlaunchAttribute)
                words = unsafe_load(Ptr{NTuple{3,UInt32}}(attribute + 8))
                unsafe_load(Ptr{UInt32}(attribute)) => Int.(words)
            end
        end
    end

    @test isempty(attributes())
    @test only(attributes(clusterdim=CuDim3(1, 2, 1))) == (CUDACore.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION => (1, 2, 1))
    all_of_them = attributes(; cooperative=true, dependent=true, clusterdim=CuDim3(1, 2, 1), preferred_clusterdim=CuDim3(1, 4, 1),
                               policy=CUDACore.cluster_scheduling_policy(v"9.0", :load_balancing),
                               memory_mode=CUDACore.shared_memory_mode_value(:portable))
    @test length(all_of_them) == MAX_LAUNCH_ATTRIBUTES
    @test map(first, all_of_them) == [2, 4, 11, 5, 18, 6]
    @test all_of_them[2][2] == (1, 2, 1) && all_of_them[3][2] == (1, 4, 1)
    @test map(attribute -> attribute[2][1], all_of_them[[1, 4, 5, 6]]) == [1, 2, 1, 1]

    # a preferred size has no effect without a regular one
    @test map(first, attributes(preferred_clusterdim=CuDim3(1, 4, 1))) == [4, 11]

    locality = CUDACore.cluster_scheduling_policy.((v"9.0", v"10.0", v"10.7"), :dsmem_locality)
    @test Int.(locality) == (0, 0, 3)
    @test_throws ArgumentError CUDACore.cluster_scheduling_policy(v"9.0", :fastest)
    @test_throws ArgumentError CUDACore.shared_memory_mode_value(:huge)

    check(blocks, cluster, preferred) = CUDACore.check_preferred_cluster(CuDim3(blocks), CuDim3(cluster), CuDim3(preferred))
    @test check((3, 8), (1, 2), (1, 4)) === nothing
    @test_throws ArgumentError check((3, 8), (1, 2), (1, 3))
    @test_throws ArgumentError check((3, 6), (1, 2), (1, 4))
    @test_throws ArgumentError check((3, 8), (1, 2), (1, 0))

    @test CUDACore.max_oversized_shared_memory(device()) == 0 || capability(device()) >= v"10.7"
    if capability(device()) < v"9.0"
        @test_throws ArgumentError CuTensorMap3D(CuArray{Float32}(undef, 8, 8, 8); dims=(8, 8, 9), box_dims=(4, 4, 1))
    end
end

@testset "cluster codegen" begin
    ptx(f, tt, arch) = sprint(io -> CUDA.code_ptx(io, f, tt; arch, raw=true))

    function push_to_neighbor(address, value)
        dst = CUDACore.cluster_shared_pointer(address, Int32(2))
        CUDACore.cluster_store_async!(dst, (value, value, value, value), dst)
        return
    end
    function replace(tensormap, address)
        CUDACore.tma_replace_address!(tensormap, address)
        CUDACore.tma_fence_tensormap_release()
        CUDACore.tma_fence_tensormap_acquire(tensormap)
        return
    end
    for arch in (sm"90a", sm"100a")
        asm = ptx(push_to_neighbor, Tuple{UInt32, Float32}, arch)
        @test occursin("mapa.shared::cluster.u32", asm)
        @test occursin("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32", asm)

        asm = ptx(replace, Tuple{UInt64, UInt64}, arch)
        @test occursin("tensormap.replace.tile.global_address.global.b1024.b64", asm)
        @test occursin("fence.proxy.tensormap::generic.release.gpu;", asm)
        @test occursin("fence.proxy.tensormap::generic.acquire.gpu [", asm)
    end
    # reflection does not check whether the target supports the kernel, but compilation does
    source = CUDACore.methodinstance(typeof(replace), Tuple{UInt64, UInt64})
    config = CUDACore.compiler_config(device(); arch=sm"90")
    @test_throws "requires" CUDACore.compile(CUDACore.CompilerJob(source, config))
end

if capability(device()) >= v"9.0" && VERSION >= v"1.11-"

###########################################################################################

@testset "indexing" begin
    function f(A::AbstractArray{Int32,9})
        ti = threadIdx().x
        tj = threadIdx().y
        tk = threadIdx().z
        bi = blockIdxInCluster().x
        bj = blockIdxInCluster().y
        bk = blockIdxInCluster().z
        ci = clusterIdx().x
        cj = clusterIdx().y
        ck = clusterIdx().z
        A[ti,tj,tk,bi,bj,bk,ci,cj,ck] = 1
        nothing
    end

    threads = (3,5,7)
    clustersize = (2,2,2)
    blocks = (4,6,8)
    A = CUDA.zeros(Int32, threads..., clustersize..., (blocks .÷ clustersize)...)
    @cuda threads=threads blocks=blocks clustersize=clustersize f(A)

    @test all(==(1), Array(A))
end

###########################################################################################

@testset "distributed shared memory" begin
    function f(A::AbstractArray{Int32,3})
        ti = threadIdx().x
        nt = blockDim().x
        @assert 1<=ti<=nt
        bi = blockIdxInCluster().x
        nb = clusterDim().x
        @assert 1<=bi<=nb
        ci = clusterIdx().x
        nc = gridClusterDim().x
        @assert 1<=ci<=nc

        sm = CuStaticSharedArray(Int32, 8)
        for i in 1:nb
            sm[i] = -1
        end
        cluster_wait()

        for i in 1:nb
            dsm = CuDistributedSharedArray(sm, i)
            dsm[bi] = bi
        end
        cluster_wait()

        for i in 1:nb
            A[i,bi,ci] = sm[i]
        end
        return nothing
    end

    threads = 1
    clustersize = 4
    blocks = 16
    A = CUDA.zeros(Int32, clustersize, clustersize, blocks ÷ clustersize)
    @cuda threads=threads blocks=blocks clustersize=clustersize f(A)

    B = Array(A)
    goodB = [i for i in 1:clustersize, bi in 1:clustersize, ci in 1:blocks ÷ clustersize]
    @test B == goodB
end

###########################################################################################

end
end
