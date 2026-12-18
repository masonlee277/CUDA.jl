import KernelInterface
import KernelInterface as KI
using CUDACore

include(joinpath(dirname(pathof(KernelInterface)), "..", "test", "testsuite.jl"))

Testsuite.testsuite(CUDABackend(), CuArray)

function ki_subgroup_kernel(num, sizes, id, lane)
    l = KI.get_local_id()
    s = KI.get_local_size()
    i = l.x + (l.y - 1) * s.x
    @inbounds begin
        num[i] = KI.get_num_sub_groups()
        sizes[i] = KI.get_sub_group_size()
        id[i] = KI.get_sub_group_id()
        lane[i] = KI.get_sub_group_local_id()
    end
    return
end

# KernelInterface leaves the formation of sub-groups unspecified; CUDA forms warps from
# consecutive linear thread indices
@testset "partial sub-groups" begin
    # a 33x2 workgroup is made up of 3 warps, the last one only partially filled
    workgroupsize = (33, 2)
    n = prod(workgroupsize)
    num = CuArray{UInt32}(undef, n)
    sizes = CuArray{UInt32}(undef, n)
    id = CuArray{UInt32}(undef, n)
    lane = CuArray{UInt32}(undef, n)
    KI.@launch CUDABackend() workgroupsize=workgroupsize ki_subgroup_kernel(num, sizes, id, lane)
    @test all(==(3), Array(num))
    @test Array(sizes) == [i < 64 ? 32 : 2 for i in 0:n-1]
    @test Array(id) == [div(i, 32) + 1 for i in 0:n-1]
    @test Array(lane) == [rem(i, 32) + 1 for i in 0:n-1]
end

# `shfl.sync` only uses the low 5 bits of the offset; wider offsets have to be compared before
# they are narrowed, so that they give the thread's own value
function ki_wide_offset_kernel(down, up, offset)
    i = KI.get_local_id().x
    @inbounds down[i] = KI.shfl_down(Int32(i), offset)
    @inbounds up[i] = KI.shfl_up(Int32(i), offset, 8)
    return
end

@testset "wide shuffle offsets" begin
    down, up = CuArray{Int32}(undef, 32), CuArray{Int32}(undef, 32)
    for offset in (Int64(2)^32 + 1, (UInt128(1) << 64) + 1)
        KI.@launch CUDABackend() workgroupsize=32 ki_wide_offset_kernel(down, up, offset)
        @test Array(down) == 1:32
        @test Array(up) == 1:32
    end
end

@testset "copyto!" begin
    backend = CUDABackend()

    # bits unions store their type tags separately
    host = Union{Missing, Int32}[1, missing, 3]
    dev = CuArray{Union{Missing, Int32}}(undef, 3)
    @test KI.copyto!(backend, dev, host) === dev
    back = Vector{Union{Missing, Int32}}(undef, 3)
    KI.copyto!(backend, back, dev)
    KI.synchronize(backend)
    @test isequal(back, host)

    # host to host
    a = zeros(Float32, 4)
    @test KI.copyto!(backend, a, ones(Float32, 4)) === a
    @test a == ones(Float32, 4)

    # contiguous views of host arrays (those of a `CuArray` are `CuArray`s)
    dev = CUDA.zeros(Float32, 4)
    host = Float32[1, 2, 3, 4, 5, 6]
    @test KI.copyto!(backend, dev, view(host, 2:5)) === dev
    KI.synchronize(backend)
    @test Array(dev) == [2, 3, 4, 5]
    KI.copyto!(backend, view(host, 1:4), CUDA.ones(Float32, 4))
    KI.synchronize(backend)
    @test host == [1, 1, 1, 1, 5, 6]

    # only contiguous arrays
    @test_throws ArgumentError KI.copyto!(backend, view(CUDA.zeros(Float32, 8), 1:2:8), CUDA.ones(Float32, 4))
end

function ki_fill!(A)
    i = KI.get_global_id().x
    if i <= length(A)
        @inbounds A[i] = i
    end
    return
end

@testset "launch keywords" begin
    A = CUDA.zeros(Int, 4)
    kernel = KI.@launch CUDABackend() launch=false ki_fill!(A)

    # CUDA's launch options are passed on
    kernel(A; ndrange=4, stream=stream())
    @test Array(A) == 1:4

    # but not ones that would override the launch geometry
    @test_throws ArgumentError kernel(A; ndrange=4, threads=8)
    @test_throws ArgumentError kernel(A; ndrange=4, blocks=2)
end

@testset "relocatable device code" begin
    @test !CUDABackend().rdc
    @test !CUDABackend(false, false, false).rdc
    A = CUDA.zeros(Int, 4)
    kernel = @test_logs (:debug, r"PTX linker info log") min_level=Base.CoreLogging.Debug match_mode=:any begin
        KI.@launch CUDABackend(; rdc=true) launch=false ki_fill!(A)
    end
    kernel(A; ndrange=4)
    @test Array(A) == 1:4
end

function ki_register_heavy!(out, a, b)
    i = KI.get_global_id().x
    if i <= length(out)
        @inbounds begin
            x = a[i]
            y = b[i]
            v01 = sin(x + 1f0 * y);  v02 = cos(x + 2f0 * y)
            v03 = sin(x + 3f0 * y);  v04 = cos(x + 4f0 * y)
            v05 = sin(x + 5f0 * y);  v06 = cos(x + 6f0 * y)
            v07 = sin(x + 7f0 * y);  v08 = cos(x + 8f0 * y)
            v09 = sin(x + 9f0 * y);  v10 = cos(x + 10f0 * y)
            v11 = sin(x + 11f0 * y); v12 = cos(x + 12f0 * y)
            v13 = sin(x + 13f0 * y); v14 = cos(x + 14f0 * y)
            v15 = sin(x + 15f0 * y); v16 = cos(x + 16f0 * y)
            v17 = exp(v01 + v02);    v18 = exp(v03 + v04)
            v19 = exp(v05 + v06);    v20 = exp(v07 + v08)
            v21 = exp(v09 + v10);    v22 = exp(v11 + v12)
            v23 = exp(v13 + v14);    v24 = exp(v15 + v16)
            out[i] = (v01 * v17 + v02 * v18) + (v03 * v19 + v04 * v20) +
                     (v05 * v21 + v06 * v22) + (v07 * v23 + v08 * v24) +
                     (v09 * v17 + v10 * v18) + (v11 * v19 + v12 * v20) +
                     (v13 * v21 + v14 * v22) + (v15 * v23 + v16 * v24)
        end
    end
    return
end

@testset "maxregs" begin
    @test CUDABackend().maxregs === nothing
    @test CUDABackend(false, false, false, false).maxregs === nothing
    a = CuArray(Float32[0.1, 0.2, 0.3, 0.4])
    b = CuArray(Float32[0.05, 0.1, 0.15, 0.2])
    out_default = similar(a)
    out_capped = similar(a)

    k_default = KI.@launch CUDABackend() launch=false ki_register_heavy!(out_default, a, b)
    k_capped = KI.@launch CUDABackend(; maxregs=32) launch=false ki_register_heavy!(out_capped, a, b)
    @test CUDA.registers(k_default.kern.kernel) > 32
    @test CUDA.registers(k_capped.kern.kernel) <= 32

    # Explicit compiler kwarg overrides backend.maxregs
    tt = Tuple{map(typeof, (cudaconvert(out_capped), cudaconvert(a), cudaconvert(b)))...}
    k_override = KI.kernel_function(CUDABackend(; maxregs=64), ki_register_heavy!, tt; maxregs=32)
    @test CUDA.registers(k_override.kern.kernel) <= 32

    k_default(out_default, a, b; ndrange=4)
    k_capped(out_capped, a, b; ndrange=4)
    @test Array(out_capped) == Array(out_default)
end

# unlike `device!`, `KI.device!` leaves the device that new tasks start on alone
@testset "task-local device!" begin
    backend = CUDABackend()
    # on a task that hasn't used CUDA yet
    @test fetch(Threads.@spawn (KI.device!(backend, 1); KI.device(backend))) == 1

    if length(devices()) > 1
        fresh = fetch(Threads.@spawn KI.device(backend))
        switched = mod1(fresh + 1, KI.ndevices(backend))
        @test fetch(Threads.@spawn (KI.device!(backend, switched); KI.device(backend))) == switched
        @test fetch(Threads.@spawn KI.device(backend)) == fresh
    end
end

@testset "versioninfo" begin
    @test occursin("CUDA toolchain", sprint(KI.versioninfo, CUDABackend()))
end

function ki_store_then_load!(y, x)
    i = KI.get_global_id().x
    if i <= length(y)
        @inbounds begin
            y[i] = 1f0
            v = x[i]
            y[i] = v + 1f0
        end
    end
    return
end

@testset "argument aliasing" begin
    backend = CUDABackend()
    a = CUDA.zeros(Float32, 32)
    b = CUDA.zeros(Float32, 32)

    k = KI.@launch backend launch=false ki_store_then_load!(a, b)
    @test k.kern.kernel.alias_key == CUDACore.disjoint_alias_key(2)
    k(a, b; ndrange=32)
    @test all(==(1f0), Array(a))

    # aliased launch respecializes soundly
    fill!(a, 0f0)
    k(a, a; ndrange=32)
    @test all(==(2f0), Array(a))

    # explicit alias_key=0 override is respected
    tt = Tuple{typeof(cudaconvert(a)), typeof(cudaconvert(b))}
    k0 = KI.kernel_function(backend, ki_store_then_load!, tt; alias_key=UInt64(0))
    @test k0.kern.kernel.alias_key == 0
    fill!(a, 0f0)
    k0(a, a; ndrange=32)
    @test all(==(2f0), Array(a))

    # closure capturing a CuArray participates in default_alias_key and respecializes soundly
    let y_cap = a
        closure_kernel!(x) = ki_store_then_load!(y_cap, x)
        kc = KI.kernel_function(backend, closure_kernel!, Tuple{typeof(cudaconvert(b))})
        @test kc.kern.kernel.alias_key == CUDACore.disjoint_alias_key(2)
        fill!(a, 0f0)
        fill!(b, 0f0)
        kc(b; ndrange=32)
        @test all(==(1f0), Array(a))
        fill!(a, 0f0)
        kc(a; ndrange=32)
        @test all(==(2f0), Array(a))
    end

    # CUDA.capture works with KI kernels
    fill!(a, 0f0)
    fill!(b, 0f0)
    g_ki = CUDA.capture() do
        k(a, b; ndrange=32)
    end
    CUDA.launch(CUDA.instantiate(g_ki))
    @test all(==(1f0), Array(a))
end
