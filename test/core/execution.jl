dummy() = return

struct CountedHost{T}
    value::T
    counter::Base.RefValue{Int}
end

struct CountedDevice{T}
    value::T
end

function Adapt.adapt_structure(to::CUDA.KernelAdaptor, arg::CountedHost)
    arg.counter[] += 1
    CountedDevice(Adapt.adapt(to, arg.value))
end

function copy_counted(arg, output)
    output[] = arg.value[]
    return
end

@testset "@cuda" begin

@test_throws UndefVarError @cuda undefined()
@test_throws MethodError @cuda dummy(1)


@testset "launch configuration" begin
    @cuda dummy()

    threads = 1
    @cuda threads dummy()
    @cuda threads=1 dummy()
    @cuda threads=(1,1) dummy()
    @cuda threads=(1,1,1) dummy()

    blocks = 1
    @cuda blocks dummy()
    @cuda blocks=1 dummy()
    @cuda blocks=(1,1) dummy()
    @cuda blocks=(1,1,1) dummy()

    clustersize = 1
    @cuda clustersize dummy()
    @cuda clustersize=1 dummy()
    @cuda clustersize=(1,1) dummy()
    @cuda clustersize=(1,1,1) dummy()
end


@testset "launch=false" begin
    k = @cuda launch=false dummy()
    k()
    k(; threads=1)

    CUDA.version(k)
    CUDA.memory(k)
    CUDA.registers(k)
    CUDA.maxthreads(k)
end


@testset "kernel call" begin
    input = CuArray([11])
    output = CuArray([0])

    counter = Ref(0)
    arg = CountedHost(input, counter)
    @cuda copy_counted(arg, output)
    @test counter[] == 1
    @test Array(output) == [11]

    counter[] = 0
    call = CUDA.KernelCall(copy_counted, arg, output)
    @test call isa CUDA.KernelCall
    @test call.source.arguments[1] === arg
    kernel = CUDA.kernel_compile(call)
    @test kernel isa CUDACore.HostKernel
    @test CUDACore.launch_configuration(kernel.fun).threads > 0
    CUDA.kernel_launch(kernel, call)
    CUDA.kernel_launch(kernel, call)
    @test counter[] == 1
    @test Array(output) == [11]
    counter[] = 0
    kernel = @cuda launch=false copy_counted(arg, output)
    @test counter[] == 1
    kernel(arg, output)
    @test counter[] == 2

    replacement_counter = Ref(0)
    replacement = CountedHost(CuArray([12]), replacement_counter)
    replacement_call = CUDA.rebind(call, replacement, 1)
    @test call.source.arguments[1] === arg
    @test replacement_call.source.arguments[1] === replacement
    @test replacement_counter[] == 1
    GC.gc(true)
    CUDA.kernel_launch(kernel, replacement_call)
    @test replacement_counter[] == 1
    @test Array(output) == [12]

    ephemeral_counter = Ref(0)
    function escaping_call()
        CUDA.KernelCall(copy_counted,
                        CountedHost(CuArray([14]), ephemeral_counter), output)
    end
    escaped = escaping_call()
    GC.gc(true)
    escaped_kernel = CUDA.kernel_compile(escaped)
    CUDA.kernel_launch(escaped_kernel, escaped)
    @test ephemeral_counter[] == 1
    @test Array(output) == [14]

    empty_call = CUDA.KernelCall(dummy)
    CUDA.kernel_launch(CUDA.kernel_compile(empty_call), empty_call)

    rebind_int(inv, value) = CUDA.rebind(inv, value, 1)
    int_call = CUDA.KernelCall(identity, Int32(1))
    @test @inferred(rebind_int(int_call, Int32(2))) isa CUDA.KernelCall
    runtime_index = Ref(1)[]
    @test CUDA.rebind(int_call, Int64(3), runtime_index).source.arguments[1] == 3

    function write_scalar(value, output)
        output[] = value
        return
    end
    scalar_output = CuArray(Int32[0])
    scalar_call = CUDA.KernelCall(write_scalar, Int32(1), scalar_output)
    scalar_kernel = CUDA.kernel_compile(scalar_call)
    widened_call = CUDA.rebind(scalar_call, Int64(2), 1)
    CUDA.kernel_launch(scalar_kernel, widened_call)
    @test Array(scalar_output) == Int32[2]
    @test_throws InexactError CUDA.kernel_launch(
        scalar_kernel, CUDA.rebind(scalar_call, typemax(Int64), 1))

    scalar_kernel(Int64(3), scalar_output)
    @test Array(scalar_output) == Int32[3]

    float_input = CuArray(Float32[1])
    function copy_first(input, output)
        output[] = input[]
        return
    end
    array_call = CUDA.KernelCall(copy_first, input, output)
    array_kernel = CUDA.kernel_compile(array_call)
    @test_throws MethodError CUDA.kernel_launch(
        array_kernel, CUDA.rebind(array_call, float_input, 1))
end


@testset "compilation params" begin
    llvm22 = CUDACore.llvm_compat(v"22")
    @test CUDACore.default_ptx_versions(llvm22, CUDACore.ptxas_compat(v"12.9")) ==
          (v"8.8", v"8.8")
    @test CUDACore.default_ptx_versions(llvm22, CUDACore.ptxas_compat(v"13.3")) ==
          (v"9.0", v"9.3")
    @test CUDACore.default_ptx_versions(llvm22, CUDACore.ptxas_compat(v"13.4")) ==
          (v"9.0", v"9.4")

    # Don't assume the compatibility sets are contiguous.
    llvm_support = (ptx=Set([v"8.7", v"9.0"]),)
    ptxas_support = (ptx=Set([v"8.7", v"8.8"]),)
    @test CUDACore.default_ptx_versions(llvm_support, ptxas_support) ==
          (v"8.7", v"8.8")

    @cuda dummy()

    @test_throws "Number of threads per block exceeds kernel limit" begin
        @cuda threads=2 maxthreads=1 dummy()
    end
    @cuda threads=2 dummy()

    # Older targets may be known to LLVM/PTX, but not to any CUDA version we support.
    @test_throws "requires compute capability sm_50" @cuda launch=false arch=sm"10" dummy()
    @test_throws "requires compute capability sm_50" @cuda launch=false arch=sm"20" dummy()
    # there isn't any capability other than the device's that's guaruanteed to work
    dev_cap = capability(device())
    dev_sm = SMVersion(dev_cap.major, dev_cap.minor)
    @cuda launch=false arch=dev_sm dummy()
    # `arch=` also accepts a plain `VersionNumber` -- treated as baseline. Equivalent
    # to constructing the SMVersion directly.
    @cuda launch=false arch=dev_cap dummy()
    # but we should be able to see it in the generated PTX code
    @test @filecheck CUDA.code_ptx((); arch=sm"50") do
        @check ".target sm_50"
        dummy()
    end
    @test @filecheck CUDA.code_ptx((); arch=v"5.0") do
        @check ".target sm_50"
        dummy()
    end
    if dev_cap.major != 5
        @test_throws "would not load" @cuda launch=false arch=sm"50" dummy()
    end

    # explicit `ptx=` is taken as an exact request (codegen-test affordance), so the
    # `.version` line should match what was asked for, independently of what LLVM and
    # ptxas would natively pick.
    if v"8.0" in CUDACore.ptxas_compat().ptx
        @test @filecheck CUDA.code_ptx((); ptx=v"8.0") do
            @check ".version 8.0"
            dummy()
        end

        # Reflection may stop at PTX for an older virtual architecture, but executable
        # compilation must not silently produce a cubin that cannot load on this device.
        ptx_sms = filter(sm -> CUDACore.base_version(sm) >=
                               CUDACore.base_version(CUDACore.minreq.sm),
                          CUDACore.ptx_sm_support(v"8.0"))
        if !any(sm -> CUDACore.cubin_compatible(sm, dev_cap), ptx_sms)
            # Only the cross-generation fallback must avoid architecture/family targets.
            @test @filecheck CUDA.code_ptx((); ptx=v"8.0") do
                @check_not "{{\\.target sm_[0-9]+[af]}}"
                dummy()
            end
            @test_throws "would not load" @cuda launch=false ptx=v"8.0" dummy()
        end
    end
    @test_throws "requires PTX ISA $(CUDACore.minreq.ptx)" @cuda launch=false ptx=v"6.4" dummy()

    # explicit `ptx=` is validated against BOTH LLVM and ptxas (not just LLVM as it
    # used to be); a clearly out-of-range value must error at config time.
    @test_throws "not supported" @cuda launch=false ptx=v"99.0" dummy()

    # feature_set is selected by the suffix on the sm"..." string; the suffix should
    # surface in the .target directive in the PTX output. The cuda-side `.target` is
    # the variant regardless of LLVM support -- the mcgen rewrite stamps it in even
    # when LLVM clamped to baseline for codegen.
    sm_a = SMVersion(dev_cap.major, dev_cap.minor, :arch)
    sm_f = SMVersion(dev_cap.major, dev_cap.minor, :family)

    if dev_cap >= v"9.0"
        @test @filecheck CUDA.code_ptx((); arch=sm_a) do
            @check ".target $(CUDACore.cpu_name(sm_a))"
            dummy()
        end
        # arch-specific cubin should also actually launch on the matching device
        @cuda arch=sm_a dummy()
    end
    if dev_cap >= v"10.0"
        @test @filecheck CUDA.code_ptx((); arch=sm_f) do
            @check ".target $(CUDACore.cpu_name(sm_f))"
            dummy()
        end
        @cuda arch=sm_f dummy()
    end

    # `cap=` is the deprecated alias for `arch=`; check the depwarn fires while
    # the path still produces the right PTX.
    @test_deprecated sprint(io->CUDA.code_ptx(io, dummy, (); cap=sm"50"))

    # With no explicit `arch=`, we default to architecture-specific code paths on CC >=9.0
    # since we know the exact device. The cuda-side `.target` is the variant regardless of
    # LLVM support (the mcgen rewrite stamps it in); only the LLVM-emitted code differs.
    if dev_cap >= v"9.0"
        @test @filecheck CUDA.code_ptx(()) do
            @check ".target $(CUDACore.cpu_name(sm_a))"
            dummy()
        end
    end

    # `target_feature_set()` reads back the feature set the *LLVM-emitted* code was built
    # for (not the cuda-side .target): when LLVM doesn't natively support the exact variant,
    # we fall back to baseline LLVM, so the global reflects baseline. The if-chain folds at
    # codegen time, so the launched kernel writes a single constant.
    function read_feature_set!(out)
        @inbounds out[1] = if target_feature_set() === :arch
            UInt32(2)
        elseif target_feature_set() === :family
            UInt32(1)
        else
            UInt32(0)
        end
        cc = compute_capability()
        ptx = ptx_isa_version()
        @inbounds out[2] = cc.major
        @inbounds out[3] = cc.minor
        @inbounds out[4] = ptx.major
        @inbounds out[5] = ptx.minor
        return
    end
    out = CUDA.fill(typemax(UInt32), 5)
    @cuda threads=1 read_feature_set!(out)
    # arch features come through `target_feature_set()` only when the back-end LLVM
    # natively supports the variant; otherwise we fell back to baseline and the
    # global reflects that.
    arch_in_llvm = sm_a in CUDACore.llvm_compat().sm
    expected = dev_cap >= v"9.0" && arch_in_llvm ? UInt32(2) : UInt32(0)
    target = CUDACore.compiler_config(device()).target
    @test Array(out) == UInt32[expected, target.cap.major, target.cap.minor,
                               target.ptx.major, target.ptx.minor]
end


@testset "launch failure: opt-in shmem + thread overrun" begin
    # A non-SMEM launch failure on a kernel that opted into dynamic SMEM beyond
    # the non-opt-in ceiling must report the real cause, not a spurious "exceeds
    # device limit" SMEM message. Only meaningful when the device exposes an
    # opt-in cap above the non-opt-in ceiling (Volta+).
    nonoptin = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    optin    = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    if optin > nonoptin
        k = @cuda launch=false maxthreads=1 dummy()
        attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = optin
        @test_throws "exceeds kernel limit" k(; threads=2, shmem=optin)
    end
end


@testset "launch failure: register pressure" begin
    # Force ptxas to keep N live values across a barrier. The stores into
    # `out` are the observable side effect that prevents the optimizer from
    # eliminating the loads as dead code.
    function reg_kernel(out, inp, ::Val{N}) where N
        i = threadIdx().x
        v = ntuple(j -> inp[i + (j-1)*N], Val(N))
        sync_threads()
        ntuple(j -> (out[i + (j-1)*N] = v[j]; nothing), Val(N))
        return
    end
    N = 256
    hw_cap = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    workspace = CuArray{Float32}(undef, hw_cap + N^2)
    k       = @cuda launch=false reg_kernel(workspace, workspace, Val(N))
    nregs   = CUDA.registers(k)
    reglim  = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK)
    threads = fld(reglim, nregs) + 1
    @test_throws "Block register count exceeds device limit" begin
        @assert threads > CUDA.maxthreads(k)
        k(workspace, workspace; threads=threads)
    end
end


@testset "inference" begin
    foo() = @cuda dummy()
    @inferred foo()

    # with arguments, we call cudaconvert
    kernel(a) = return
    bar(a) = @cuda kernel(a)
    @inferred bar(CuArray([1]))

    function reassigned_launch_kwarg()
        threads = 1
        @cuda threads=threads dummy()
        threads = 2
        return threads
    end
    lowered = only(code_lowered(reassigned_launch_kwarg, Tuple{}))
    @test !occursin("Core.Box", sprint(show, lowered))
end


@testset "shared memory" begin
    @cuda shmem=1 dummy()
end


@testset "backend dispatch" begin
    # instance form: explicit LLVMBackend
    @cuda backend=CUDACore.LLVMBackend() dummy()
    k = @cuda launch=false backend=CUDACore.LLVMBackend() dummy()
    @test k isa CUDACore.HostKernel
    k()

    # instance form via the re-exported CUDA name
    @cuda backend=CUDA.LLVMBackend() dummy()

    # module form: CUDA / CUDACore both define DefaultBackend()
    @cuda backend=CUDA dummy()
    @cuda backend=CUDACore dummy()

    # custom backend stub: assert conversion, compilation, and launch hooks are called
    # and that unknown kwargs are forwarded
    @eval module BackendStub
        using CUDA
        const compile_calls = Ref(0)
        const convert_calls = Ref(0)
        const launch_calls = Ref(0)
        const last_kwargs = Ref{Any}(nothing)
        const last_launch_kwargs = Ref{Any}(nothing)

        struct Backend <: CUDACore.AbstractBackend end
        DefaultBackend() = Backend()

        struct Kernel{F,TT} <: CUDACore.AbstractKernel{F,TT}
            f::F
        end

        CUDACore.kernel_convert(::Backend, x) = (convert_calls[] += 1; x)
        function CUDACore.kernel_compile(::Backend, f::F, tt::Type{<:Tuple};
                                         kwargs...) where {F}
            compile_calls[] += 1
            last_kwargs[] = (; kwargs...)
            Kernel{F,tt}(f)
        end
        function CUDACore.kernel_launch(::Backend, kernel::Kernel, args::Tuple; kwargs...)
            launch_calls[] += 1
            last_launch_kwargs[] = (; kwargs...)
            nothing
        end
    end

    BackendStub.compile_calls[] = 0
    BackendStub.convert_calls[] = 0
    BackendStub.last_kwargs[] = nothing
    @cuda backend=BackendStub.Backend() dummy()
    @test BackendStub.compile_calls[] == 1
    # f + 0 args, all routed through kernel_convert
    @test BackendStub.convert_calls[] == 1
    @test BackendStub.launch_calls[] == 1

    # module-as-backend resolution for the custom backend
    @cuda backend=BackendStub dummy()
    @test BackendStub.compile_calls[] == 2

    # other_kwargs forwarding to compile
    @cuda backend=BackendStub.Backend() opt_level=2 dummy()
    @test haskey(BackendStub.last_kwargs[], :opt_level)
    @test BackendStub.last_kwargs[][:opt_level] == 2

    @cuda backend=BackendStub.Backend() opt_level=3 threads=16 dummy()
    @test BackendStub.last_kwargs[] == (opt_level=3,)
    @test BackendStub.last_launch_kwargs[] == (threads=16,)

    BackendStub.compile_calls[] = 0
    BackendStub.convert_calls[] = 0
    BackendStub.launch_calls[] = 0
    call = CUDA.KernelCall(dummy, 1, 2; backend=BackendStub)
    @test call isa CUDA.KernelCall
    @test call.source.arguments[1] == 1
    kernel = CUDA.kernel_compile(call; opt_level=3)
    @test kernel isa BackendStub.Kernel
    CUDA.kernel_launch(kernel, call; threads=4)
    call = CUDA.rebind(call, 3, 1)
    CUDA.kernel_launch(kernel, call; threads=8)
    drifted = CUDA.rebind(call, 4.0, 2)
    @test drifted.source.arguments[2] == 4.0
    @test BackendStub.compile_calls[] == 1
    @test BackendStub.convert_calls[] == 5 # function, two arguments, and two rebindings
    @test BackendStub.launch_calls[] == 2
    @test BackendStub.last_kwargs[] == (opt_level=3,)
    @test BackendStub.last_launch_kwargs[] == (threads=8,)

    # dynamic + backend kwargs are rejected (errors at macro-expansion time,
    # so wrap in @macroexpand to defer)
    @test_throws "does not support backend-specific" begin
        @macroexpand @cuda dynamic=true opt_level=2 dummy()
    end
end


@testset "streams" begin
    s = CuStream()
    @cuda stream=s dummy()
end

@testset "clusters" begin
    cooperative = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
    if cooperative
        @cuda cooperative=true dummy()
    end

    if CUDA.capability(device()) >= v"9.0"
        @cuda threads=64 blocks=2 clustersize=2 dummy()
        if cooperative
            @cuda cooperative=true threads=64 blocks=2 clustersize=2 dummy()
        end
    else
        # on drivers without cuLaunchKernelEx (CUDA < 11.8), the launch fails
        # eagerly with an ErrorException instead of a driver CuError
        expected = CUDACore.driver_version() >= v"11.8" ? CuError : ErrorException
        @test_throws expected @cuda threads=64 blocks=2 clustersize=2 dummy()
    end
end

@testset "programmatic dependent launch" begin
    if CUDA.driver_version() < v"11.8"
        @test_throws "requires CUDA 11.8" @cuda dependent=true dummy()
    elseif CUDA.capability(device()) >= v"9.0"
        function producer!(output)
            i = (blockIdx().x - 1i32) * blockDim().x + threadIdx().x
            trigger_programmatic_launch_completion()
            if i <= length(output)
                @inbounds output[i] = i
            end
            return
        end

        function consumer!(output, input)
            i = (blockIdx().x - 1i32) * blockDim().x + threadIdx().x
            independent = i + 1i32
            grid_dependency_synchronize()
            if i <= length(output)
                @inbounds output[i] = input[i] + independent
            end
            return
        end

        input = CUDA.zeros(Int32, 128)
        output = similar(input)
        @cuda threads=64 blocks=2 producer!(input)
        @cuda dependent=true threads=64 blocks=2 consumer!(output, input)
        @test Array(output) == Int32[2i + 1 for i in 1:length(output)]

        # Exercise the maximum attribute count used by launch().
        cooperative = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
        if cooperative
            kernel = @cuda launch=false consumer!(output, input)
            @cuda dummy()
            kernel(output, input; cooperative=true, dependent=true,
                   threads=64, blocks=2, clustersize=2)
            synchronize()
        end
    else
        @test_throws "requires compute capability 9.0" @cuda dependent=true dummy()
    end
end

@testset "external kernels" begin
    @eval module KernelModule
        export external_dummy
        external_dummy() = return
    end
    import .KernelModule
    @cuda KernelModule.external_dummy()
    @eval begin
        using .KernelModule
        @cuda external_dummy()
    end

    @eval module WrapperModule
        using CUDA
        @eval dummy() = return
        wrapper() = @cuda dummy()
    end
    WrapperModule.wrapper()
end


@testset "calling device function" begin
    @noinline child(i) = sink(i)
    function parent()
        child(1)
        return
    end

    @cuda parent()
end


@testset "varargs" begin
    function kernel(args...)
        @cuprint(args[2])
        return
    end

    _, out = @grab_output begin
        @cuda kernel(1, 2, 3)
    end
    @test out == "2"
end

end


############################################################################################

@testset "argument passing" begin

dims = (16, 16)
len = prod(dims)

@testset "manually allocated" begin
    function kernel(input, output)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x

        val = input[i]
        output[i] = val

        return
    end

    input = round.(rand(Float32, dims) * 100)
    output = similar(input)

    input_dev = CuArray(input)
    output_dev = CuArray(output)

    @cuda threads=len kernel(input_dev, output_dev)
    @test input ≈ Array(output_dev)
end


@testset "scalar through single-value array" begin
    function kernel(a, x)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        max = gridDim().x * blockDim().x
        if i == max
            _val = a[i]
            x[] = _val
        end
        return
    end

    arr = round.(rand(Float32, dims) * 100)
    val = [0f0]

    arr_dev = CuArray(arr)
    val_dev = CuArray(val)

    @cuda threads=len kernel(arr_dev, val_dev)
    @test arr[dims...] ≈ Array(val_dev)[1]
end


@testset "scalar through single-value array, using device function" begin
    @noinline child(a, i) = a[i]
    function parent(a, x)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        max = gridDim().x * blockDim().x
        if i == max
            _val = child(a, i)
            x[] = _val
        end
        return
    end

    arr = round.(rand(Float32, dims) * 100)
    val = [0f0]

    arr_dev = CuArray(arr)
    val_dev = CuArray(val)

    @cuda threads=len parent(arr_dev, val_dev)
    @test arr[dims...] ≈ Array(val_dev)[1]
end


@testset "tuples" begin
    # issue #7: tuples not passed by pointer

    function kernel(keeps, out)
        if keeps[1]
            out[] = 1
        else
            out[] = 2
        end
        return
    end

    keeps = (true,)
    d_out = CuArray(zeros(Int))

    @cuda kernel(keeps, d_out)
    @test Array(d_out)[] == 1
end


@testset "ghost function parameters" begin
    # bug: ghost type function parameters are elided by the compiler

    len = 60
    a = rand(Float32, len)
    b = rand(Float32, len)
    c = similar(a)

    d_a = CuArray(a)
    d_b = CuArray(b)
    d_c = CuArray(c)

    @eval struct ExecGhost end

    function kernel(ghost, a, b, c)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        c[i] = a[i] + b[i]
        return
    end
    @cuda threads=len kernel(ExecGhost(), d_a, d_b, d_c)
    @test a+b == Array(d_c)


    # bug: ghost type function parameters confused aggregate type rewriting

    function kernel(ghost, out, aggregate)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        out[i] = aggregate[1]
        return
    end
    @cuda threads=len kernel(ExecGhost(), d_c, (42,))

    @test all(val->val==42, Array(d_c))
end


@testset "immutables" begin
    # issue #15: immutables not passed by pointer

    function kernel(ptr, b)
        ptr[] = imag(b)
        return
    end

    arr = CuArray(zeros(Float32))
    x = ComplexF32(2,2)

    @cuda kernel(arr, x)
    @test Array(arr)[] == imag(x)
end


@testset "automatic recompilation" begin
    arr = CuArray(zeros(Int))

    function kernel(ptr)
        ptr[] = 1
        return
    end

    @cuda kernel(arr)
    @test Array(arr)[] == 1

    function kernel(ptr)
        ptr[] = 2
        return
    end

    @cuda kernel(arr)
    @test Array(arr)[] == 2
end


@testset "automatic recompilation (bis)" begin
    arr = CuArray(zeros(Int))

    @eval doit(ptr) = ptr[] = 1

    function kernel(ptr)
        doit(ptr)
        return
    end

    @cuda kernel(arr)
    @test Array(arr)[] == 1

    @eval doit(ptr) = ptr[] = 2

    @cuda kernel(arr)
    @test Array(arr)[] == 2
end


@testset "non-isbits arguments" begin
    function kernel1(T, i)
        sink(i)
        return
    end
    @cuda kernel1(Int, 1)

    function kernel2(T, i)
        sink(unsafe_trunc(T,i))
        return
    end
    @cuda kernel2(Int, 1.)
end


@testset "splatting" begin
    function kernel(out, a, b)
        out[] = a+b
        return
    end

    out = [0]
    out_dev = CuArray(out)

    @cuda kernel(out_dev, 1, 2)
    @test Array(out_dev)[1] == 3

    tuple_splat = (out_dev, 3, 4)
    @cuda kernel(tuple_splat...)
    @test Array(out_dev)[1] == 7

    partial_splat = (5, 6)
    @cuda kernel(out_dev, partial_splat...)
    @test Array(out_dev)[1] == 11

    vector_splat = Any[out_dev, 7, 8]
    @cuda kernel(vector_splat...)
    @test Array(out_dev)[1] == 15
end

@testset "object invoke" begin
    # this mimics what is generated by closure conversion

    @eval struct KernelObject{T} <: Function
        val::T
    end

    function (self::KernelObject)(a)
        a[] = self.val
        return
    end

    function outer(a, val)
       inner = KernelObject(val)
       @cuda inner(a)
    end

    a = [1.]
    a_dev = CuArray(a)

    outer(a_dev, 2.)

    @test Array(a_dev) ≈ [2.]
end

@testset "closures" begin
    function outer(a_dev, val)
       function inner(a)
            # captures `val`
            a[] = val
            return
       end
       @cuda inner(a_dev)
    end

    a = [1.]
    a_dev = CuArray(a)

    outer(a_dev, 2.)

    @test Array(a_dev) ≈ [2.]
end

@testset "closure as arguments" begin
    function kernel(closure)
        closure()
        return
    end
    function outer(a_dev, val)
        f() = a_dev[] = val
        @cuda kernel(f)
    end

    a = [1.]
    a_dev = CuArray(a)

    outer(a_dev, 2.)

    @test Array(a_dev) ≈ [2.]
end

@testset "conversions" begin
    @eval struct Host   end
    @eval struct Device end

    Adapt.adapt_storage(::CUDA.KernelAdaptor, a::Host) = Device()

    Base.convert(::Type{Int}, ::Host)   = 1
    Base.convert(::Type{Int}, ::Device) = 2

    out = [0]

    # convert arguments
    out_dev = CuArray(out)
    let arg = Host()
        @test Array(out_dev) ≈ [0]
        function kernel(arg, out)
            out[] = convert(Int, arg)
            return
        end
        @cuda kernel(arg, out_dev)
        @test Array(out_dev) ≈ [2]
    end

    # convert captured variables
    out_dev = CuArray(out)
    let arg = Host()
        @test Array(out_dev) ≈ [0]
        function kernel(out)
            out[] = convert(Int, arg)
            return
        end
        @cuda kernel(out_dev)
        @test Array(out_dev) ≈ [2]
    end

    # convert tuples
    out_dev = CuArray(out)
    let arg = (Host(),)
        @test Array(out_dev) ≈ [0]
        function kernel(arg, out)
            out[] = convert(Int, arg[1])
            return
        end
        @cuda kernel(arg, out_dev)
        @test Array(out_dev) ≈ [2]
    end

    # convert named tuples
    out_dev = CuArray(out)
    let arg = (a=Host(),)
        @test Array(out_dev) ≈ [0]
        function kernel(arg, out)
            out[] = convert(Int, arg.a)
            return
        end
        @cuda kernel(arg, out_dev)
        @test Array(out_dev) ≈ [2]
    end

    # don't convert structs
    out_dev = CuArray(out)
    @eval struct Nested
        a::Host
    end
    let arg = Nested(Host())
        @test Array(out_dev) ≈ [0]
        function kernel(arg, out)
            out[] = convert(Int, arg.a)
            return
        end
        @cuda kernel(arg, out_dev)
        @test Array(out_dev) ≈ [1]
    end
end

@testset "argument count" begin
    val = [0]
    val_dev = CuArray(val)
    for i in (1, 10, 20, 34)
        variables = ('a':'z'..., 'A':'Z'...)
        params = [Symbol(variables[j]) for j in 1:i]
        # generate a kernel
        body = quote
            function kernel(arr, $(params...))
                arr[] = $(Expr(:call, :+, params...))
                return
            end
        end
        eval(body)
        args = [j for j in 1:i]
        call = Expr(:call, :kernel, val_dev, args...)
        cudacall = :(@cuda $call)
        eval(cudacall)
        @test Array(val_dev)[1] == sum(args)
    end
end

@testset "many arguments" begin
    # more arguments than Julia splats or maps over without falling back to dynamic calls
    params = [Symbol(:x, i) for i in 1:40]
    @eval function many_args_kernel(out, $(params...))
        out[] = $(foldl((a, b) -> :($a + $b), params))
        return
    end
    @eval many_args_launch(out) = @cuda many_args_kernel(out, $(1:40...))
    @eval many_args_call(kernel, out) = kernel(out, $(1:40...); threads=1)

    few_args_kernel(out, x) = (out[] = x; return)
    few_args_launch(out) = @cuda few_args_kernel(out, 1)
    few_args_call(kernel, out) = kernel(out, 1; threads=1)

    out = CuArray([0])
    kernel = Base.invokelatest(many_args_launch, out)
    @test Array(out)[] == sum(1:40)
    @test Base.invokelatest(many_args_call, kernel, out) === nothing
    @test Array(out)[] == sum(1:40)

    # launching should not be much more expensive than with few arguments
    # (Julia 1.11 and older allocate a little per argument)
    Base.invokelatest() do
        @inferred many_args_launch(out)
        few_kernel = few_args_launch(out)
        few_args_call(few_kernel, out)
        @test @allocated(many_args_launch(out)) <= @allocated(few_args_launch(out)) + 40*32
        @test @allocated(many_args_call(kernel, out)) <=
              @allocated(few_args_call(few_kernel, out)) + 40*32
    end
end

@testset "keyword arguments" begin
    @eval inner_kwargf(foobar;foo=1, bar=2) = nothing

    @cuda (()->inner_kwargf(42;foo=1,bar=2))()

    @cuda (()->inner_kwargf(42))()

    @cuda (()->inner_kwargf(42;foo=1))()

    @cuda (()->inner_kwargf(42;bar=2))()

    @cuda (()->inner_kwargf(42;bar=2,foo=1))()
end

@testset "captured values" begin
    function f(capture::T) where {T}
        function kernel(ptr)
            ptr[] = capture
            return
        end

        arr = CuArray(zeros(T))
        @cuda kernel(arr)

        return Array(arr)[1]
    end

    using Test
    @test f(1) == 1
    @test f(2) == 2
end

@testset "parameter space" begin
    kernel(x) = nothing
    @test_throws "Kernel invocation uses too much parameter memory" @cuda kernel(ntuple(_->UInt64(1), 2^13))
end

@testset "argument layout" begin
    # the back-end aligns 128-bit integers to 16 bytes, but Julia only started doing so in
    # 1.12, so aggregates with (U)Int128 fields lay out differently on older hosts. such
    # types are rejected there (host==device on 1.12+, so everything is accepted).
    @eval struct Int128Wrapper; x::Int64; y::Int128; end
    @eval struct FloatWrapper;  x::Int64; y::Float64; end   # control: no 128-bit integers
    host_ok = Base.datatype_alignment(Int128) == 16         # true on Julia 1.12+

    # -- the compatibility walk must look through type parameters (e.g. device-array
    #    element types), not just fields. this part is host-independent. --
    reaches_i128(T) = CUDACore.layout_reaches(S -> S === Int128 || S === UInt128, T)
    @test  reaches_i128(Int128)
    @test  reaches_i128(Int128Wrapper)                            # via a field
    @test  reaches_i128(Tuple{Int64,Int128Wrapper})              # via a tuple element
    @test  reaches_i128(Ptr{Int128Wrapper})                      # via a pointer's pointee
    @test  reaches_i128(CUDACore.CuDeviceArray{Int128Wrapper,1,1}) # via an element type
    @test !reaches_i128(Float64)
    @test !reaches_i128(FloatWrapper)
    @test !reaches_i128(CUDACore.CuDeviceArray{Float64,1,1})

    @test CUDACore.device_layout(Int128) == (16, 16)
    @test CUDACore.device_layout(FloatWrapper) == (16, 8)
    @test CUDACore.device_layout(Int128Wrapper) === (host_ok ? (32, 16) : :mismatch)
    @test CUDACore.device_compatible_layout(Int128Wrapper) == host_ok
    @test CUDACore.device_compatible_layout(CUDACore.CuDeviceArray{Int128Wrapper,1,1}) == host_ok
    @test CUDACore.device_compatible_layout(CUDACore.CuDeviceArray{Float64,1,1})

    # -- end-to-end: rejected on <1.12, compiled and correct on 1.12+ --

    # plain 128-bit integers occupy their own parameter slot / array element, and are fine
    # regardless of how the host aligns them
    setval(out, v) = (@inbounds out[1] = v; return)
    let out = CuArray{Int128}(undef, 1)
        @cuda setval(out, Int128(2)^100 + 7)
        @test Array(out)[1] == Int128(2)^100 + 7
    end

    # aggregate with a 128-bit field, passed as a kernel argument: read its field back so
    # the layout check (not an unrelated type error) is what fails on incompatible hosts
    gety(out, w) = (@inbounds out[1] = w.y; return)
    if host_ok
        out = CuArray{Int128}(undef, 1)
        @cuda gety(out, Int128Wrapper(42, Int128(2)^100 + 7))
        @test Array(out)[1] == Int128(2)^100 + 7
    else
        out = CuArray{Int128}(undef, 1)
        @test_throws "references 128-bit integer fields" @cuda gety(out, Int128Wrapper(42, Int128(2)^100 + 7))
    end

    # aggregate with a 128-bit field, reached as a device-array element (memory traffic;
    # this is only seen through a pointer, so it used to slip past the argument check)
    function readfields(out, A)
        i = threadIdx().x
        @inbounds begin
            out[2i-1] = A[i].x
            out[2i]   = A[i].y % Int64
        end
        return
    end
    wrappers = [Int128Wrapper(1, 2), Int128Wrapper(3, 4)]
    if host_ok
        dA = CuArray(wrappers); out = CuArray{Int64}(undef, 4)
        @cuda threads=2 readfields(out, dA)
        @test Array(out) == [1, 2, 3, 4]
    else
        dA = CuArray(wrappers); out = CuArray{Int64}(undef, 4)
        @test_throws "references 128-bit integer fields" @cuda threads=2 readfields(out, dA)
    end

    # control: an aggregate without 128-bit integers is always accepted
    let out = CuArray{Float64}(undef, 1)
        @cuda gety(out, FloatWrapper(1, 3.5))
        @test Array(out)[1] == 3.5
    end
end

    @testset "symbols" begin
        function pass_symbol(x, name)
            i = name == :var ? 1 : 2
            x[i] = true
            return nothing
        end
        x = CuArray([false, false])
        @cuda pass_symbol(x, :var)
        @test Array(x) == [true, false]
        @cuda pass_symbol(x, :not_var)
        @test Array(x) == [true, true]

        function pass_mixed(x, name, value)
            i = name == :var ? 1 : 2
            x[i] = value
            return nothing
        end
        y = CUDA.zeros(Int, 2)
        @cuda pass_mixed(y, :var, 42)
        @cuda pass_mixed(y, :not_var, 7)
        @test Array(y) == [42, 7]
    end

end

############################################################################################

@testset "shmem divergence bug" begin

@testset "trap" begin
    function trap()
        ccall("llvm.trap", llvmcall, Cvoid, ())
    end

    function kernel(input::Int32, output::Core.LLVMPtr{Int32}, yes::Bool=true)
        i = threadIdx().x

        temp = CuStaticSharedArray(Cint, 1)
        if i == 1
            yes || trap()
            temp[1] = input
        end
        sync_threads()

        yes || trap()
        unsafe_store!(output, temp[1], i)

        return nothing
    end

    input = rand(Cint(1):Cint(100))
    N = 2

    let output = CuArray(zeros(Cint, N))
        # defaulting to `true` embeds this info in the PTX module,
        # allowing `ptxas` to emit validly-structured code.
        ptr = pointer(output)
        @cuda threads=N kernel(input, ptr)
        @test Array(output) == fill(input, N)
    end

    let output = CuArray(zeros(Cint, N))
        ptr = pointer(output)
        @cuda threads=N kernel(input, ptr, true)
        @test Array(output) == fill(input, N)
    end
end

@testset "unreachable" begin
    function unreachable()
        @cuprintln("go home ptxas you're drunk")
        Base.llvmcall("unreachable", Cvoid, Tuple{})
    end

    function kernel(input::Int32, output::Core.LLVMPtr{Int32}, yes::Bool=true)
        i = threadIdx().x

        temp = CuStaticSharedArray(Cint, 1)
        if i == 1
            yes || unreachable()
            temp[1] = input
        end
        sync_threads()

        yes || unreachable()
        unsafe_store!(output, temp[1], i)

        return nothing
    end

    input = rand(Cint(1):Cint(100))
    N = 2

    let output = CuArray(zeros(Cint, N))
        # defaulting to `true` embeds this info in the PTX module,
        # allowing `ptxas` to emit validly-structured code.
        ptr = pointer(output)
        @cuda threads=N kernel(input, ptr)
        @test Array(output) == fill(input, N)
    end

    let output = CuArray(zeros(Cint, N))
        ptr = pointer(output)
        @cuda threads=N kernel(input, ptr, true)
        @test Array(output) == fill(input, N)
    end
end

@testset "mapreduce (full)" begin
    function mapreduce_gpu(f::Function, op::Function, A::CuArray{T, N}; dims = :, init...) where {T, N}
        OT = Float32
        v0 =  0.0f0

        threads = 256
        out = CuArray{OT}(undef, (1,))
        @cuda threads reduce_kernel(f, op, v0, A, Val{threads}(), out)
        Array(out)[1]
    end

    function reduce_kernel(f, op, v0::T, A, ::Val{LMEM}, result) where {T, LMEM}
        tmp_local = CuStaticSharedArray(T, LMEM)
        global_index = threadIdx().x
        acc = v0

        # Loop sequentially over chunks of input vector
        while global_index <= length(A)
            element = f(A[global_index])
            acc = op(acc, element)
            global_index += blockDim().x
        end

        # Perform parallel reduction
        local_index = threadIdx().x - 1i32
        @inbounds tmp_local[local_index + 1i32] = acc
        sync_threads()

        offset = blockDim().x ÷ 2
        while offset > 0
            @inbounds if local_index < offset
                other = tmp_local[local_index + offset + 1i32]
                mine = tmp_local[local_index + 1i32]
                tmp_local[local_index + 1i32] = op(mine, other)
            end
            sync_threads()
            offset = offset ÷ 2
        end

        if local_index == 0
            result[blockIdx().x] = @inbounds tmp_local[1i32]
        end

        return
    end

    A = rand(Float32, 1000)
    dA = CuArray(A)

    @test mapreduce(identity, +, A) ≈ mapreduce_gpu(identity, +, dA)
end

@testset "mapreduce (full, complex)" begin
    function mapreduce_gpu(f::Function, op::Function, A::CuArray{T, N}; dims = :, init...) where {T, N}
        OT = Complex{Float32}
        v0 =  0.0f0+0im

        threads = 256
        out = CuArray{OT}(undef, (1,))
        @cuda threads reduce_kernel(f, op, v0, A, Val{threads}(), out)
        Array(out)[1]
    end

    function reduce_kernel(f, op, v0::T, A, ::Val{LMEM}, result) where {T, LMEM}
        tmp_local = CuStaticSharedArray(T, LMEM)
        global_index = threadIdx().x
        acc = v0

        # Loop sequentially over chunks of input vector
        while global_index <= length(A)
            element = f(A[global_index])
            acc = op(acc, element)
            global_index += blockDim().x
        end

        # Perform parallel reduction
        local_index = threadIdx().x - 1i32
        @inbounds tmp_local[local_index + 1] = acc
        sync_threads()

        offset = blockDim().x ÷ 2
        while offset > 0
            @inbounds if local_index < offset
                other = tmp_local[local_index + offset + 1]
                mine = tmp_local[local_index + 1]
                tmp_local[local_index + 1] = op(mine, other)
            end
            sync_threads()
            offset = offset ÷ 2
        end

        if local_index == 0
            result[blockIdx().x] = @inbounds tmp_local[1]
        end

        return
    end

    A = rand(Complex{Float32}, 1000)
    dA = CuArray(A)

    @test mapreduce(identity, +, A) ≈ mapreduce_gpu(identity, +, dA)
end

@testset "mapreduce (reduced)" begin
    function mapreduce_gpu(f::Function, op::Function, A::CuArray{T, N}) where {T, N}
        OT = Int
        v0 = 0

        out = CuArray{OT}(undef, (1,))
        @cuda threads=64 reduce_kernel(f, op, v0, A, out)
        Array(out)[1]
    end

    function reduce_kernel(f, op, v0::T, A, result) where {T}
        tmp_local = CuStaticSharedArray(T, 64)
        acc = v0

        # Loop sequentially over chunks of input vector
        i = threadIdx().x
        while i <= length(A)
            element = f(A[i])
            acc = op(acc, element)
            i += blockDim().x
        end

        # Perform parallel reduction
        @inbounds tmp_local[threadIdx().x] = acc
        sync_threads()

        offset = blockDim().x ÷ 2
        while offset > 0
            @inbounds if threadIdx().x <= offset
                other = tmp_local[(threadIdx().x - 1i32) + offset + 1]
                mine = tmp_local[threadIdx().x]
                tmp_local[threadIdx().x] = op(mine, other)
            end
            sync_threads()
            offset = offset ÷ 2
        end

        if threadIdx().x == 1
            result[blockIdx().x] = @inbounds tmp_local[1]
        end

        return
    end

    A = rand(1:10, 100)
    dA = CuArray(A)

    @test mapreduce(identity, +, A) ≈ mapreduce_gpu(identity, +, dA)
end

end

############################################################################################

@testset "dynamic parallelism" begin

@testset "basic usage" begin
    function hello()
        @cuprint("Hello, ")
        @cuda dynamic=true world()
        return
    end

    @eval function world()
        @cuprint("World!")
        return
    end

    _, out = @grab_output begin
        @cuda hello()
    end
    @test out == "Hello, World!"
end

@testset "anonymous functions" begin
    function hello()
        @cuprint("Hello, ")
        world = () -> (@cuprint("World!"); nothing)
        @cuda dynamic=true world()
        return
    end

    _, out = @grab_output begin
        @cuda hello()
    end
    @test out == "Hello, World!"
end

@testset "closures" begin
    function hello()
        x = 1
        @cuprint("Hello, ")
        world = () -> (@cuprint("World $(x)!"); nothing)
        @cuda dynamic=true world()
        return
    end

    _, out = @grab_output begin
        @cuda hello()
    end
    @test out == "Hello, World 1!"
end

@testset "argument passing" begin
    ## padding

    function kernel(a, b, c)
        @cuprint("$a $b $c")
        return
    end

    for args in ((Int16(1), Int32(2), Int64(3)),    # padding
                 (Int32(1), Int32(2), Int32(3)),    # no padding, equal size
                 (Int64(1), Int32(2), Int16(3)),    # no padding, inequal size
                 (Int16(1), Int64(2), Int32(3)))    # mixed
        _, out = @grab_output begin
            @cuda kernel(args...)
        end
        @test out == "1 2 3"
    end

    ## conversion

    function kernel(a)
        increment(a) = (a[1] += 1; nothing)

        a[1] = 1
        increment(a)
        @cuda dynamic=true increment(a)

        return
    end

    dA = CuArray{Int}(undef, (1,))
    @cuda kernel(dA)
    A = Array(dA)
    @test A == [3]
end

@testset "self-recursion" begin
    @eval function kernel(x::Bool)
        if x
            @cuprint("recurse ")
            @cuda dynamic=true kernel(false)
        else
            @cuprint("stop")
        end
       return
    end

    _, out = @grab_output begin
        @cuda kernel(true)
    end
    @test out == "recurse stop"
end

@testset "deep recursion" begin
    @eval function kernel_a(x::Bool)
        @cuprint("a ")
        @cuda dynamic=true kernel_b(x)
        return
    end

    @eval function kernel_b(x::Bool)
        @cuprint("b ")
        @cuda dynamic=true kernel_c(x)
        return
    end

    @eval function kernel_c(x::Bool)
        @cuprint("c ")
        if x
            @cuprint("recurse ")
            @cuda dynamic=true kernel_a(false)
        else
            @cuprint("stop")
        end
        return
    end

    _, out = @grab_output begin
        @cuda kernel_a(true)
    end
    @test out == "a b c recurse a b c stop"
end

@testset "streams" begin
    function hello()
        @cuprint("Hello, ")
        s = CuDeviceStream()
        @cuda dynamic=true stream=s world()
        CUDA.unsafe_destroy!(s)
        return
    end

    @eval function world()
        @cuprint("World!")
        return
    end

    _, out = @grab_output begin
        @cuda hello()
    end
    @test out == "Hello, World!"
end

@testset "parameter alignment" begin
    # foo is unused, but determines placement of bar
    function child(x, foo, bar)
        x[] = sum(bar)
        return
    end
    function parent(x, foo, bar)
        @cuda dynamic=true child(x, foo, bar)
        return
    end

    for (Foo, Bar) in [(Tuple{},NTuple{8,Int}), # JuliaGPU/CUDA.jl#263
                        (Tuple{Int32},Tuple{Int16}),
                        (Tuple{Int16},Tuple{Int32,Int8,Int16,Int64,Int16,Int16})]
        foo = (Any[T(i) for (i,T) in enumerate(Foo.parameters)]...,)
        bar = (Any[T(i) for (i,T) in enumerate(Bar.parameters)]...,)

        x, y = CUDA.zeros(Int, 1), CUDA.zeros(Int, 1)
        @cuda child(x, foo, bar)
        @cuda parent(y, foo, bar)
        @test sum(bar) == Array(x)[] == Array(y)[]
    end
end

@testset "many arguments" begin
    # JuliaGPU/CUDA.jl#401
    function dp_5arg_kernel(v1, v2, v3, v4, v5)
        return nothing
    end

    function dp_6arg_kernel(v1, v2, v3, v4, v5, v6)
        return nothing
    end

    function main_5arg_kernel()
        @cuda threads=1 dynamic=true dp_5arg_kernel(1, 1, 1, 1, 1)
        return nothing
    end

    function main_6arg_kernel()
        @cuda threads=1 dynamic=true dp_6arg_kernel(1, 1, 1, 1, 1, 1)
        return nothing
    end

    @cuda threads=1 dp_5arg_kernel(1, 1, 1, 1, 1)
    @cuda threads=1 dp_6arg_kernel(1, 1, 1, 1, 1, 1)
    @cuda threads=1 main_5arg_kernel()
    @cuda threads=1 main_6arg_kernel()

    # more arguments than Julia splats or maps over without falling back to dynamic calls
    params = [Symbol(:x, i) for i in 1:40]
    @eval function dp_40arg_kernel(out, $(params...))
        out[] = $(foldl((a, b) -> :($a + $b), params))
        return nothing
    end
    @eval function main_40arg_kernel(out)
        @cuda threads=1 dynamic=true dp_40arg_kernel(out, $(1:40...))
        return nothing
    end

    out = CuArray([0])
    @cuda threads=1 main_40arg_kernel(out)
    @test Array(out)[] == sum(1:40)
end

end

############################################################################################

@testset "contextual dispatch" begin

@test_throws ErrorException CUDA.saturate(1f0)  # CUDA.jl#60

@test testf(a->broadcast(x->x^1.5, a), rand(Float32, 1))    # CUDA.jl#71
@test testf(a->broadcast(x->1.0^x, a), rand(Int, 1))        # CUDA.jl#76
@test testf(a->broadcast(x->x^4, a), rand(Float32, 1))      # CUDA.jl#171

@test argmax(cu([true false; false true])) == CartesianIndex(1, 1)  # CUDA.jl#659

# CUDA.jl#42
@test testf([Complex(1f0,2f0)]) do a
    b = sincos.(a)
    s,c = first(collect(b))
    (real(s), imag(s), real(c), imag(c))
end

end

############################################################################################

@testset "launch seed does not perturb host RNG" begin

    dummy_kernel() = return

    Random.seed!(0xdeadbeef)
    a_before = rand(UInt64)
    @cuda threads=1 dummy_kernel()
    a_after  = rand(UInt64)

    Random.seed!(0xdeadbeef)
    b_before = rand(UInt64)
    b_after  = rand(UInt64)

    @test a_before == b_before
    @test a_after  == b_after

    k = @cuda launch=false dummy_kernel()
    seed1 = CUDACore.make_seed(k)
    seed2 = CUDACore.make_seed(k)
    @test seed1 != seed2

end

############################################################################################

@testset "argument aliasing" begin
    function store_then_load(y, x)
        i = threadIdx().x
        @inbounds begin
            y[i] = 1f0
            v = x[i]
            y[i] = v + 1f0
        end
        return
    end

    a = CUDA.zeros(Float32, 32)
    b = CUDA.zeros(Float32, 32)
    alias_key(args...) = CUDACore.alias_key(store_then_load, cudaconvert(args))
    @test alias_key(a, b) != 0
    @test alias_key(a, a) == 0
    @test alias_key(view(a, 1:16), view(a, 17:32)) == alias_key(a, b)
    @test alias_key(view(a, 1:17), view(a, 17:32)) == 0
    # heterogeneous nested tuples preserve all leaves
    @test alias_key((1, a), (2.0, b)) == alias_key(a, b)
    @test alias_key((1, a), (2.0, a)) == 0

    # a kernel specialized for disjoint arguments is respecialized for aliased ones
    k = @cuda launch=false store_then_load(a, b)
    @test k.alias_key != 0
    k(a, b; threads=32)
    @test all(==(1f0), Array(a))
    k(a, a; threads=32)
    @test all(==(2f0), Array(a))
    @cuda threads=32 store_then_load(b, b)
    @test all(==(2f0), Array(b))

    @testset "many array arguments" begin
        function tuple_store_then_load(arrs)
            i = threadIdx().x
            @inbounds begin
                arrs[1][i] = 1f0
                v = arrs[2][i]
                arrs[1][i] = v + 1f0
            end
            return
        end

        function tuple_load_store_load(arrs)
            i = threadIdx().x
            @inbounds begin
                v1 = arrs[2][i]
                arrs[1][i] = 1f0
                v2 = arrs[2][i]
                arrs[1][i] = v1 + v2
            end
            return
        end

        function alloc_alias_key(f::F, dargs) where {F}
            CUDACore.alias_key(f, dargs)
            @allocated CUDACore.alias_key(f, dargs)
        end

        # exact boundary L = 16 (4-bit partial aliasing) vs L = 17 (all-disjoint fast path)
        arrs16 = ntuple(_ -> CUDA.zeros(Float32, 32), CUDACore.MAX_ALIAS_LEAVES)
        dargs16 = cudaconvert((arrs16,))
        k16 = CUDACore.alias_key(tuple_store_then_load, dargs16)
        @test k16 != 0 && k16 != CUDACore.ALL_DISJOINT_KEY
        @test (k16 & 0xf) == 0
        partial16 = (arrs16[1], arrs16[1], arrs16[3:end]...)
        dpartial16 = cudaconvert((partial16,))
        kp16 = CUDACore.alias_key(tuple_store_then_load, dpartial16)
        @test kp16 != 0 && kp16 != CUDACore.ALL_DISJOINT_KEY
        src16 = CUDACore.GPUCompiler.methodinstance(typeof(tuple_store_then_load), typeof(dpartial16))
        job16 = CUDACore.GPUCompiler.CompilerJob(src16, CUDACore.compiler_config(device(); alias_key=kp16))
        @test [c for (_, _, c) in CUDACore.GPUCompiler.kernel_argument_alias_classes(job16)] == vcat([1, 1], 2:15)

        arrs17 = ntuple(_ -> CUDA.zeros(Float32, 32), CUDACore.MAX_ALIAS_LEAVES + 1)
        @test CUDACore.alias_key(tuple_store_then_load, cudaconvert((arrs17,))) == CUDACore.ALL_DISJOINT_KEY
        partial17 = (arrs17[1], arrs17[1], arrs17[3:end]...)
        @test CUDACore.alias_key(tuple_store_then_load, cudaconvert((partial17,))) == 0

        for L in (20, 40, CUDACore.MAX_DISJOINT_LEAVES)
            arrs = ntuple(_ -> CUDA.zeros(Float32, 32), L)
            dargs = cudaconvert((arrs,))
            key = CUDACore.alias_key(tuple_store_then_load, dargs)
            @test key == CUDACore.ALL_DISJOINT_KEY
            @test alloc_alias_key(tuple_store_then_load, dargs) == 0

            src = CUDACore.GPUCompiler.methodinstance(typeof(tuple_store_then_load), typeof(dargs))
            cfg = CUDACore.compiler_config(device(); alias_key=key)
            job = CUDACore.GPUCompiler.CompilerJob(src, cfg)
            classes = CUDACore.GPUCompiler.kernel_argument_alias_classes(job)
            @test length(classes) == L
            @test [c for (_, _, c) in classes] == collect(1:L)

            # overlapping pair safely falls back to 0 (no unsound noalias)
            aliased = ntuple(j -> j == L ? arrs[1] : arrs[j], L)
            @test CUDACore.alias_key(tuple_store_then_load, cudaconvert((aliased,))) == 0
        end

        # partial overlap, adjacent slices, and empty slices at L = 20
        arrs20 = ntuple(_ -> CUDA.zeros(Float32, 32), 20)
        partial_ov = (view(a, 1:17), view(a, 17:32), arrs20[3:20]...)
        @test CUDACore.alias_key(tuple_store_then_load, cudaconvert((partial_ov,))) == 0
        adjacent = (view(a, 1:16), view(a, 17:32), arrs20[3:20]...)
        @test CUDACore.alias_key(tuple_store_then_load, cudaconvert((adjacent,))) == CUDACore.ALL_DISJOINT_KEY
        with_empty = (a, view(a, 5:4), arrs20[3:20]...)
        @test CUDACore.alias_key(tuple_store_then_load, cudaconvert((with_empty,))) == CUDACore.ALL_DISJOINT_KEY

        # LLVM IR uses scoped noalias and eliminates the redundant load at L = 20
        # (holds under both default bounds and --check-bounds=yes)
        tt20 = typeof(cudaconvert((arrs20,)))
        io0 = IOBuffer()
        CUDA.code_llvm(io0, tuple_load_store_load, tt20;
                       kernel=true, raw=true, debuginfo=:none, alias_key=UInt64(0))
        ir0 = String(take!(io0))
        @test !occursin("!alias.scope", ir0)
        @test length(collect(eachmatch(r"\bload float\b", ir0))) == 2

        io = IOBuffer()
        CUDA.code_llvm(io, tuple_load_store_load, tt20;
                       kernel=true, raw=true, debuginfo=:none, alias_key=CUDACore.ALL_DISJOINT_KEY)
        ir = String(take!(io))
        @test occursin("!alias.scope", ir)
        @test occursin("!noalias", ir)
        @test length(collect(eachmatch(r"\bload float\b", ir))) == 1

        # execution and respecialization at L = 20 (resetting output so aliased check discriminates)
        k20 = @cuda launch=false tuple_store_then_load(arrs20)
        @test k20.alias_key == CUDACore.ALL_DISJOINT_KEY
        fill!(arrs20[1], 0f0)
        fill!(arrs20[2], 0f0)
        k20(arrs20; threads=32)
        @test all(==(1f0), Array(arrs20[1]))
        aliased20 = (arrs20[1], arrs20[1], arrs20[3:20]...)
        fill!(arrs20[1], 0f0)
        k20(aliased20; threads=32)
        @test all(==(2f0), Array(arrs20[1]))

        # HostKernel compiled for aliased (key == 0) remains sound when launched with disjoint args
        k20_aliased = @cuda launch=false tuple_store_then_load(aliased20)
        @test k20_aliased.alias_key == 0
        fill!(arrs20[1], 0f0)
        fill!(arrs20[2], 0f0)
        k20_aliased(arrs20; threads=32)
        @test all(==(1f0), Array(arrs20[1]))
        fill!(arrs20[1], 0f0)
        k20_aliased(aliased20; threads=32)
        @test all(==(2f0), Array(arrs20[1]))

        # above MAX_DISJOINT_LEAVES safely returns 0
        arrs_over = ntuple(_ -> CUDA.zeros(Float32, 32), CUDACore.MAX_DISJOINT_LEAVES + 1)
        @test CUDACore.alias_key(tuple_store_then_load, cudaconvert((arrs_over,))) == 0
    end

    @testset "isbits-Union fields and non-global address spaces" begin
        @eval struct AliasMaybeGlobal{T}
            x::Union{Nothing, CuDeviceVector{T, CUDACore.AS.Global}}
        end

        function maybe_store_then_load(m, y, x)
            i = threadIdx().x
            @inbounds begin
                y[i] = 1f0
                v = x[i]
                y[i] = v + 1f0
            end
            return
        end

        Base.invokelatest() do
            c = CUDA.zeros(Float32, 32)
            m = AliasMaybeGlobal{Float32}(cudaconvert(c))
            @test isbitstype(typeof(m))
            da, db = cudaconvert(a), cudaconvert(b)

            # Union field is skipped by both alias_leaves and alias_key (no nibble shift)
            @test CUDACore.alias_leaves(Tuple{typeof(maybe_store_then_load), typeof(m), typeof(da), typeof(db)}) ==
                  [(3, (), 0), (4, (), 0)]
            @test CUDACore.alias_key(maybe_store_then_load, (m, da, da)) == 0
            @test CUDACore.alias_key(maybe_store_then_load, (m, da, db)) == alias_key(a, b)

            k_maybe = @cuda launch=false maybe_store_then_load(m, a, a)
            @test k_maybe.alias_key == 0
            fill!(a, 0f0)
            k_maybe(m, a, a; threads=32)
            @test all(==(2f0), Array(a))

            # AS.Shared and AS.Local CuDeviceArrays mixed with AS.Global are ignored
            s_arr = CuDeviceVector{Float32, CUDACore.AS.Shared}(
                reinterpret(Core.LLVMPtr{Float32, CUDACore.AS.Shared}, C_NULL), (32,))
            l_arr = CuDeviceVector{Float32, CUDACore.AS.Local}(
                reinterpret(Core.LLVMPtr{Float32, CUDACore.AS.Local}, C_NULL), (32,))
            @test CUDACore.alias_leaves(Tuple{typeof(dummy), typeof(s_arr), typeof(l_arr), typeof(da), typeof(db)}) ==
                  [(4, (), 0), (5, (), 0)]
            @test CUDACore.alias_key(dummy, (s_arr, l_arr, da, db)) == alias_key(a, b)
            @test CUDACore.alias_key(dummy, (s_arr, l_arr, da, da)) == 0
        end
    end

    @testset "custom device array alias hook" begin
        @eval struct AliasStaticArray{T,N,S,A}
            ptr::Core.LLVMPtr{T,A}
        end
        @eval Base.@propagate_inbounds Base.getindex(x::AliasStaticArray{T}, i::Integer) where {T} =
            unsafe_load(x.ptr, i)
        @eval Base.@propagate_inbounds Base.setindex!(x::AliasStaticArray{T}, v, i::Integer) where {T} =
            (unsafe_store!(x.ptr, convert(T, v), i); x)
        @eval CUDACore.alias_pointer_offset(::Type{AliasStaticArray{T,N,S,CUDACore.AS.Global}}) where {T,N,S} = 0
        @eval @inline function CUDACore.alias_extent(x::AliasStaticArray{T,N,S,CUDACore.AS.Global}) where {T,N,S}
            start = UInt(x.ptr)
            return start, start + UInt(prod(S) * CUDACore.aligned_sizeof(T))
        end

        @eval struct AliasOffsetWrapper{A}
            tag::Int
            data::A
        end

        @eval struct AliasPtrSecond{T,S,A}
            tag::Int
            ptr::Core.LLVMPtr{T,A}
        end
        @eval Base.@propagate_inbounds Base.getindex(x::AliasPtrSecond{T}, i::Integer) where {T} =
            unsafe_load(x.ptr, i)
        @eval Base.@propagate_inbounds Base.setindex!(x::AliasPtrSecond{T}, v, i::Integer) where {T} =
            (unsafe_store!(x.ptr, convert(T, v), i); x)
        @eval CUDACore.alias_pointer_offset(T::Type{<:AliasPtrSecond{<:Any,<:Any,CUDACore.AS.Global}}) =
            Int(fieldoffset(T, 2))
        @eval @inline function CUDACore.alias_extent(x::AliasPtrSecond{T,S,CUDACore.AS.Global}) where {T,S}
            start = UInt(x.ptr)
            return start, start + UInt(prod(S) * CUDACore.aligned_sizeof(T))
        end

        function wrapped_store_then_load(wy, wx)
            i = threadIdx().x
            @inbounds begin
                wy.data[i] = 1f0
                v = wx.data[i]
                wy.data[i] = v + 1f0
            end
            return
        end

        Base.invokelatest() do
            @test sizeof(AliasStaticArray{Float32,1,(32,),CUDACore.AS.Global}) == 8

            da = AliasStaticArray{Float32,1,(32,),CUDACore.AS.Global}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(a)))
            db = AliasStaticArray{Float32,1,(32,),CUDACore.AS.Global}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(b)))
            da_lo = AliasStaticArray{Float32,1,(16,),CUDACore.AS.Global}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(a, 1)))
            da_hi = AliasStaticArray{Float32,1,(16,),CUDACore.AS.Global}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(a, 17)))
            da_ov = AliasStaticArray{Float32,1,(17,),CUDACore.AS.Global}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(a, 1)))

            sig = Tuple{typeof(store_then_load), typeof(da), typeof(db)}
            @test CUDACore.alias_leaves(sig) == [(2, (), 0), (3, (), 0)]

            key = CUDACore.alias_key(store_then_load, (da, db))
            @test key != 0
            @test CUDACore.alias_key(store_then_load, (da, da)) == 0
            @test CUDACore.alias_key(store_then_load, (da_lo, da_hi)) == key
            @test CUDACore.alias_key(store_then_load, (da_ov, da_hi)) == 0

            # mixed with CuDeviceArray (disjoint and overlapping same backing memory)
            @test CUDACore.alias_key(store_then_load, (cudaconvert(a), db)) == key
            @test CUDACore.alias_key(store_then_load, (cudaconvert(a), da)) == 0

            # non-global address spaces (AS.Shared, AS.Local) are ignored even when mixed with AS.Global
            sa = AliasStaticArray{Float32,1,(32,),CUDACore.AS.Shared}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Shared}, C_NULL))
            la = AliasStaticArray{Float32,1,(32,),CUDACore.AS.Local}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Local}, C_NULL))
            @test isempty(CUDACore.alias_leaves(Tuple{typeof(store_then_load), typeof(sa), typeof(la)}))
            @test CUDACore.alias_key(store_then_load, (sa, la)) == 0
            @test CUDACore.alias_key(dummy, (sa, la, da, db)) == key
            @test CUDACore.alias_key(dummy, (sa, la, da, da)) == 0

            # kernel_argument_alias_classes and LLVM IR dead-store elimination
            src = CUDACore.GPUCompiler.methodinstance(typeof(store_then_load), Tuple{typeof(da), typeof(db)})
            cfg = CUDACore.compiler_config(device(); alias_key=key)
            job = CUDACore.GPUCompiler.CompilerJob(src, cfg)
            @test CUDACore.GPUCompiler.kernel_argument_alias_classes(job) == [(2, 0, 1), (3, 0, 2)]

            io = IOBuffer()
            CUDA.code_llvm(io, store_then_load, Tuple{typeof(da), typeof(db)};
                           kernel=true, raw=true, debuginfo=:none, alias_key=key)
            ir = String(take!(io))
            @test occursin("!alias.scope", ir)
            @test occursin("!noalias", ir)
            @test !occursin("store float 1.000000e+00", ir)

            # execution and respecialization on GPU (resetting `a` so aliased check discriminates)
            k_custom = @cuda launch=false store_then_load(da, db)
            @test k_custom.alias_key == key
            fill!(a, 0f0)
            fill!(b, 0f0)
            k_custom(da, db; threads=32)
            @test all(==(1f0), Array(a))
            fill!(a, 0f0)
            k_custom(da, da; threads=32)
            @test all(==(2f0), Array(a))

            # nested at non-zero struct offset: alias_leaves, IR, and GPU respecialization
            wa, wb = AliasOffsetWrapper(0, da), AliasOffsetWrapper(0, db)
            @test CUDACore.alias_leaves(Tuple{typeof(wrapped_store_then_load), typeof(wa), typeof(wb)}) ==
                  [(2, (2,), 8), (3, (2,), 8)]
            @test CUDACore.alias_key(wrapped_store_then_load, (wa, wb)) == key
            io_w = IOBuffer()
            CUDA.code_llvm(io_w, wrapped_store_then_load, Tuple{typeof(wa), typeof(wb)};
                           kernel=true, raw=true, debuginfo=:none, alias_key=key)
            ir_w = String(take!(io_w))
            @test occursin("!alias.scope", ir_w)
            @test occursin("!noalias", ir_w)
            @test !occursin("store float 1.000000e+00", ir_w)
            k_wrap = @cuda launch=false wrapped_store_then_load(wa, wb)
            @test k_wrap.alias_key == key
            fill!(a, 0f0)
            fill!(b, 0f0)
            k_wrap(wa, wb; threads=32)
            @test all(==(1f0), Array(a))
            fill!(a, 0f0)
            k_wrap(wa, wa; threads=32)
            @test all(==(2f0), Array(a))

            # non-zero internal pointer offset: alias_leaves, IR, and GPU respecialization
            pa = AliasPtrSecond{Float32,(32,),CUDACore.AS.Global}(
                1, reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(a)))
            pb = AliasPtrSecond{Float32,(32,),CUDACore.AS.Global}(
                2, reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(b)))
            @test CUDACore.alias_leaves(Tuple{typeof(store_then_load), typeof(pa), typeof(pb)}) ==
                  [(2, (), 8), (3, (), 8)]
            @test CUDACore.alias_key(store_then_load, (pa, pb)) == key
            io_p = IOBuffer()
            CUDA.code_llvm(io_p, store_then_load, Tuple{typeof(pa), typeof(pb)};
                           kernel=true, raw=true, debuginfo=:none, alias_key=key)
            ir_p = String(take!(io_p))
            @test occursin("!alias.scope", ir_p)
            @test occursin("!noalias", ir_p)
            @test !occursin("store float 1.000000e+00", ir_p)
            k_ptr2 = @cuda launch=false store_then_load(pa, pb)
            @test k_ptr2.alias_key == key
            fill!(a, 0f0)
            fill!(b, 0f0)
            k_ptr2(pa, pb; threads=32)
            @test all(==(1f0), Array(a))
            fill!(a, 0f0)
            k_ptr2(pa, pa; threads=32)
            @test all(==(2f0), Array(a))

            # large count (L = 20) custom static arrays
            arrs20 = ntuple(_ -> CUDA.zeros(Float32, 32), 20)
            sdas20 = map(x -> AliasStaticArray{Float32,1,(32,),CUDACore.AS.Global}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(x))), arrs20)
            @test CUDACore.alias_key(dummy, sdas20) == CUDACore.ALL_DISJOINT_KEY
            alloc_sda(f::F, args) where {F} = (CUDACore.alias_key(f, args); @allocated CUDACore.alias_key(f, args))
            @test alloc_sda(dummy, sdas20) == 0
        end
    end

    @testset "selective invariant loads" begin
        @eval struct AliasReadOnlyTable{A}
            data::A
        end
        @eval Base.@propagate_inbounds Base.getindex(t::AliasReadOnlyTable, i) = t.data[i]
        @eval Base.@propagate_inbounds Base.setindex!(t::AliasReadOnlyTable, v, i) = (t.data[i] = v; t)
        @eval CUDACore.alias_invariant(::Type{<:AliasReadOnlyTable}) = true

        @eval struct AliasReadOnlyLeaf{T,S,A}
            ptr::Core.LLVMPtr{T,A}
        end
        @eval Base.@propagate_inbounds Base.getindex(x::AliasReadOnlyLeaf{T}, i::Integer) where {T} =
            unsafe_load(x.ptr, i, Val(Base.datatype_alignment(T)))
        @eval CUDACore.alias_pointer_offset(::Type{<:AliasReadOnlyLeaf{<:Any,<:Any,CUDACore.AS.Global}}) = 0
        @eval @inline function CUDACore.alias_extent(x::AliasReadOnlyLeaf{T,S,CUDACore.AS.Global}) where {T,S}
            start = UInt(x.ptr)
            return start, start + UInt(prod(S) * CUDACore.aligned_sizeof(T))
        end
        @eval CUDACore.alias_invariant(::Type{<:AliasReadOnlyLeaf{<:Any,<:Any,CUDACore.AS.Global}}) = true

        @eval struct AliasPairF32
            a::Float32
            b::Float32
        end

        function stencil_and_table(out, f3d, table1d)
            ix = threadIdx().x
            iy = threadIdx().y
            iz = blockIdx().x
            @inbounds begin
                s = f3d[ix, iy, iz] + f3d[ix + 1, iy, iz] + f3d[ix, iy + 1, iz]
                out[ix, iy, iz] = s * table1d[iz]
            end
            return
        end

        function aliased_marked_read(out, f, table)
            i = threadIdx().x
            @inbounds begin
                out[i] = 3f0
                w = table[i]
                out[i] = f[i] + w
            end
            return
        end

        function two_marked_aliased(out, m_write, m_read)
            i = threadIdx().x
            @inbounds begin
                m_write[i] = 5f0
                v = m_read[i]
                out[i] = v + 1f0
            end
            return
        end

        function const_struct_kernel(out, c_pairs, f_plain)
            i = threadIdx().x
            @inbounds begin
                p = c_pairs[i]
                out[i] = p.a + p.b + f_plain[i]
            end
            return
        end

        function big20_selective(arrs)
            i = threadIdx().x
            @inbounds arrs[1][i] = arrs[2][i] + arrs[20][i]
            return
        end

        function sqrt_and_table(out, f, tbl)
            i = threadIdx().x
            @inbounds out[i] = sqrt(f[i]) + tbl[i]
            return
        end

        count_nc(ptx) = length(collect(eachmatch(r"ld\.global\.nc\.", ptx)))
        count_plain(ptx) = length(collect(eachmatch(r"ld\.global\.(?!nc\.)", ptx)))

        Base.invokelatest() do
            @test !CUDACore.alias_invariant(CuDeviceVector{Float32, CUDACore.AS.Global})
            @test CUDACore.alias_invariant(CUDACore.Const{Float32, 1, CUDACore.AS.Global})
            @test CUDACore.alias_invariant(AliasReadOnlyTable{CuDeviceVector{Float32, CUDACore.AS.Global}})
            @test CUDACore.alias_invariant(AliasReadOnlyLeaf{Float32, (8,), CUDACore.AS.Global})

            # mixed 3D stencil (unmarked) + 1D read-only table (marked) with global flag off
            out3d = CUDA.zeros(Float32, 4, 4, 4)
            f3d = CUDA.ones(Float32, 5, 5, 4)
            t1d_arr = CUDA.fill(2f0, 4)
            t1d = AliasReadOnlyTable(cudaconvert(t1d_arr))
            dargs = (cudaconvert(out3d), cudaconvert(f3d), t1d)
            key = CUDACore.alias_key(stencil_and_table, dargs)
            @test key != 0

            src = CUDACore.GPUCompiler.methodinstance(typeof(stencil_and_table), typeof(dargs))
            job = CUDACore.GPUCompiler.CompilerJob(src, CUDACore.compiler_config(device(); alias_key=key))
            @test CUDACore.GPUCompiler.kernel_argument_invariant_loads(job) == [3]

            # wrapper opt-in: 1 ld.global.nc for table1d, 3 plain ld.global for 3D stencil
            io_ll = IOBuffer()
            CUDA.code_llvm(io_ll, stencil_and_table, typeof(dargs);
                           kernel=true, raw=true, debuginfo=:none, alias_key=key)
            ir = String(take!(io_ll))
            @test length(collect(eachmatch(r"\bload float\b", ir))) == 4
            @test length(collect(eachmatch(r"!invariant\.load", ir))) == 1

            io_ptx = IOBuffer()
            CUDA.code_ptx(io_ptx, stencil_and_table, typeof(dargs); kernel=true, alias_key=key)
            ptx = String(take!(io_ptx))
            @test count_nc(ptx) == 1
            @test count_plain(ptx) == 3

            # GPU execution matches expected stencil * table
            @cuda threads=(4, 4) blocks=4 stencil_and_table(out3d, f3d, t1d)
            @test all(==(6f0), Array(out3d))

            # global override alias_invariant=true still marks all unwritten loads
            io_all = IOBuffer()
            CUDA.code_ptx(io_all, stencil_and_table, typeof(dargs);
                          kernel=true, alias_key=key, alias_invariant=true)
            ptx_all = String(take!(io_all))
            @test count_nc(ptx_all) == 4
            @test count_plain(ptx_all) == 0

            # disabled alias_key=0 emits no ld.global.nc
            io_off = IOBuffer()
            CUDA.code_ptx(io_off, stencil_and_table, typeof(dargs);
                          kernel=true, alias_key=UInt64(0))
            @test count_nc(String(take!(io_off))) == 0

            # direct leaf opt-in (AliasReadOnlyLeaf)
            leaf_t1d = AliasReadOnlyLeaf{Float32,(4,),CUDACore.AS.Global}(
                reinterpret(Core.LLVMPtr{Float32,CUDACore.AS.Global}, pointer(t1d_arr)))
            dargs_leaf = (cudaconvert(out3d), cudaconvert(f3d), leaf_t1d)
            key_leaf = CUDACore.alias_key(stencil_and_table, dargs_leaf)
            io_leaf = IOBuffer()
            CUDA.code_ptx(io_leaf, stencil_and_table, typeof(dargs_leaf);
                          kernel=true, alias_key=key_leaf)
            ptx_leaf = String(take!(io_leaf))
            @test count_nc(ptx_leaf) == 1
            @test count_plain(ptx_leaf) == 3

            # CUDACore.Const with struct eltype (falls back from ldg to unsafe_load)
            v_out = CUDA.zeros(Float32, 32)
            v_pairs = CuArray(fill(AliasPairF32(1f0, 2f0), 32))
            v_plain = CUDA.ones(Float32, 32)
            dargs_c = (cudaconvert(v_out), Base.Experimental.Const(cudaconvert(v_pairs)),
                       cudaconvert(v_plain))
            key_c = CUDACore.alias_key(const_struct_kernel, dargs_c)
            io_c = IOBuffer()
            CUDA.code_ptx(io_c, const_struct_kernel, typeof(dargs_c); kernel=true, alias_key=key_c)
            ptx_c = String(take!(io_c))
            @test count_nc(ptx_c) == 2
            @test count_plain(ptx_c) == 1

            # soundness 1: marked table aliases written output (f disjoint) -> 0 ld.global.nc
            dargs_al = (cudaconvert(v_out), cudaconvert(v_plain),
                        AliasReadOnlyTable(cudaconvert(v_out)))
            key_al = CUDACore.alias_key(aliased_marked_read, dargs_al)
            @test key_al != 0
            src_al = CUDACore.GPUCompiler.methodinstance(typeof(aliased_marked_read), typeof(dargs_al))
            job_al = CUDACore.GPUCompiler.CompilerJob(src_al, CUDACore.compiler_config(device(); alias_key=key_al))
            @test CUDACore.GPUCompiler.kernel_argument_invariant_loads(job_al) === false
            io_al = IOBuffer()
            CUDA.code_ptx(io_al, aliased_marked_read, typeof(dargs_al); kernel=true, alias_key=key_al)
            @test count_nc(String(take!(io_al))) == 0
            fill!(v_out, 0f0)
            @cuda threads=32 aliased_marked_read(v_out, v_plain, AliasReadOnlyTable(cudaconvert(v_out)))
            @test all(==(4f0), Array(v_out))

            # soundness 2: two marked tables alias and one is written -> GPUCompiler blocks !invariant.load
            v_m = CUDA.zeros(Float32, 32)
            dm = AliasReadOnlyTable(cudaconvert(v_m))
            dargs_m = (cudaconvert(v_out), dm, dm)
            key_m = CUDACore.alias_key(two_marked_aliased, dargs_m)
            @test key_m != 0
            src_m = CUDACore.GPUCompiler.methodinstance(typeof(two_marked_aliased), typeof(dargs_m))
            job_m = CUDACore.GPUCompiler.CompilerJob(src_m, CUDACore.compiler_config(device(); alias_key=key_m))
            @test CUDACore.GPUCompiler.kernel_argument_invariant_loads(job_m) == [2]
            io_m = IOBuffer()
            CUDA.code_ptx(io_m, two_marked_aliased, typeof(dargs_m); kernel=true, alias_key=key_m)
            @test count_nc(String(take!(io_m))) == 0
            fill!(v_out, 0f0)
            fill!(v_m, 0f0)
            @cuda threads=32 two_marked_aliased(v_out, dm, dm)
            @test all(==(6f0), Array(v_out))

            # soundness 3: marked table aliases an unwritten unmarked array (out disjoint) -> 0 ld.global.nc
            dargs_unw = (cudaconvert(v_out), cudaconvert(v_plain),
                         AliasReadOnlyTable(cudaconvert(v_plain)))
            key_unw = CUDACore.alias_key(aliased_marked_read, dargs_unw)
            @test key_unw != 0
            src_unw = CUDACore.GPUCompiler.methodinstance(typeof(aliased_marked_read), typeof(dargs_unw))
            job_unw = CUDACore.GPUCompiler.CompilerJob(src_unw, CUDACore.compiler_config(device(); alias_key=key_unw))
            @test CUDACore.GPUCompiler.kernel_argument_invariant_loads(job_unw) === false
            io_unw = IOBuffer()
            CUDA.code_ptx(io_unw, aliased_marked_read, typeof(dargs_unw); kernel=true, alias_key=key_unw)
            @test count_nc(String(take!(io_unw))) == 0

            # HostKernel respecializes cleanly from disjoint (ld.global.nc) to aliased (coherent)
            v_tbl = CUDA.fill(10f0, 32)
            k_sel = @cuda launch=false aliased_marked_read(v_out, v_plain,
                                                           AliasReadOnlyTable(cudaconvert(v_tbl)))
            @test k_sel.alias_key != 0
            fill!(v_out, 0f0)
            k_sel(v_out, v_plain, AliasReadOnlyTable(cudaconvert(v_tbl)); threads=32)
            @test all(==(11f0), Array(v_out))
            fill!(v_out, 0f0)
            k_sel(v_out, v_plain, AliasReadOnlyTable(cudaconvert(v_out)); threads=32)
            @test all(==(4f0), Array(v_out))

            # kernel with parameterized cold throw thunk (sqrt) still emits ld.global.nc for marked table
            v_four = CUDA.fill(4f0, 32)
            dargs_sq = (cudaconvert(v_out), cudaconvert(v_four),
                        AliasReadOnlyTable(cudaconvert(v_tbl)))
            key_sq = CUDACore.alias_key(sqrt_and_table, dargs_sq)
            @test key_sq != 0
            io_sq = IOBuffer()
            CUDA.code_ptx(io_sq, sqrt_and_table, typeof(dargs_sq); kernel=true, alias_key=key_sq)
            ptx_sq = String(take!(io_sq))
            @test count_nc(ptx_sq) == 1
            @test count_plain(ptx_sq) == 1
            fill!(v_out, 0f0)
            @cuda threads=32 sqrt_and_table(v_out, v_four, AliasReadOnlyTable(cudaconvert(v_tbl)))
            @test all(==(12f0), Array(v_out))

            # large kernel (L = 20, ALL_DISJOINT_KEY): only leaf 20 gets ld.global.nc
            arrs20 = ntuple(_ -> CUDA.zeros(Float32, 32), 20)
            darrs20 = (ntuple(j -> cudaconvert(arrs20[j]), 19)...,
                       AliasReadOnlyTable(cudaconvert(arrs20[20])))
            key20 = CUDACore.alias_key(big20_selective, (darrs20,))
            @test key20 == CUDACore.ALL_DISJOINT_KEY
            src20 = CUDACore.GPUCompiler.methodinstance(typeof(big20_selective), Tuple{typeof(darrs20)})
            job20 = CUDACore.GPUCompiler.CompilerJob(src20, CUDACore.compiler_config(device(); alias_key=key20))
            @test CUDACore.GPUCompiler.kernel_argument_invariant_loads(job20) == [20]
            io20 = IOBuffer()
            CUDA.code_ptx(io20, big20_selective, Tuple{typeof(darrs20)}; kernel=true, alias_key=key20)
            ptx20 = String(take!(io20))
            @test count_nc(ptx20) == 1
            @test count_plain(ptx20) == 1
        end
    end
end
