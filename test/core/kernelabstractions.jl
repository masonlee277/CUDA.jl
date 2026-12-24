import KernelAbstractions
import KernelAbstractions as KA
import KernelInterface as KI

struct KAConversionHost{T}
    value::T
    counter::Base.RefValue{Int}
end

struct KAConversionDevice{T}
    value::T
end

Base.broadcastable(arg::KAConversionHost) = Ref(arg)
Base.:+(x::Float32, arg::KAConversionDevice{Float32}) = x + arg.value

function Adapt.adapt_structure(to::CUDA.KernelAdaptor, arg::KAConversionHost)
    arg.counter[] += 1
    KAConversionDevice(Adapt.adapt(to, arg.value))
end

KA.@kernel function copy_converted!(output, arg)
    index = KA.@index(Global)
    @inbounds output[index] = arg.wrapper.value[index]
end

include(joinpath(dirname(pathof(KernelAbstractions)), "..", "test", "testsuite.jl"))

# sparse is tested by cuSPARSE; the others run kernels on KA's POCL-based CPU back-end
ka_skip_tests = Set{String}(["sparse", "CPU synchronization", "fallback test: callable types"])
Testsuite.testsuite(()->CUDABackend(false, false), "CUDA", CUDA, CuArray, CuDeviceArray;
                    skip_tests=ka_skip_tests)
for (PreferBlocks, AlwaysInline) in Iterators.product((true, false), (true, false))
    Testsuite.unittest_testsuite(()->CUDABackend(PreferBlocks, AlwaysInline), "CUDA", CUDA, CuDeviceArray;
                                 skip_tests=ka_skip_tests)
end

@testset "KA.functional" begin
    @test KA.functional(CUDABackend()) == CUDA.functional()
end

@testset "argument conversion" begin
    backend = CUDABackend()
    kernel = copy_converted!(backend)
    input = CuArray(collect(1:257))
    output = similar(input)
    counter = Ref(0)
    arg = (wrapper=KAConversionHost(input, counter),)

    kernel(output, arg; ndrange=length(output))
    synchronize()

    counter[] = 0
    kernel(output, arg; ndrange=length(output))
    synchronize()

    # without `KA.supports_launch_converted`, KernelAbstractions' launcher converts the arguments
    # twice: to compile the kernel (`KI.argconvert`), and again when launching it (`KI.launch`)
    converts_twice = !isdefined(KA, :supports_launch_converted)
    @test counter[] == 1 broken=converts_twice
    @test Array(output) == collect(1:257)

    counter[] = 0
    broadcast_input = CUDA.fill(1f0, 257)
    broadcast_output = similar(broadcast_input)
    broadcast_output .= broadcast_input .+ KAConversionHost(2f0, counter)
    synchronize()

    @test counter[] == 1 broken=converts_twice
    @test Array(broadcast_output) == fill(3f0, 257)
end

KA.@kernel function add_denormals!(a, b)
    i = KA.@index(Global)
    @inbounds a[i] += b[i]
end

KA.@kernel function register_heavy!(out, a, b)
    i = KA.@index(Global)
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
        s = (v01 * v17 + v02 * v18) + (v03 * v19 + v04 * v20) +
            (v05 * v21 + v06 * v22) + (v07 * v23 + v08 * v24) +
            (v09 * v17 + v10 * v18) + (v11 * v19 + v12 * v20) +
            (v13 * v21 + v14 * v22) + (v15 * v23 + v16 * v24)
        out[i] = s
    end
end

@testset "fastmath" begin
    # Fast math flushes Float32 subnormals (add.ftz.f32). Switch back to IEEE mode too,
    # to check that compilation caches the option.
    for fastmath in (false, true, false), workgroupsize in (nothing, 32)
        a = CUDA.zeros(Float32, 2)
        b = CuArray([nextfloat(0.0f0), -nextfloat(0.0f0)])
        kernel = add_denormals!(CUDABackend(; fastmath))
        kernel(a, b; ndrange=2, workgroupsize)
        @test Array(a) == (fastmath ? zeros(Float32, 2) : Array(b))
    end
end

@testset "maxregs" begin
    @test CUDABackend().maxregs === nothing
    @test CUDABackend(false, false, false, false).maxregs === nothing
    @test CUDABackend(; maxregs=32).maxregs === 32
    @test CUDABackend(; maxregs=Int32(32)).maxregs === 32
    @test_throws ArgumentError CUDABackend(; maxregs=0)
    @test_throws ArgumentError CUDABackend(; maxregs=-1)
    @test_throws ArgumentError CUDABackend(; maxregs=false)
    @test_throws ArgumentError CUDABackend(; maxregs=true)

    a = CuArray(Float32[0.1, 0.2, 0.3, 0.4])
    b = CuArray(Float32[0.05, 0.1, 0.15, 0.2])
    out_default = similar(a)
    out_capped = similar(a)

    k_default = register_heavy!(CUDABackend())
    k_capped = register_heavy!(CUDABackend(; maxregs=32))
    k_default(out_default, a, b; ndrange=4)
    k_capped(out_capped, a, b; ndrange=4)
    @test Array(out_capped) == Array(out_default)

    ptx_default = sprint(io -> CUDA.@device_code_ptx io=io k_default(out_default, a, b; ndrange=4))
    ptx_capped = sprint(io -> CUDA.@device_code_ptx io=io k_capped(out_capped, a, b; ndrange=4))
    @test !occursin(".maxnreg", ptx_default)
    @test occursin(".maxnreg 32", ptx_capped)
end

KA.@kernel function divide!(out, a, b)
    i = KA.@index(Global)
    @inbounds out[i] = a[i] / b[i]
end

@testset "other compiler options" begin
    @test CUDABackend().options === (;)
    a, b = CuArray(Float32[1, 2, 3, 4]), CuArray(Float32[3, 5, 7, 11])
    out, out_approx = similar(a), similar(a)
    ptx(backend, out) = sprint(io -> CUDA.@device_code_ptx io=io divide!(backend)(out, a, b; ndrange=4))
    @test occursin("div.rn.f32", ptx(CUDABackend(), out))
    @test occursin("div.full.f32", ptx(CUDABackend(; prec_div=1), out_approx))
    @test Array(out_approx) ≈ Array(out)
    @test_throws "unsupported keyword argument" divide!(CUDABackend(; precdiv=0))(out, a, b; ndrange=4)
end

# (`exp` and `cbrt` are functions of libdevice that the options replace, `atan` and `hypot` divide and have a root)
transcendental(a, b) = (a / b, 1 / sqrt(a), exp(b) + cbrt(a), atan(b, a) + hypot(a, b), a^b)

KA.@kernel function transcendental!(out, a, b)
    i = KA.@index(Global)
    @inbounds out[i] = transcendental(a[i], b[i])
end

KA.@kernel function transcendental_twice!(out, out_also, a, b, name, name_also)
    i = KA.@index(Global)
    @inbounds out[i] = CUDACore.GPUCompiler.with_math(transcendental, name, a[i], b[i])
    @inbounds out_also[i] = CUDACore.GPUCompiler.with_math(transcendental, name_also, a[i], b[i])
end

@testset "one kernel of two that divide in different ways" begin
    using CUDACore.CUDAKernels: joined_backend
    exact = CUDABackend(; maxregs=32)
    fast = CUDABackend(; prec_div=0, math_diet=:sfu_diet_keep_pow, codegen=:nvvm)
    corrected = CUDABackend(; shared_recip=:rcp_2nr_markstein_all, lsr=false, maxregs=64)

    @test first(joined_backend(exact, fast)) == fast
    @test first(joined_backend(exact, corrected)) == corrected
    @test joined_backend(exact, CUDABackend(; ftz=true)) === nothing
    @test joined_backend(exact, CUDABackend(; fastmath=true)) === nothing
    # a kernel whose back-end says nothing about its accuracy may say it itself. These joins would pass over that without an error
    @test joined_backend(exact, CUDABackend(; prec_div=2)) === nothing
    @test joined_backend(CUDABackend(; prec_div=2), CUDABackend(; prec_div=2)) !== nothing
    CUDACore.DEFAULT_PREC_DIV[] = 0
    try
        @test joined_backend(exact, exact) === joined_backend(exact, fast) === nothing
        @test joined_backend(fast, corrected) !== nothing
    finally
        CUDACore.DEFAULT_PREC_DIV[] = nothing
    end

    n = 2^16
    a, b = CuArray(exp.(range(-80f0, 80f0, n))), CuArray(Float32.(20 .* sin.(1:n)))
    function alone(backend)
        out = CuArray{NTuple{5,Float32}}(undef, n)
        transcendental!(backend)(out, a, b; ndrange=n)
        return reinterpret(UInt32, Array(out))
    end
    @test alone(exact) != alone(fast)
    for backends in ((exact, fast), (fast, corrected), (corrected, exact))
        backend, names = joined_backend(backends...)
        outs = map(_ -> CuArray{NTuple{5,Float32}}(undef, n), backends)
        transcendental_twice!(backend)(outs..., a, b, map(Val, names)...; ndrange=n)
        @test map(out -> reinterpret(UInt32, Array(out)), outs) == map(alone, backends)
    end
end

KA.@kernel function transcendental_named!(out, out_also, quotient, a, b, name, name_also)
    i = KA.@index(Global)
    @inbounds out[i] = CUDACore.GPUCompiler.with_accuracy(transcendental, name, a[i], b[i])
    @inbounds out_also[i] = CUDACore.GPUCompiler.with_accuracy(transcendental, name_also, a[i], b[i])
    @inbounds quotient[i] = a[i] / b[i]
end

@testset "calculations that name their accuracy" begin
    using CUDACore.CUDAKernels: math_options
    n = 2^16
    a, b = CuArray(exp.(range(-80f0, 80f0, n))), CuArray(Float32.(20 .* sin.(1:n)))
    function alone(backend)
        out = CuArray{NTuple{5,Float32}}(undef, n)
        transcendental!(backend)(out, a, b; ndrange=n)
        return reinterpret(UInt32, Array(out))
    end
    named!(backend, names...) = (outs = (CuArray{NTuple{5,Float32}}(undef, n), CuArray{NTuple{5,Float32}}(undef, n), similar(a));
                                 transcendental_named!(backend)(outs..., a, b, map(Val, names)...; ndrange=n);
                                 map(out -> reinterpret(UInt32, Array(out)), outs))
    # nobody has said what this is
    @test_throws "accuracy `unheard_of`" named!(CUDABackend(), :unheard_of, :unheard_of)

    backends = (test_exact = CUDABackend(), test_fast = CUDABackend(; prec_div=0, math_diet=:sfu_diet_keep_pow, codegen=:nvvm),
                test_corrected = CUDABackend(; shared_recip=:rcp_2nr_markstein_all))
    CUDACore.name_accuracy!(:test_exact, math_options(backends.test_exact))
    CUDACore.name_accuracy!(:test_fast, math_options(backends.test_fast); kernel=(; codegen=:nvvm))
    CUDACore.name_accuracy!(:test_corrected, math_options(backends.test_corrected); without_shared_memory=(; lsr=false))
    exact_quotient = reinterpret(UInt32, Array(a) ./ Array(b))
    normal = isfinite.(Array(a) ./ Array(b)) .& .!issubnormal.(Array(a) ./ Array(b))
    for first in keys(backends), second in keys(backends)
        out, out_also, quotient = named!(CUDABackend(), first, second)
        @test out == alone(backends[first]) && out_also == alone(backends[second])
        @test quotient[normal] == exact_quotient[normal]
    end
    # the caller says how accurate the kernel is
    out, out_also, _ = named!(backends.test_fast, :test_exact, :test_corrected)
    @test out == out_also == alone(backends.test_fast)
    # a session that goes on while its code is edited: what a calculation says now counts, and not what it said before
    @eval edited(x, y) = CUDACore.GPUCompiler.with_accuracy(/, Val(:test_fast), x, y)
    @eval KA.@kernel function editable!(out, a, b)
        i = KA.@index(Global)
        @inbounds out[i] = edited(a[i], b[i])
    end
    c = CuArray(1 .+ rand(Float32, n))
    function ratios()
        out = similar(c)
        Base.invokelatest(() -> editable!(CUDABackend())(out, c, b; ndrange=n))
        return reinterpret(UInt32, Array(out))
    end
    fast, exact = ratios(), reinterpret(UInt32, Array(c) ./ Array(b))
    @test fast != exact
    @eval edited(x, y) = x / y                                                                  # the mark is gone
    @test ratios() == exact
    @eval edited(x, y) = CUDACore.GPUCompiler.with_accuracy(/, Val(:test_exact), x, y)          # another name
    @test ratios() == exact
    @eval edited(x, y) = CUDACore.GPUCompiler.with_accuracy(/, Val(:test_fast), x, y)           # and back
    @test ratios() == fast

    # an accuracy that kernels have can't change
    @test_throws ArgumentError CUDACore.name_accuracy!(:test_fast, math_options(backends.test_exact))
end

KA.@kernel function store_global_linear!(A)
    I = KA.@index(Global, Linear)
    @inbounds A[I] = I
end

KA.@kernel function store_last_index!(A)
    I = KA.@index(Global, Linear)
    if I == prod(KA.@ndrange())
        @inbounds A[1] = I
        @inbounds A[2] = KA.@index(Global, Cartesian)[2]
    end
end

@testset "launch configuration" begin
    backend = CUDABackend()
    # a dynamic N-d range is indexed without divisions
    kernel = store_global_linear!(backend)
    A = CUDA.zeros(Int, 64, 32, 16)
    ptx = sprint(io -> CUDA.@device_code_ptx io=io kernel(A; ndrange=size(A)))
    @test !occursin("div.", ptx)
    @test !occursin("rem.", ptx)
    @test Array(A) == LinearIndices(A)

    # tuning for more blocks (the testsuite above uses the default)
    Testsuite.launch_testsuite(()->CUDABackend(; prefer_blocks=true), CuArray)

    # iteration spaces that don't fit 32-bit indices
    kernel = store_last_index!(backend)
    A = CUDA.zeros(Int, 2)
    for dims in ((2^16 + 1, 2^15), (2^11 + 1, 2^10, 2^9, 2), (1, 1, 1, 2^31 + 1))
        kernel(A; ndrange=dims)
        @test Array(A) == [prod(dims), dims[2]]
    end
end

function ki_store_index!(A)
    i = KI.get_global_id().x
    if i <= length(A)
        @inbounds A[i] = i
    end
    return
end

@testset "compiler options and tuning" begin
    # a static workgroup size bounds the number of threads per block
    A = CUDA.zeros(Int, 1024)
    kernel = store_global_linear!(CUDABackend(), 256)
    ptx = sprint(io -> CUDA.@device_code_ptx io=io kernel(A; ndrange=length(A)))
    @test occursin(".maxntid 256", ptx)
    @test Array(A) == 1:1024

    # tuning receives the number of work-items; prefer_blocks launches more, smaller blocks
    kernel = KI.@launch CUDABackend() launch=false ki_store_index!(A)
    threads = KI.launch_configuration(kernel; nitems=1024).workgroupsize
    @test threads <= 1024
    kernel = KI.@launch CUDABackend(; prefer_blocks=true) launch=false ki_store_index!(A)
    fewer = KI.launch_configuration(kernel; nitems=1024).workgroupsize
    @test fewer < threads
    # ... but not for a bound on the workgroup size alone
    @test KI.launch_configuration(kernel; max_work_group_size=1024).workgroupsize == threads
    KI.@launch CUDABackend(; prefer_blocks=true) ndrange=length(A) ki_store_index!(A)
    @test Array(A) == 1:1024
end

KA.@kernel function ka_store_then_load!(y, x)
    i = KA.@index(Global)
    @inbounds begin
        y[i] = 1f0
        v = x[i]
        y[i] = v + 1f0
    end
end

struct KAReadOnlyTable{A}
    data::A
end
Base.@propagate_inbounds Base.getindex(t::KAReadOnlyTable, i) = t.data[i]
Adapt.adapt_structure(to::CUDA.KernelAdaptor, t::KAReadOnlyTable) =
    KAReadOnlyTable(Adapt.adapt(to, t.data))
CUDACore.alias_invariant(::Type{<:KAReadOnlyTable}) = true

struct KAConstTripleF32
    a::Float32
    b::Float32
    c::Float32
end

KA.@kernel function ka_const_selective!(y, @Const(x), z)
    i = KA.@index(Global)
    @inbounds begin
        t = x[i]
        y[i] = t.a + t.b + t.c + z[i]
    end
end

KA.@kernel function ka_fastmath_alias!(y, x)
    i = KA.@index(Global)
    @inbounds begin
        y[i] = 1f0
        v = x[i]
        y[i] = v / (v + 3f0) + 1f0
    end
end

KA.@kernel function ka_highreg_alias!(y, x)
    i = KA.@index(Global)
    @inbounds begin
        vals = ntuple(k -> x[i, k], Val(70))
        y[i, 1] = 1f0
        s = 0f0
        for k in 1:70
            s += vals[k]
        end
        y[i, 1] = s
    end
end

KA.@kernel function ka_many_selective!(arrs, tbl)
    i = KA.@index(Global)
    @inbounds begin
        v1 = arrs[2][i]
        arrs[1][i] = 1f0
        v2 = arrs[2][i]
        arrs[1][i] = v1 + v2 + tbl[i]
    end
end

KA.@kernel function ka_dup56_selective!(out, adv, fields, @Const(tbl))
    i = KA.@index(Global)
    @inbounds begin
        v1 = adv.u[i] + adv.v[i] + adv.w[i]
        out[i] = 1f0
        v2 = fields.u[i] + fields.v[i] + fields.w[i]
        out[i] = v1 + v2 + fields.rest[end][i] + tbl[i]
    end
end

@testset "argument aliasing" begin
    backend = CUDABackend()
    a = CUDA.zeros(Float32, 32)
    b = CUDA.zeros(Float32, 32)

    # disjoint KA launch gets !alias.scope / !noalias and eliminates the dead first store
    k = ka_store_then_load!(backend, 32)
    ir = sprint(io -> CUDA.@device_code_llvm io=io raw=true debuginfo=:none k(a, b; ndrange=32))
    @test occursin("!alias.scope", ir)
    @test occursin("!noalias", ir)
    @test !occursin("store float 1.000000e+00", ir)
    @test all(==(1f0), Array(a))

    # aliased launch and overlapping views respecialize soundly
    fill!(a, 0f0)
    k(a, a; ndrange=32)
    @test all(==(2f0), Array(a))

    fill!(a, 0f0)
    k(view(a, 1:16), view(a, 17:32); ndrange=16)
    @test all(==(1f0), Array(a)[1:16])

    fill!(a, 0f0)
    k(view(a, 1:16), view(a, 1:32); ndrange=16)
    @test all(==(2f0), Array(a)[1:16])

    # dynamic-workgroupsize KA launches work for both disjoint and aliased arguments,
    # including when the aliased cubin needs more registers than the disjoint cubin
    k_dyn = ka_store_then_load!(backend)
    fill!(a, 0f0)
    fill!(b, 0f0)
    k_dyn(a, b; ndrange=32)
    @test all(==(1f0), Array(a))
    fill!(a, 0f0)
    k_dyn(a, a; ndrange=32)
    @test all(==(2f0), Array(a))

    a_hr = CUDA.zeros(Float32, 1024, 70)
    b_hr = CUDA.ones(Float32, 1024, 70)
    k_hr = ka_highreg_alias!(backend)
    k_hr(a_hr, b_hr; ndrange=1024)
    @test all(==(70f0), Array(view(a_hr, :, 1)))
    fill!(a_hr, 0f0)
    k_hr(a_hr, a_hr; ndrange=1024)
    @test all(==(0f0), Array(view(a_hr, :, 1)))

    # disabling ARGUMENT_ALIASING disables !alias.scope on KA launches
    old_aliasing = CUDACore.ARGUMENT_ALIASING[]
    try
        CUDACore.ARGUMENT_ALIASING[] = false
        ir_off = sprint(io -> CUDA.@device_code_llvm io=io raw=true debuginfo=:none k(a, b; ndrange=32))
        @test !occursin("!alias.scope", ir_off)
    finally
        CUDACore.ARGUMENT_ALIASING[] = old_aliasing
    end

    # @Const on a KA kernel gets selective ld.global.nc via alias_invariant(Const)
    x_tri = CUDA.fill(KAConstTripleF32(1f0, 2f0, 3f0), 32)
    z_f32 = CUDA.fill(4f0, 32)
    k_const = ka_const_selective!(backend, 32)
    ir_const = sprint(io -> CUDA.@device_code_llvm io=io raw=true debuginfo=:none k_const(a, x_tri, z_f32; ndrange=32))
    @test occursin("!alias.scope", ir_const)
    @test length(collect(eachmatch(r"!invariant\.load", ir_const))) == 3
    ptx_const = sprint(io -> CUDA.@device_code_ptx io=io k_const(a, x_tri, z_f32; ndrange=32))
    @test length(collect(eachmatch(r"ld\.global\.nc\.", ptx_const))) == 3
    @test length(collect(eachmatch(r"ld\.global\.(?!nc\.)", ptx_const))) == 1
    @test all(==(10f0), Array(a))

    # backend compiler options (fastmath=true) are preserved across aliased respecialize
    k_fm = ka_fastmath_alias!(CUDABackend(; fastmath=true), 32)
    fill!(a, 0f0)
    ptx_fm = sprint(io -> CUDA.@device_code_ptx io=io k_fm(a, a; ndrange=32))
    @test occursin("div.approx.ftz.f32", ptx_fm) || occursin("rcp.approx.ftz.f32", ptx_fm)
    @test !occursin("div.rn.f32", ptx_fm)
    @test all(≈(1.25f0), Array(a))

    # 25-array KA kernel with alias_invariant table gets ALL_DISJOINT_KEY, !noalias, and selective ld.global.nc
    arrs24 = ntuple(_ -> CUDA.ones(Float32, 32), 24)
    tbl = KAReadOnlyTable(CUDA.fill(5f0, 32))
    k25 = ka_many_selective!(backend, 32)
    ir25 = sprint(io -> CUDA.@device_code_llvm io=io raw=true debuginfo=:none k25(arrs24, tbl; ndrange=32))
    @test occursin("!alias.scope", ir25)
    @test occursin("!noalias", ir25)
    @test length(collect(eachmatch(r"!invariant\.load", ir25))) == 1
    ptx25 = sprint(io -> CUDA.@device_code_ptx io=io k25(arrs24, tbl; ndrange=32))
    @test length(collect(eachmatch(r"ld\.global\.nc\.", ptx25))) == 1
    @test length(collect(eachmatch(r"ld\.global\.(?!nc\.)", ptx25))) == 1
    @test all(==(7f0), Array(arrs24[1]))

    # aliased 25-array launch falls back soundly (v1=0, write 1, v2=1, tbl=5 -> 6f0; unsound would give 5f0)
    fill!(arrs24[1], 0f0)
    aliased24 = (arrs24[1], arrs24[1], arrs24[3:24]...)
    k25(aliased24, tbl; ndrange=32)
    @test all(==(6f0), Array(arrs24[1]))

    # 56-array KA kernel with 3 read-only duplicates (like advecting velocity + model fields)
    # respecializes to AliasPartition with !noalias, selective ld.global.nc, sound write-read
    # hazard when output is duplicated, CUDA.capture compatibility, and no extra host allocation
    out56 = CUDA.zeros(Float32, 32)
    u56 = CUDA.fill(2f0, 32)
    v56 = CUDA.fill(3f0, 32)
    w56 = CUDA.fill(4f0, 32)
    rest48 = ntuple(_ -> CUDA.ones(Float32, 32), 48)
    tbl56 = CUDA.fill(5f0, 32)
    adv56 = (u=u56, v=v56, w=w56)
    fields56 = (u=u56, v=v56, w=w56, rest=rest48)
    k56 = ka_dup56_selective!(backend, 32)
    k56(out56, adv56, fields56, tbl56; ndrange=32)
    @test all(==(24f0), Array(out56))

    # every cubin eliminates the dead store and emits selective ld.global.nc for @Const(tbl).
    # a launch that converts its arguments first compiles only the one with the AliasPartition;
    # otherwise there is one with the default ALL_DISJOINT_KEY, too
    k56_ir = sprint(io -> CUDA.@device_code_llvm io=io raw=true debuginfo=:none k56(out56, adv56, fields56, tbl56; ndrange=32))
    @test occursin("!noalias", k56_ir)
    @test !occursin("store float 1.000000e+00", k56_ir)
    k56_ptx = sprint(io -> CUDA.@device_code_ptx io=io k56(out56, adv56, fields56, tbl56; ndrange=32))
    @test occursin(".entry ", k56_ptx)
    @test count("ld.global.nc.", k56_ptx) == count(".entry ", k56_ptx)

    # adversarial: output aliased with adv.u and fields.u preserves write-then-read hazard
    fill!(out56, 0f0)
    k56(out56, (u=out56, v=v56, w=w56), (u=out56, v=v56, w=w56, rest=rest48), tbl56; ndrange=32)
    # v1 = 0+3+4 = 7, out = 1, v2 = 1+3+4 = 8, rest = 1, tbl = 5 -> 21f0 (unsound would give 20f0)
    @test all(==(21f0), Array(out56))

    # CUDA.capture works with 56-array duplicate-pointer KA kernel
    fill!(out56, 0f0)
    g_dup56 = CUDA.capture() do
        k56(out56, adv56, fields56, tbl56; ndrange=32)
    end
    CUDA.launch(CUDA.instantiate(g_dup56))
    @test all(==(24f0), Array(out56))

    # steady-state host allocations on 56-array duplicate-pointer KA kernel: no more of them than
    # without aliasing. `cufunction_as` allocates two objects with the compiler options to look up
    # the kernel, and each holds the AliasPartition, so these two may be larger
    run_ka56(kern, o, a56, f56, t56) = (kern(o, a56, f56, t56; ndrange=32); nothing)
    alloc56 = Dict{Bool,Int}()
    bytes56 = Dict{Bool,Int}()
    old_aliasing56 = CUDACore.ARGUMENT_ALIASING[]
    try
        for flag in (false, true)
            CUDACore.ARGUMENT_ALIASING[] = flag
            run_ka56(k56, out56, adv56, fields56, tbl56)
            run_ka56(k56, out56, adv56, fields56, tbl56)
            CUDA.synchronize()
            alloc56[flag] = @allocations run_ka56(k56, out56, adv56, fields56, tbl56)
            bytes56[flag] = @allocated run_ka56(k56, out56, adv56, fields56, tbl56)
        end
    finally
        CUDACore.ARGUMENT_ALIASING[] = old_aliasing56
    end
    @test alloc56[true] <= alloc56[false]
    @test bytes56[true] < bytes56[false] + 3 * sizeof(CUDACore.AliasPartition)

    # >=40 heterogeneous argument types compute default_alias_key with 0 host allocations
    let vecT = typeof(cudaconvert(a)),
        hetero_tt = Tuple{ntuple(i -> isodd(i) ? vecT : Val{i}, 40)...}
        check_default_key(::Type{TT}) where {TT} = CUDACore.default_alias_key(typeof(identity), TT)
        alloc_default_key(::Type{TT}) where {TT} = @allocated CUDACore.default_alias_key(typeof(identity), TT)
        @test check_default_key(hetero_tt) == CUDACore.ALL_DISJOINT_KEY
        @test alloc_default_key(hetero_tt) == 0
    end

    # CUDA.capture works with KA kernels (disjoint and aliased)
    fill!(a, 0f0)
    fill!(b, 0f0)
    g_disj = CUDA.capture() do
        k(a, b; ndrange=32)
    end
    CUDA.launch(CUDA.instantiate(g_disj))
    @test all(==(1f0), Array(a))

    fill!(a, 0f0)
    g_alias = CUDA.capture() do
        k(a, a; ndrange=32)
    end
    CUDA.launch(CUDA.instantiate(g_alias))
    @test all(==(2f0), Array(a))
end
