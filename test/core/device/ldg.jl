@testset "ldg" begin
    # NOTE: the wrapping function is necessary because code_llvm has a bug
    # that causes it to ignore the method table; JuliaLang/julia#60718 will
    # likely fix this according to @vchuravy.
    @test @filecheck CUDA.code_llvm(Tuple{Core.LLVMPtr{Int,AS.Global},Int,Val{1}}; raw=true) do args...
        @check "!invariant.load"
        CUDACore.pointerref_ldg(args...)
    end
end


capability(device()) >= v"3.2" && @testset "unsafe_cached_load" begin

@testset for T in (Int8, UInt16, Int32, UInt32, Int64, UInt64, Int128, Float32, Float64)
    d_a = CuArray(ones(T))
    d_b = CuArray(zeros(T))
    @test Array(d_a) != Array(d_b)

    ptr_a = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(d_a))
    ptr_b = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(d_b))

    let ptr_a=ptr_a, ptr_b=ptr_b #JuliaLang/julia#15276
        @on_device unsafe_store!(ptr_b, unsafe_cached_load(ptr_a))
    end

    @test Array(d_a) == Array(d_b)
end

@testset for (N, T) in ((4, Float32), (2, Float64), (4, Int8), (4, Int16), (4, Int32), (2, Int64))
    d_a = CuArray(ones(T, N))
    d_b = CuArray(zeros(T, N))
    @test Array(d_a) != Array(d_b)

    ptr_a = reinterpret(Core.LLVMPtr{NTuple{N, Base.VecElement{T}},AS.Global}, pointer(d_a))
    ptr_b = reinterpret(Core.LLVMPtr{NTuple{N, Base.VecElement{T}},AS.Global}, pointer(d_b))

    let ptr_a=ptr_a, ptr_b=ptr_b #JuliaLang/julia#15276
        @on_device unsafe_store!(ptr_b, unsafe_cached_load(ptr_a, 1, Val(16)), 1, Val(16))
    end

    @test Array(d_a) == Array(d_b)
end

@testset "unsigned index" begin
    # `getelementptr` treats its index as signed, so an unsigned index whose high bit is
    # set must be zero-extended rather than sign-extended (cfr. JuliaLLVM/LLVM.jl#583).
    # the pointer sits at the midpoint so a sign-extended offset would stay in bounds
    # (and read the wrong element) instead of faulting.
    for I in (UInt8, UInt16)
        half = 1 << (8*sizeof(I) - 1)
        a = CUDA.zeros(Int8, 2half + 2)
        b = CUDA.zeros(Int8, 1)
        CUDA.@allowscalar a[1] = 9
        CUDA.@allowscalar a[2half + 1] = 3

        ptr_a = reinterpret(Core.LLVMPtr{Int8,AS.Global}, pointer(a) + half)
        ptr_b = reinterpret(Core.LLVMPtr{Int8,AS.Global}, pointer(b))
        let ptr_a=ptr_a, ptr_b=ptr_b, i=I(half + 1)
            @on_device unsafe_store!(ptr_b, unsafe_cached_load(ptr_a, i))
        end
        @test Array(b) == [3]
    end
end

@testset "Const" begin
    function kernel(a, b, i)
        @inbounds b[i] = Base.Experimental.Const(a)[i]
        return
    end

    buf = IOBuffer()

    a = CuArray([0])
    b = CuArray([0])
    @device_code_ptx io=buf @cuda kernel(a, b, 1)
    @test Array(a) == Array(b)

    asm = String(take!(copy(buf)))
    @test occursin("ld.global.nc", asm)


    function copy_const(A, _B)
        B = Base.Experimental.Const(_B)
        i = threadIdx().x
        if i <= length(A)
            @inbounds A[i] = B[i]
        end
        return
    end

    x = CUDA.zeros(Float64, 32)
    y = CUDA.ones(Float64, length(x))

    @cuda threads=length(x) copy_const(x, y)
    @test Array(x) == Array(y)
end

@testset "Const composite types" begin
    function reduce_const(f, A, _B)
        B = Base.Experimental.Const(_B)
        i = threadIdx().x
        if i <= length(A)
            # using the fields made LLVM split the load and drop `!invariant.load`
            @inbounds A[i] = f(B[i])
        end
        return
    end

    for (T, f, ld) in ((ComplexF32, x -> real(x) + imag(x), "ld.global.nc.b64"),
                       (NTuple{4,Float32}, sum, "ld.global.nc.v2.b64"),
                       (NTuple{4,VecElement{Float32}}, x -> sum(e -> e.value, x),
                        "ld.global.nc.v2.b64"))
        y = CuArray(reinterpret(T, Float32.(1:32*sizeof(T)÷4)))
        x = CUDA.zeros(Float32, length(y))
        buf = IOBuffer()
        @device_code_ptx io=buf @cuda threads=length(x) reduce_const(f, x, y)
        @test Array(x) == map(f, Array(y))
        @test occursin(ld, String(take!(buf)))
    end
end

@testset "Const bits union" begin
    function copy_const(A, _B)
        B = Base.Experimental.Const(_B)
        i = threadIdx().x
        if i <= length(A)
            @inbounds A[i] = B[i]
        end
        return
    end

    buf = IOBuffer()

    y = CuArray(Union{Missing,Int32}[1, missing, 3, missing])
    x = CuArray{Union{Missing,Int32}}(undef, length(y))
    @device_code_ptx io=buf @cuda threads=length(x) copy_const(x, y)
    @test isequal(Array(x), Array(y))

    # both the selector and the value are loaded through the read-only cache
    asm = String(take!(copy(buf)))
    @test occursin(r"ld\.global\.nc\.[bsu]8", asm)
    @test occursin(r"ld\.global\.nc\.[bsu]32", asm)

    y = CuArray(Union{Missing,Bool}[missing, true, false])
    x = CuArray{Union{Missing,Bool}}(undef, length(y))
    @cuda threads=length(x) copy_const(x, y)
    @test isequal(Array(x), Array(y))
end

@testset "Const Vectorized" begin
    function kernel(a, b, i)
        ptr_a = reinterpret(Core.LLVMPtr{NTuple{4, Base.VecElement{Float32}},AS.Global}, pointer(a))
        ptr_b = reinterpret(Core.LLVMPtr{NTuple{4, Base.VecElement{Float32}},AS.Global}, pointer(b))
        unsafe_store!(ptr_b, unsafe_cached_load(ptr_a, i, Val(16)), i, Val(16))
        return
    end

    buf = IOBuffer()

    a = CUDA.ones(Float32, 4)
    b = CUDA.zeros(Float32, 4)
    @device_code_ptx io=buf @cuda kernel(a, b, 1)
    @test Array(a) == Array(b)

    asm = String(take!(copy(buf)))
    # 16-byte vector accesses: v4.b32 on most targets, but newer architectures
    # may prefer fewer, wider components (e.g. v2.b64 on sm_120)
    @test occursin(r"ld\.global\.nc\.v(4|2\.b64)", asm)
    @test occursin(r"st\.global\.v(4|2\.b64)", asm)

    function kernel_const(a, b, i)
        @inbounds b[i] = Base.Experimental.Const(a)[i]
        return
    end

    buf = IOBuffer()

    a = CuArray([NTuple{4, Base.VecElement{Float32}}((1, 1, 1, 1))])
    b = CuArray([NTuple{4, Base.VecElement{Float32}}((0, 0, 0, 0))])
    @device_code_ptx io=buf @cuda kernel(a, b, 1)
    @test Array(a) == Array(b)

    asm = String(take!(copy(buf)))
    # 16-byte vector accesses: v4.b32 on most targets, but newer architectures
    # may prefer fewer, wider components (e.g. v2.b64 on sm_120)
    @test occursin(r"ld\.global\.nc\.v(4|2\.b64)", asm)
    @test occursin(r"st\.global\.v(4|2\.b64)", asm)

    function copy_const(A, _B)
        B = Base.Experimental.Const(_B)
        i = threadIdx().x
        if i <= length(A)
            @inbounds A[i] = B[i]
        end
        return
    end

    x = CuArray([NTuple{4, Base.VecElement{Float32}}((0, 0, 0, 0)) for _ in 1:8])
    y = CuArray([NTuple{4, Base.VecElement{Float32}}((1, 1, 1, 1)) for _ in eachindex(x)])

    @cuda threads=length(x) copy_const(x, y)
    @test Array(x) == Array(y)
end

@testset "L2 eviction hints" begin
    function evict_scalar_kernel!(out_last, out_cached, out_first, inp)
        i = threadIdx().x
        if i <= length(inp)
            T = eltype(inp)
            align = Val(sizeof(T))
            p_in = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(inp))
            p_o1 = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(out_last))
            p_o2 = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(out_cached))
            p_o3 = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(out_first))
            v1 = CUDA.unsafe_load_evict_last(p_in, i, align)
            v2 = CUDA.unsafe_cached_load_evict_last(p_in, i, align)
            v3 = CUDA.unsafe_load_evict_first(p_in, i, align)
            CUDA.unsafe_store_evict_first!(p_o1, v1, i, align)
            CUDA.unsafe_store_evict_first!(p_o2, v2, i, align)
            CUDA.unsafe_store_evict_first!(p_o3, v3, i, align)
        end
        return nothing
    end

    function evict_unaligned_kernel!(out_last, out_cached, out_first, inp_bytes)
        if threadIdx().x == 1
            p_in = reinterpret(Core.LLVMPtr{Float32,AS.Global}, pointer(inp_bytes) + 1)
            p_o1 = reinterpret(Core.LLVMPtr{Float32,AS.Global}, pointer(out_last) + 1)
            p_o2 = reinterpret(Core.LLVMPtr{Float32,AS.Global}, pointer(out_cached) + 1)
            p_o3 = reinterpret(Core.LLVMPtr{Float32,AS.Global}, pointer(out_first) + 1)
            v1 = CUDA.unsafe_load_evict_last(p_in, 1)
            v2 = CUDA.unsafe_cached_load_evict_last(p_in, 1)
            v3 = CUDA.unsafe_load_evict_first(p_in, 1)
            CUDA.unsafe_store_evict_first!(p_o1, v1, 1)
            CUDA.unsafe_store_evict_first!(p_o2, v2, 1)
            CUDA.unsafe_store_evict_first!(p_o3, v3, 1)
        end
        return nothing
    end

    function evict_vec16_kernel!(out_last, out_cached, out_first, inp)
        i = threadIdx().x
        if i <= length(inp)
            T = eltype(inp)
            p_in = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(inp))
            p_o1 = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(out_last))
            p_o2 = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(out_cached))
            p_o3 = reinterpret(Core.LLVMPtr{T,AS.Global}, pointer(out_first))
            v1 = CUDA.unsafe_load_evict_last(p_in, i, Val(16))
            v2 = CUDA.unsafe_cached_load_evict_last(p_in, i, Val(16))
            v3 = CUDA.unsafe_load_evict_first(p_in, i, Val(16))
            CUDA.unsafe_store_evict_first!(p_o1, v1, i, Val(16))
            CUDA.unsafe_store_evict_first!(p_o2, v2, i, Val(16))
            CUDA.unsafe_store_evict_first!(p_o3, v3, i, Val(16))
        end
        return nothing
    end

    @testset "runtime fallback & execution" begin
        for T in (Int8, Float32, Float64, Int32, Int64, UInt32, UInt64)
            inp = CuArray(T.(1:32))
            o1, o2, o3 = CUDA.zeros(T, 32), CUDA.zeros(T, 32), CUDA.zeros(T, 32)
            @cuda threads=32 evict_scalar_kernel!(o1, o2, o3, inp)
            @test Array(o1) == Array(inp)
            @test Array(o2) == Array(inp)
            @test Array(o3) == Array(inp)
        end

        for T in (NTuple{4,Float32}, NTuple{2,Float64}, NTuple{4,VecElement{Float32}})
            inp = CuArray(collect(reinterpret(T, Float32.(1:64))))
            o1 = CuArray{T}(undef, length(inp))
            o2 = CuArray{T}(undef, length(inp))
            o3 = CuArray{T}(undef, length(inp))
            @cuda threads=length(inp) evict_vec16_kernel!(o1, o2, o3, inp)
            @test Array(o1) == Array(inp)
            @test Array(o2) == Array(inp)
            @test Array(o3) == Array(inp)
        end

        # Unaligned pointers with default align=Val(1) must fall back safely without misaligned access
        raw_in = UInt8[0x00; reinterpret(UInt8, [Float32(3.25)]); 0x00; 0x00; 0x00]
        inp_bytes = CuArray(raw_in)
        o1, o2, o3 = CUDA.zeros(UInt8, length(raw_in)), CUDA.zeros(UInt8, length(raw_in)), CUDA.zeros(UInt8, length(raw_in))
        @cuda threads=1 evict_unaligned_kernel!(o1, o2, o3, inp_bytes)
        @test Array(o1)[2:5] == raw_in[2:5]
        @test Array(o2)[2:5] == raw_in[2:5]
        @test Array(o3)[2:5] == raw_in[2:5]
    end

    @testset "offline PTX & ptxas codegen" begin
        ptxas = CUDACore.CUDA_Compiler.ptxas_path
        ptx_unaligned_90 = sprint(io -> CUDA.code_ptx(io, evict_unaligned_kernel!,
                                                      NTuple{4,CuDeviceVector{UInt8,AS.Global}};
                                                      arch=v"9.0", kernel=true, raw=true, dump_module=true))
        @test !occursin("L2::cache_hint", ptx_unaligned_90)
        for (arch_ver, ptxas_arch) in ((v"7.5", "sm_75"), (v"8.0", "sm_80"), (v"9.0", "sm_90"))
            for (fn, T, suffix) in ((evict_scalar_kernel!, Float32, "b32"),
                                    (evict_scalar_kernel!, Float64, "b64"),
                                    (evict_vec16_kernel!, NTuple{4,Float32}, "v4.b32"))
                tt = NTuple{4,CuDeviceVector{T,AS.Global}}
                ptx = sprint(io -> CUDA.code_ptx(io, fn, tt; arch=arch_ver, kernel=true, raw=true, dump_module=true))
                if arch_ver < v"8.0"
                    @test !occursin("createpolicy", ptx)
                    @test !occursin("L2::cache_hint", ptx)
                else
                    @test length(collect(eachmatch(r"createpolicy\.fractional\.L2::evict_last\.b64", ptx))) == 1
                    @test length(collect(eachmatch(r"createpolicy\.fractional\.L2::evict_first\.b64", ptx))) == 1
                    @test length(collect(eachmatch(Regex("ld\\.global\\.L2::cache_hint\\." * replace(suffix, "." => "\\.")), ptx))) == 2
                    @test length(collect(eachmatch(Regex("ld\\.global\\.nc\\.L2::cache_hint\\." * replace(suffix, "." => "\\.")), ptx))) == 1
                    @test length(collect(eachmatch(Regex("st\\.global\\.L2::cache_hint\\." * replace(suffix, "." => "\\.")), ptx))) == 3
                end

                mktempdir() do dir
                    ptx_file = joinpath(dir, "kernel.ptx")
                    cubin_file = joinpath(dir, "kernel.cubin")
                    write(ptx_file, ptx)
                    buf = IOBuffer()
                    run(pipeline(`$ptxas -arch=$ptxas_arch --verbose $ptx_file -o $cubin_file`; stdout=buf, stderr=buf))
                    ptxas_log = String(take!(buf))
                    @test occursin("0 bytes spill stores, 0 bytes spill loads", ptxas_log)
                end
            end
        end
    end
end

@testset "L2 discards" begin
    # 32-bit elements, of which every thread discards a line
    function discard_kernel!(xs)
        line = threadIdx().x + (blockIdx().x - 1i32) * blockDim().x
        first = (line - 1i32) * Int32(CUDACore.L2_DISCARD_BYTES ÷ 4) + 1i32
        first <= length(xs) && CUDACore.unsafe_discard!(pointer(xs, first))
        return
    end

    # the contents are undefined afterwards, until they are written again
    xs = CUDA.ones(Float32, 1024)
    if UInt(pointer(xs)) % CUDACore.L2_DISCARD_BYTES == 0
        @cuda threads=32 discard_kernel!(xs)
        xs .= 2
        @test all(==(2), Array(xs))
    end

    ptxas = CUDACore.CUDA_Compiler.ptxas_path
    for (arch_ver, ptxas_arch) in ((v"7.5", "sm_75"), (v"8.0", "sm_80"), (v"9.0", "sm_90"))
        ptx = sprint(io -> CUDA.code_ptx(io, discard_kernel!, Tuple{CuDeviceVector{Float32,AS.Global}};
                                         arch=arch_ver, kernel=true, raw=true, dump_module=true))
        @test occursin("discard.global.L2", ptx) == (arch_ver >= v"8.0")
        mktempdir() do dir
            write(joinpath(dir, "kernel.ptx"), ptx)
            @test success(`$ptxas -arch=$ptxas_arch $(joinpath(dir, "kernel.ptx")) -o $(joinpath(dir, "kernel.cubin"))`)
        end
    end
end

end

# a device array that does not store element `i` at position `i`
struct RowMajorDeviceMatrix{T} <: AbstractMatrix{T}
    ptr::Core.LLVMPtr{T,CUDACore.AS.Global}
    dims::Dims{2}
end
Base.size(a::RowMajorDeviceMatrix) = a.dims
Base.pointer(a::RowMajorDeviceMatrix) = a.ptr
Base.getindex(a::CUDACore.ConstDeviceArray{T,2,<:Any,<:RowMajorDeviceMatrix{T}}, i::Integer, j::Integer) where {T} =
    CUDACore.unsafe_cached_load(a.a.ptr, (i - 1) * size(a, 2) + j, Val(sizeof(T)))

@testset "linear indices of a ConstDeviceArray" begin
    function copy_const(y, ptr, dims)
        a = CUDACore.ConstDeviceArray{Float32,2,CUDACore.AS.Global,RowMajorDeviceMatrix{Float32}}(RowMajorDeviceMatrix(ptr, dims))
        i = threadIdx().x
        @inbounds y[i] = a[i]
        return
    end

    x = reshape(Float32.(1:15), 3, 5)
    stored = CuArray(permutedims(x))
    y = CUDA.zeros(Float32, 15)
    @cuda threads=15 copy_const(y, pointer(cudaconvert(stored)), size(x))
    @test Array(y) == vec(x)
end
