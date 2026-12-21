# 32B/16B-aligned row-padded CUDA arrays (`PaddedCuArray`) and 8-byte pointer-only
# device arrays (`PaddedStaticDeviceArray`) with 2-stage `assume_align` GEP indexing
# for `KernelAbstractions.CoarsenedIndex{C}`.
#
# Why this exists:
#   Standard Oceananigans `halo=(5,5,5)` 3D Float32 fields have row stride `Sx = Nx + 10`
#   (e.g. 522, 778, 1034 -> `Sx % 4 == 2`), placing 0% of rows on 8B/16B/32B boundaries
#   and forcing every 32-thread warp (`128 B`) across 5x 32B L1/L2 sectors (+25% traffic).
#   `PaddedCuArray` shifts the physical base by `LeadPad = mod(Ox, AlignElems)` and pads
#   the x-stride to `SxPad = cld(Sx, AlignElems) * AlignElems` (`AlignElems = 8` -> 32B
#   aligned for Float32, <0.6% VRAM overhead at 1024^2x100!), leaving the logical
#   parent/offset indexing 100% unchanged while enabling:
#     - Zero 32B sector splits even at `C = 1`
#     - Automatic `LDG.64`/`STG.64` (`C = 2`), `LDG.128`/`STG.128` (`C = 4`), and
#       Blackwell `LDG.256`/`STG.256` (`C = 8`) via `CoarsenedIndex{C}` 2-stage GEP!

import KernelAbstractions as KA

@public PaddedCuArray, PaddedStaticDeviceArray, UnpaddedStaticOffsetCuArray, UnpaddedStaticDeviceArray

# Emit `@llvm.assume(i1 true) [ "align"(ptr addrspace(1) %p, i64 Align) ]`
@inline @generated function assume_align_global(ptr::LLVMPtr{T, AS.Global}, ::Val{Align}) where {T, Align}
    ir = """
    declare void @llvm.assume(i1)
    define i8 addrspace(1)* @entry(i8 addrspace(1)* %p) #0 {
        call void @llvm.assume(i1 true) [ "align"(i8 addrspace(1)* %p, i64 $Align) ]
        ret i8 addrspace(1)* %p
    }
    attributes #0 = { alwaysinline }
    """
    return quote
        Base.@_inline_meta
        Base.llvmcall(($ir, "entry"), LLVMPtr{$T, AS.Global}, Tuple{LLVMPtr{$T, AS.Global}}, ptr)
    end
end

"""
    PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes}

8-byte pointer-only 3D device offset array whose `iptr` points directly to the
`AlignBytes`-aligned interior origin `(i=1, j=1+Oy, k=1+Oz)` inside a 256B-aligned
backing `CuVector{T}` with x-stride `SxPad` (`SxPad * sizeof(T) % AlignBytes == 0`).

Indexing with `i::KA.CoarsenedIndex{C}` performs a 2-stage GEP:
  1. `bp = assume_align_global(a.iptr + ((i.base - 1) + SxPad*((j - Oy - 1) + Sy*(k - Oz - 1))) * sizeof(T), Val(align))`
  2. `unsafe_load(bp, i.delta + 1, Val(sizeof(T)))`
preventing LLVM `InstCombine` from turning constant offsets into `or`, so LLVM's
`LoadStoreVectorizer` emits `v2`/`v4`/`v8` vector loads and stores automatically on
completely unmodified scalar `@kernel` functions.
"""
struct PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes} <: DenseArray{T, 3}
    iptr::LLVMPtr{T, AS.Global}
end

Base.size(::PaddedStaticDeviceArray{T, SxPad, Sy, Sz}) where {T, SxPad, Sy, Sz} = (SxPad, Sy, Sz)
Base.axes(::PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz}) where {T, SxPad, Sy, Sz, Ox, Oy, Oz} =
    ((Ox+1):(Ox+SxPad), (Oy+1):(Oy+Sy), (Oz+1):(Oz+Sz))
Base.IndexStyle(::Type{<:PaddedStaticDeviceArray}) = IndexCartesian()
Base.pointer(a::PaddedStaticDeviceArray) = a.iptr

# Participate natively in CUDA argument aliasing & 32B streaming gate
@inline alias_pointer_offset(::Type{<:PaddedStaticDeviceArray}) = 0
@inline function alias_extent(a::PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz}) where {T, SxPad, Sy, Sz, Ox, Oy, Oz}
    start = UInt(a.iptr + Ox * aligned_sizeof(T))
    return start, start + UInt(SxPad * Sy * Sz * aligned_sizeof(T))
end
@inline function alias_streaming_aligned(a::PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes}) where {T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes}
    return AlignBytes >= 32 && (UInt(a.iptr) & UInt(31)) == 0 && ((SxPad * aligned_sizeof(T)) & 31) == 0
end

# Scalar indexing (C = 1): still benefits from 32B row alignment (zero 32B sector splits!)
@inline function Base.getindex(a::PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz},
                               i::Integer, j::Integer, k::Integer) where {T, SxPad, Sy, Sz, Ox, Oy, Oz}
    idx = (Int(i) - 1) + SxPad * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
    return unsafe_load(a.iptr, idx + 1, Val(aligned_sizeof(T)))
end

@inline function Base.setindex!(a::PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz},
                                v, i::Integer, j::Integer, k::Integer) where {T, SxPad, Sy, Sz, Ox, Oy, Oz}
    idx = (Int(i) - 1) + SxPad * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
    unsafe_store!(a.iptr, convert(T, v)::T, idx + 1, Val(aligned_sizeof(T)))
    return a
end

# @Const (read-only cache `ld.global.nc.{b32,v2.b32,v4.b32,v8.b32}`) for `PaddedStaticDeviceArray`!
@inline function Base.getindex(c::ConstDeviceArray{T, 3, AS.Global, <:PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz}},
                               i::Integer, j::Integer, k::Integer) where {T, SxPad, Sy, Sz, Ox, Oy, Oz}
    a = c.a
    idx = (Int(i) - 1) + SxPad * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
    return unsafe_cached_load(a.iptr, idx + 1, Val(aligned_sizeof(T)))
end

# Coarsened indexing (C in {2, 4, 8}): 2-stage aligned GEP -> automatic LDG.{64,128,256} / STG.{64,128,256}!
if isdefined(KA, :CoarsenedIndex)
    @inline function Base.getindex(a::PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes},
                                   i::KA.CoarsenedIndex{C}, j::Integer, k::Integer) where {T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes, C}
        align = min(AlignBytes, C * aligned_sizeof(T))
        base_elems = (i.base - 1) + SxPad * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
        bp = assume_align_global(a.iptr + base_elems * aligned_sizeof(T), Val(align))
        return unsafe_load(bp, i.delta + 1, Val(aligned_sizeof(T)))
    end

    @inline function Base.setindex!(a::PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes},
                                    v, i::KA.CoarsenedIndex{C}, j::Integer, k::Integer) where {T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes, C}
        align = min(AlignBytes, C * aligned_sizeof(T))
        base_elems = (i.base - 1) + SxPad * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
        bp = assume_align_global(a.iptr + base_elems * aligned_sizeof(T), Val(align))
        unsafe_store!(bp, convert(T, v)::T, i.delta + 1, Val(aligned_sizeof(T)))
        return a
    end

    @inline function Base.getindex(c::ConstDeviceArray{T, 3, AS.Global, <:PaddedStaticDeviceArray{T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes}},
                                   i::KA.CoarsenedIndex{C}, j::Integer, k::Integer) where {T, SxPad, Sy, Sz, Ox, Oy, Oz, AlignBytes, C}
        a = c.a
        align = min(AlignBytes, C * aligned_sizeof(T))
        base_elems = (i.base - 1) + SxPad * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
        bp = assume_align_global(a.iptr + base_elems * aligned_sizeof(T), Val(align))
        return unsafe_cached_load(bp, i.delta + 1, Val(aligned_sizeof(T)))
    end
end

"""
    PaddedCuArray{T, S, O, SxPad, AlignElems}

Host-side 3D GPU offset array backed by a single 256B-aligned `CuVector{T}` with
`LeadPad = mod(O[1], AlignElems)` and x-stride `SxPad = cld(S[1], AlignElems) * AlignElems`.
Adapts via `KernelAdaptor` to the 8-byte `PaddedStaticDeviceArray` on device.
"""
struct PaddedCuArray{T, S, O, SxPad, AlignElems, V <: CuVector{T}} <: AbstractArray{T, 3}
    storage::V
end

function PaddedCuArray(host_data::Array{T, 3}, offsets::NTuple{3, Int}; align_elems::Int = 8) where {T}
    Sx, Sy, Sz = size(host_data)
    Ox, Oy, Oz = offsets
    lead_pad = mod(Ox, align_elems)
    SxPad = cld(Sx, align_elems) * align_elems
    total = lead_pad + SxPad * Sy * Sz
    host_buf = zeros(T, total)
    @inbounds for k in 1:Sz, j in 1:Sy
        dst_off = lead_pad + SxPad * ((j - 1) + Sy * (k - 1))
        for i in 1:Sx
            host_buf[dst_off + i] = host_data[i, j, k]
        end
    end
    storage = CuArray(host_buf)
    return PaddedCuArray{T, (Sx, Sy, Sz), (Ox, Oy, Oz), SxPad, align_elems, typeof(storage)}(storage)
end

function PaddedCuArray(::UndefInitializer, ::Type{T}, dims::NTuple{3, Int}, offsets::NTuple{3, Int};
                       align_elems::Int = 8) where {T}
    Sx, Sy, Sz = dims
    lead_pad = mod(offsets[1], align_elems)
    SxPad = cld(Sx, align_elems) * align_elems
    storage = CuVector{T}(undef, lead_pad + SxPad * Sy * Sz)
    fill!(storage, zero(T))
    return PaddedCuArray{T, dims, offsets, SxPad, align_elems, typeof(storage)}(storage)
end

Base.parent(a::PaddedCuArray) = a.storage
Base.size(::PaddedCuArray{T, S}) where {T, S} = S
Base.axes(::PaddedCuArray{T, S, O}) where {T, S, O} =
    ((O[1]+1):(O[1]+S[1]), (O[2]+1):(O[2]+S[2]), (O[3]+1):(O[3]+S[3]))
Base.pointer(a::PaddedCuArray{T, S, O, SxPad, AlignElems}) where {T, S, O, SxPad, AlignElems} =
    pointer(a.storage) + mod(O[1], AlignElems) * aligned_sizeof(T)
managed_memory(a::PaddedCuArray) = managed_memory(a.storage)

function Base.Array(a::PaddedCuArray{T, S, O, SxPad, AlignElems}) where {T, S, O, SxPad, AlignElems}
    Sx, Sy, Sz = S
    lead_pad = mod(O[1], AlignElems)
    host_buf = Array(a.storage)
    out = Array{T, 3}(undef, Sx, Sy, Sz)
    @inbounds for k in 1:Sz, j in 1:Sy
        src_off = lead_pad + SxPad * ((j - 1) + Sy * (k - 1))
        for i in 1:Sx
            out[i, j, k] = host_buf[src_off + i]
        end
    end
    return out
end

function Base.fill!(a::PaddedCuArray{T}, v) where {T}
    fill!(a.storage, convert(T, v))
    return a
end

function Adapt.adapt_structure(to::KernelAdaptor,
                               a::PaddedCuArray{T, S, O, SxPad, AlignElems}) where {T, S, O, SxPad, AlignElems}
    managed = check_capture(a.storage.data)[]
    push!(to.managed, managed)
    ptr = convert(CuPtr{T}, managed.mem) + a.storage.offset
    lead_pad = mod(O[1], AlignElems)
    iptr = reinterpret(LLVMPtr{T, AS.Global}, ptr) + (lead_pad - O[1]) * aligned_sizeof(T)
    AlignBytes = AlignElems * aligned_sizeof(T)
    return PaddedStaticDeviceArray{T, SxPad, S[2], S[3], O[1], O[2], O[3], AlignBytes}(iptr)
end

# Reference unpadded 8-byte `StaticDeviceArray` offset wrapper (matching Oceananigans Wave 1 T1,
# `halo=5` unaligned stride `Sx = Nx + 10`) for apples-to-apples benchmarking!
struct UnpaddedStaticDeviceArray{T, Sx, Sy, Sz, Ox, Oy, Oz} <: DenseArray{T, 3}
    ptr::LLVMPtr{T, AS.Global}
end

Base.size(::UnpaddedStaticDeviceArray{T, Sx, Sy, Sz}) where {T, Sx, Sy, Sz} = (Sx, Sy, Sz)
Base.axes(::UnpaddedStaticDeviceArray{T, Sx, Sy, Sz, Ox, Oy, Oz}) where {T, Sx, Sy, Sz, Ox, Oy, Oz} =
    ((Ox+1):(Ox+Sx), (Oy+1):(Oy+Sy), (Oz+1):(Oz+Sz))
Base.IndexStyle(::Type{<:UnpaddedStaticDeviceArray}) = IndexCartesian()
Base.pointer(a::UnpaddedStaticDeviceArray) = a.ptr

@inline alias_pointer_offset(::Type{<:UnpaddedStaticDeviceArray}) = 0
@inline function alias_extent(a::UnpaddedStaticDeviceArray{T, Sx, Sy, Sz}) where {T, Sx, Sy, Sz}
    start = UInt(a.ptr)
    return start, start + UInt(Sx * Sy * Sz * aligned_sizeof(T))
end
@inline function alias_streaming_aligned(a::UnpaddedStaticDeviceArray{T, Sx}) where {T, Sx}
    return (UInt(a.ptr) & UInt(31)) == 0 && ((Sx * aligned_sizeof(T)) & 31) == 0
end

@inline function Base.getindex(a::UnpaddedStaticDeviceArray{T, Sx, Sy, Sz, Ox, Oy, Oz},
                               i::Integer, j::Integer, k::Integer) where {T, Sx, Sy, Sz, Ox, Oy, Oz}
    idx = (Int(i) - Ox - 1) + Sx * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
    return unsafe_load(a.ptr, idx + 1, Val(aligned_sizeof(T)))
end

@inline function Base.setindex!(a::UnpaddedStaticDeviceArray{T, Sx, Sy, Sz, Ox, Oy, Oz},
                                v, i::Integer, j::Integer, k::Integer) where {T, Sx, Sy, Sz, Ox, Oy, Oz}
    idx = (Int(i) - Ox - 1) + Sx * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
    unsafe_store!(a.ptr, convert(T, v)::T, idx + 1, Val(aligned_sizeof(T)))
    return a
end

@inline function Base.getindex(c::ConstDeviceArray{T, 3, AS.Global, <:UnpaddedStaticDeviceArray{T, Sx, Sy, Sz, Ox, Oy, Oz}},
                               i::Integer, j::Integer, k::Integer) where {T, Sx, Sy, Sz, Ox, Oy, Oz}
    a = c.a
    idx = (Int(i) - Ox - 1) + Sx * ((Int(j) - Oy - 1) + Sy * (Int(k) - Oz - 1))
    return unsafe_cached_load(a.ptr, idx + 1, Val(aligned_sizeof(T)))
end

struct UnpaddedStaticOffsetCuArray{T, S, O, A <: CuArray{T, 3}} <: AbstractArray{T, 3}
    parent::A
end

function UnpaddedStaticOffsetCuArray(host_data::Array{T, 3}, offsets::NTuple{3, Int}) where {T}
    p = CuArray(host_data)
    return UnpaddedStaticOffsetCuArray{T, size(host_data), offsets, typeof(p)}(p)
end

Base.size(::UnpaddedStaticOffsetCuArray{T, S}) where {T, S} = S
Base.axes(::UnpaddedStaticOffsetCuArray{T, S, O}) where {T, S, O} =
    ((O[1]+1):(O[1]+S[1]), (O[2]+1):(O[2]+S[2]), (O[3]+1):(O[3]+S[3]))
Base.Array(a::UnpaddedStaticOffsetCuArray) = Array(a.parent)
Base.fill!(a::UnpaddedStaticOffsetCuArray, v) = (fill!(a.parent, v); a)

function Adapt.adapt_structure(to::KernelAdaptor,
                               a::UnpaddedStaticOffsetCuArray{T, S, O}) where {T, S, O}
    p = Adapt.adapt(to, a.parent)
    return UnpaddedStaticDeviceArray{T, S[1], S[2], S[3], O[1], O[2], O[3]}(p.ptr)
end
