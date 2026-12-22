# Host-side 3D TMA-Padded Array & Hopper/Blackwell TMA Tensor Map (`CuTensorMap3D`)

export TMAPaddedCuArray, CuTensorMap3D, uses_large_allocation_class
@public validate_tensormap_3d_contract, row_stride_bytes, plane_stride_bytes

"""
    TMAPaddedCuArray{T, A}

3D GPU array whose leading dimension (`x`-row pitch) is padded to a multiple of `align_bytes`
(default 32 B, satisfying BOTH 16 B Hopper TMA `cuTensorMapEncodeTiled` stride rules and
32 B Blackwell `LDG.256`/`STG.256` vector alignment). Eliminates the `Hx = 5` row-stride
alignment trap (`1034 × 4 B = 4136 B ≡ 8 mod 16`, which causes `CUDA_ERROR_INVALID_VALUE`).
"""
struct TMAPaddedCuArray{T, A<:AbstractArray{T, 3}}
    parent::A
    logical_dims::NTuple{3, Int}
    pitch_elems::Int
    halo::NTuple{3, Int}
end

function TMAPaddedCuArray(::Type{T}, nx::Integer, ny::Integer, nz::Integer;
                          halo::NTuple{3, Int}=(5, 5, 5),
                          align_bytes::Int=32) where {T}
    align_bytes >= 16 && ispow2(align_bytes) ||
        throw(ArgumentError("align_bytes must be a power of 2 >= 16; got $align_bytes"))
    (align_bytes % sizeof(T) == 0) ||
        throw(ArgumentError("align_bytes ($align_bytes) must be divisible by sizeof($T) ($(sizeof(T)))"))
    hx, hy, hz = halo
    raw_nx = Int(nx) + 2 * hx
    raw_ny = Int(ny) + 2 * hy
    raw_nz = Int(nz) + 2 * hz
    align_elems = align_bytes ÷ sizeof(T)
    pitch_elems = cld(raw_nx, align_elems) * align_elems
    arr = CuArray{T, 3}(undef, pitch_elems, raw_ny, raw_nz)
    return TMAPaddedCuArray(arr, (raw_nx, raw_ny, raw_nz), pitch_elems, halo)
end

Base.parent(a::TMAPaddedCuArray) = a.parent
Base.eltype(::Type{<:TMAPaddedCuArray{T}}) where {T} = T
Base.eltype(a::TMAPaddedCuArray{T}) where {T} = T
Base.size(a::TMAPaddedCuArray) = a.logical_dims
Base.pointer(a::TMAPaddedCuArray) = pointer(a.parent)
managed_memory(a::TMAPaddedCuArray) = managed_memory(a.parent)
row_stride_bytes(a::TMAPaddedCuArray{T}) where {T} = UInt64(a.pitch_elems * sizeof(T))
plane_stride_bytes(a::TMAPaddedCuArray{T}) where {T} = UInt64(a.pitch_elems * a.logical_dims[2] * sizeof(T))
row_stride_bytes(::PaddedCuArray{T, S, O, SxPad}) where {T, S, O, SxPad} = UInt64(SxPad * aligned_sizeof(T))
plane_stride_bytes(::PaddedCuArray{T, S, O, SxPad}) where {T, S, O, SxPad} = UInt64(SxPad * S[2] * aligned_sizeof(T))

# `cuTensorMapEncodeTiled` takes `globalAddress::Ptr{Cvoid}` even though the address lives
# in GPU device memory; reinterpret `CuPtr` directly instead of `unsafe_convert(Ptr{Cvoid}, ...)`.
@inline _tma_device_ptr(p::CuPtr) = reinterpret(Ptr{Cvoid}, p)
@inline _tma_device_ptr(p::Ptr) = Ptr{Cvoid}(p)

# Map Julia scalar element types to `CUtensorMapDataType`
_tma_datatype(::Type{UInt8})    = CU_TENSOR_MAP_DATA_TYPE_UINT8
_tma_datatype(::Type{UInt16})   = CU_TENSOR_MAP_DATA_TYPE_UINT16
_tma_datatype(::Type{UInt32})   = CU_TENSOR_MAP_DATA_TYPE_UINT32
_tma_datatype(::Type{Int32})    = CU_TENSOR_MAP_DATA_TYPE_INT32
_tma_datatype(::Type{UInt64})   = CU_TENSOR_MAP_DATA_TYPE_UINT64
_tma_datatype(::Type{Int64})    = CU_TENSOR_MAP_DATA_TYPE_INT64
_tma_datatype(::Type{Float16})  = CU_TENSOR_MAP_DATA_TYPE_FLOAT16
_tma_datatype(::Type{Float32})  = CU_TENSOR_MAP_DATA_TYPE_FLOAT32
_tma_datatype(::Type{Float64})  = CU_TENSOR_MAP_DATA_TYPE_FLOAT64
_tma_datatype(::Type{BFloat16}) = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16

function _swizzle_max_box_bytes(swizzle::CUtensorMapSwizzle)
    swizzle == CU_TENSOR_MAP_SWIZZLE_NONE && return typemax(Int)
    swizzle == CU_TENSOR_MAP_SWIZZLE_32B  && return 32
    swizzle == CU_TENSOR_MAP_SWIZZLE_64B  && return 64
    return 128 # all 128B variants cap inner box width at 128 B (cuda.h:24142)
end

"""
    validate_tensormap_3d_contract(::Type{T}, ptr_addr::UInt64,
                                   global_dims::NTuple{3, UInt64},
                                   global_strides::NTuple{2, UInt64},
                                   box_dims::NTuple{3, UInt32},
                                   swizzle::CUtensorMapSwizzle)

Validates all NVIDIA Hopper/Blackwell `cuTensorMapEncodeTiled` hardware invariants
(`cuda.h:24060-24280`) before invoking the driver API. Throws `ArgumentError` on violation.
"""
function validate_tensormap_3d_contract(::Type{T}, ptr_addr::UInt64,
                                        global_dims::NTuple{3, UInt64},
                                        global_strides::NTuple{2, UInt64},
                                        box_dims::NTuple{3, UInt32},
                                        swizzle::CUtensorMapSwizzle) where {T}
    (ptr_addr % UInt64(16) == 0) ||
        throw(ArgumentError("TMA globalAddress (0x$(string(ptr_addr, base=16))) must be 16-byte aligned"))

    for d in 1:3
        (1 <= global_dims[d] <= (UInt64(1) << 32)) ||
            throw(ArgumentError("TMA globalDim[$d]=$(global_dims[d]) must be in 1..2^32"))
        (1 <= box_dims[d] <= UInt32(256)) ||
            throw(ArgumentError("TMA boxDim[$d]=$(box_dims[d]) must be in 1..256"))
    end

    box_x_bytes = Int(box_dims[1]) * sizeof(T)
    (box_x_bytes % 16 == 0) ||
        throw(ArgumentError("TMA boxDim[1]*sizeof($T) = $box_x_bytes B must be a multiple of 16 bytes"))

    max_swz = _swizzle_max_box_bytes(swizzle)
    (box_x_bytes <= max_swz) ||
        throw(ArgumentError("TMA swizzle $swizzle requires boxDim[1]*sizeof($T) ($box_x_bytes B) <= $max_swz B (use CU_TENSOR_MAP_SWIZZLE_NONE for wider halo tiles!)"))

    max_stride = UInt64(1) << 40
    for s_idx in 1:2
        s = global_strides[s_idx]
        (s % UInt64(16) == 0 && s < max_stride) ||
            throw(ArgumentError("TMA globalStrides[$s_idx]=$s B must be a multiple of 16 bytes and < 2^40 (pad leading dim to 16B/32B pitch to avoid Hx=5 misalignment!)"))
    end
    return nothing
end

# The driver function that selects the allocation class is newer than tensor maps
function has_allocation_classes()
    library = Libdl.dlopen(libcuda; throw_error=false)
    return library !== nothing &&
           Libdl.dlsym(library, :cuTensorMapSetAllocationClass; throw_error=false) !== nothing
end

"""
    large_allocation_minimum(dev::CuDevice)

The size in bytes from which on an allocation can use the large class of tensor maps, with which bulk copies
that reach out of bounds are faster, or `nothing` if `dev` or its driver has no such class.
"""
function large_allocation_minimum(dev::CuDevice)
    capability(dev) >= v"9.0" && has_allocation_classes() || return nothing
    bytes = attribute(dev, CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_TENSOR_MIN_SIZE)
    return bytes == typemax(Cint) ? nothing : Int(bytes)
end

# The hardware may touch 128 KiB around the array, so all of that has to be in its allocation
allows_large_allocation_class(minimum, bytes) = minimum !== nothing && bytes >= minimum

# Select the large class for an array of `bytes` bytes if possible, and return whether it is in effect
function select_allocation_class!(tensormap::Ptr{CUtensorMap}, dev::CuDevice, bytes)
    allows_large_allocation_class(large_allocation_minimum(dev), bytes) || return false
    class = Ref(CU_TENSOR_MAP_ALLOC_CLASS_SMALL)
    cuTensorMapSetAllocationClass(tensormap, CU_TENSOR_MAP_ALLOC_CLASS_LARGE, class)
    return class[] == CU_TENSOR_MAP_ALLOC_CLASS_LARGE
end

"""
    CuTensorMap3D{T, P}

Host-owned 3D TMA tensor descriptor (`CUtensorMap`, 128 B) encoded via
`cuTensorMapEncodeTiled`. Automatically adapts via `cudaconvert` to
`CGridConstant{CUtensorMap}` (`.param .align 64 .b8`, `nvvm.grid_constant`) when passed
as a kernel argument while registering the backing array's `Managed` handle for
stream-ordered handoff and CUDA Graph lease tracking.
"""
struct CuTensorMap3D{T, P}
    desc::CUtensorMap
    parent::P
    global_dims::NTuple{3, UInt64}
    global_strides::NTuple{2, UInt64}
    box_dims::NTuple{3, UInt32}
    swizzle::CUtensorMapSwizzle
    l2_promotion::CUtensorMapL2promotion
    oob_fill::CUtensorMapFloatOOBfill
    large_class::Bool
end

"""
    uses_large_allocation_class(tensormap::CuTensorMap3D)

Whether bulk copies with `tensormap` use the wider out-of-bounds window of the large allocation class.
"""
uses_large_allocation_class(tensormap::CuTensorMap3D) = tensormap.large_class

# Call `f` with a pointer to a new tensor map, and return the tensor map and the result of `f`. The driver wants it at
# a multiple of 64 bytes (and C compilers, of 128), but `Ref` aligns to 16.
function with_aligned_tensormap(f)
    buffer = Vector{UInt8}(undef, sizeof(CUtensorMap) + 128)
    GC.@preserve buffer begin
        ptr = pointer(buffer)
        tensormap = Ptr{CUtensorMap}(ptr + mod(-UInt(ptr), UInt(128)))
        result = f(tensormap)
        return unsafe_load(tensormap), result
    end
end

function _encode_tensormap_3d(::Type{T}, parent::P,
                              gdims::NTuple{3, UInt64},
                              gstrides::NTuple{2, UInt64},
                              box_dims::NTuple{3, Integer},
                              swizzle::CUtensorMapSwizzle,
                              l2_promotion::CUtensorMapL2promotion,
                              oob_fill::CUtensorMapFloatOOBfill,
                              element_strides::NTuple{3, Integer}) where {T, P}
    bdims = (UInt32(box_dims[1]), UInt32(box_dims[2]), UInt32(box_dims[3]))
    estrides = (UInt32(element_strides[1]), UInt32(element_strides[2]), UInt32(element_strides[3]))

    gdims_arr = UInt64[gdims[1], gdims[2], gdims[3]]
    gstrides_arr = UInt64[gstrides[1], gstrides[2]]
    bdims_arr = UInt32[bdims[1], bdims[2], bdims[3]]
    estrides_arr = UInt32[estrides[1], estrides[2], estrides[3]]
    bytes = gstrides[2] * gdims[3]

    desc, large_class = GC.@preserve parent gdims_arr gstrides_arr bdims_arr estrides_arr with_aligned_tensormap() do tensormap
        ptr = _tma_device_ptr(pointer(parent))
        validate_tensormap_3d_contract(T, UInt64(ptr), gdims, gstrides, bdims, swizzle)
        cuTensorMapEncodeTiled(
            tensormap,
            _tma_datatype(T),
            UInt32(3),
            ptr,
            gdims_arr,
            gstrides_arr,
            bdims_arr,
            estrides_arr,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            l2_promotion,
            oob_fill
        )
        select_allocation_class!(tensormap, device(), bytes)
    end
    return CuTensorMap3D{T, P}(desc, parent, gdims, gstrides, bdims,
                               swizzle, l2_promotion, oob_fill, large_class)
end

function CuTensorMap3D(arr::TMAPaddedCuArray{T};
                       box_dims::NTuple{3, Integer},
                       swizzle::CUtensorMapSwizzle=CU_TENSOR_MAP_SWIZZLE_NONE,
                       l2_promotion::CUtensorMapL2promotion=CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       oob_fill::CUtensorMapFloatOOBfill=CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                       element_strides::NTuple{3, Integer}=(1, 1, 1)) where {T}
    gdims = (UInt64(arr.logical_dims[1]), UInt64(arr.logical_dims[2]), UInt64(arr.logical_dims[3]))
    gstrides = (row_stride_bytes(arr), plane_stride_bytes(arr))
    return _encode_tensormap_3d(T, arr, gdims, gstrides, box_dims, swizzle, l2_promotion, oob_fill, element_strides)
end

function CuTensorMap3D(arr::PaddedCuArray{T, S};
                       box_dims::NTuple{3, Integer},
                       swizzle::CUtensorMapSwizzle=CU_TENSOR_MAP_SWIZZLE_NONE,
                       l2_promotion::CUtensorMapL2promotion=CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       oob_fill::CUtensorMapFloatOOBfill=CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                       element_strides::NTuple{3, Integer}=(1, 1, 1)) where {T, S}
    gdims = (UInt64(S[1]), UInt64(S[2]), UInt64(S[3]))
    gstrides = (row_stride_bytes(arr), plane_stride_bytes(arr))
    return _encode_tensormap_3d(T, arr, gdims, gstrides, box_dims, swizzle, l2_promotion, oob_fill, element_strides)
end

# Also allow constructing directly from a raw 3D `CuArray` (validated for 16B row pitch!). A bulk store does not write
# past `dims`, so that a tensor map with smaller `dims` than the array protects the halo behind them.
function CuTensorMap3D(arr::CuArray{T, 3}; dims::Dims{3}=size(arr),
                       box_dims::NTuple{3, Integer},
                       swizzle::CUtensorMapSwizzle=CU_TENSOR_MAP_SWIZZLE_NONE,
                       l2_promotion::CUtensorMapL2promotion=CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       oob_fill::CUtensorMapFloatOOBfill=CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                       element_strides::NTuple{3, Integer}=(1, 1, 1)) where {T}
    all(dims .<= size(arr)) ||
        throw(ArgumentError("The dimensions $dims of the tensor map exceed the size $(size(arr)) of the array"))
    row = size(arr, 1) * sizeof(T)
    return _encode_tensormap_3d(T, arr, UInt64.(dims), UInt64.((row, row * size(arr, 2))), box_dims,
                                swizzle, l2_promotion, oob_fill, element_strides)
end

# Passing a `CuTensorMap3D` to `@cuda` or `kernel_compile` converts it automatically
# to a 64B-aligned `__grid_constant__` `CUtensorMap` kernel parameter while registering
# the backing array's `Managed` handle for stream-ordered handoff and CUDA Graph leases.
function Adapt.adapt_structure(to::KernelAdaptor, tmap::CuTensorMap3D)
    backing = if tmap.parent isa TMAPaddedCuArray
        tmap.parent.parent
    elseif tmap.parent isa PaddedCuArray
        tmap.parent.storage
    else
        tmap.parent
    end
    if backing isa DenseCuArray
        push!(to.managed, check_capture(backing.data)[])
    elseif backing isa AbstractArray
        m = managed_memory(backing)
        m === nothing || push!(to.managed, m)
    elseif backing isa Managed
        push!(to.managed, backing)
    end
    return CGridConstant(tmap.desc)
end
