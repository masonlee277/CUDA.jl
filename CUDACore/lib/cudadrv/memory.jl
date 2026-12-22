# Raw memory management


#
# operations on memory
#

@public alloc, free

# a chunk of memory allocated using the CUDA APIs. this memory can reside on the host, on
# the GPU, or can represent specially-formatted memory (like texture arrays). depending on
# all that, the memory object may be `convert`ed to a Ptr, CuPtr, or CuArrayPtr.

abstract type AbstractMemory end

Base.convert(T::Type{<:Union{Ptr,CuPtr,CuArrayPtr}}, mem::AbstractMemory) =
    throw(ArgumentError("Illegal conversion of a $(typeof(mem)) to a $T"))

# ccall integration
#
# taking the pointer of a buffer means returning the underlying pointer,
# and not the pointer of the buffer object itself.
Base.unsafe_convert(T::Type{<:Union{Ptr,CuPtr,CuArrayPtr}}, mem::AbstractMemory) = convert(T, mem)


## device memory

@public DeviceMemory

"""
    DeviceMemory

Device memory residing on the GPU.
"""
struct DeviceMemory <: AbstractMemory
    dev::CuDevice
    ctx::CuContext
    ptr::CuPtr{Cvoid}
    bytesize::Int

    async::Bool
end

DeviceMemory() = DeviceMemory(device(), context(), CU_NULL, 0, false)

Base.pointer(mem::DeviceMemory) = mem.ptr
Base.sizeof(mem::DeviceMemory) = mem.bytesize

Base.show(io::IO, mem::DeviceMemory) =
    @printf(io, "DeviceMemory(%s at %p)", Base.format_bytes(sizeof(mem)), Int(pointer(mem)))

Base.convert(::Type{CuPtr{T}}, mem::DeviceMemory) where {T} =
    convert(CuPtr{T}, pointer(mem))

"""
    alloc(DeviceMemory, bytesize::Integer;
          [async=false], [stream::CuStream], [pool::CuMemoryPool])

Allocate `bytesize` bytes of memory on the device. This memory is only accessible on the
GPU, and requires explicit calls to `unsafe_copyto!`, which wraps `cuMemcpy`,
for access on the CPU.
"""
function alloc(::Type{DeviceMemory}, bytesize::Integer;
               async::Bool=false,
               stream::Union{Nothing,CuStream}=nothing,
               pool::Union{Nothing,CuMemoryPool}=nothing)
    bytesize == 0 && return DeviceMemory()

    ptr_ref = Ref{CUdeviceptr}()
    if async
        stream = @something stream CUDACore.stream()
        if pool !== nothing
            cuMemAllocFromPoolAsync(ptr_ref, bytesize, pool, stream)
        else
            cuMemAllocAsync(ptr_ref, bytesize, stream)
        end
    else
        cuMemAlloc_v2(ptr_ref, bytesize)
    end

    return DeviceMemory(device(), context(), reinterpret(CuPtr{Cvoid}, ptr_ref[]), bytesize, async)
end

function free(mem::DeviceMemory; stream::Union{Nothing,CuStream}=nothing)
    pointer(mem) == CU_NULL && return

    if mem.async
        stream = @something stream CUDACore.stream()
        cuMemFreeAsync(mem, stream)
    else
        cuMemFree_v2(mem)
    end
end


## virtual memory management (VMM) with hardware lossless compression

@public VMMDeviceMemory, CompressibleDeviceMemory, alloc_vmm,
        supports_generic_compression, vmm_allocation_granularity, is_compressed

"""
    VMMDeviceMemory

Device memory allocated via CUDA Virtual Memory Management (`cuMemCreate`,
`cuMemAddressReserve`, `cuMemMap`, `cuMemSetAccess`), optionally backed by hardware
lossless Compute Data Compression (`CU_MEM_ALLOCATION_COMP_GENERIC`, `sm_80+`).
"""
mutable struct VMMDeviceMemory <: AbstractMemory
    dev::CuDevice
    ctx::CuContext
    ptr::CuPtr{Cvoid}
    handle::CUmemGenericAllocationHandle
    bytesize::Int
    mapped_size::Int
    granularity::Int
    requested_compression::Bool
    compressed::Bool
end

const CompressibleDeviceMemory = VMMDeviceMemory

VMMDeviceMemory() =
    VMMDeviceMemory(device(), context(), CU_NULL, CUmemGenericAllocationHandle(0),
                    0, 0, 0, false, false)

Base.pointer(mem::VMMDeviceMemory) = mem.ptr
Base.sizeof(mem::VMMDeviceMemory) = mem.bytesize
is_compressed(mem::VMMDeviceMemory) = mem.compressed

function Base.show(io::IO, mem::VMMDeviceMemory)
    comp = mem.compressed ? "compressed" : "uncompressed"
    @printf(io, "VMMDeviceMemory(%s [%s mapped, %s] at %p)",
            Base.format_bytes(sizeof(mem)), Base.format_bytes(mem.mapped_size),
            comp, Int(pointer(mem)))
end

Base.convert(::Type{CuPtr{T}}, mem::VMMDeviceMemory) where {T} =
    convert(CuPtr{T}, pointer(mem))

"""
    supports_generic_compression(dev::CuDevice=device()) -> Bool

Return whether `dev` supports hardware lossless Compute Data Compression
(`CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED`, available on `sm_80+`).
"""
function supports_generic_compression(dev::CuDevice=device())
    attribute(dev, DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED) == 1
end

# `CUmemLocation` is a tagged union that Clang.jl exposes as raw bytes: the location type is
# stored at byte 0, and the union (an `id`, or a pair of device and locality domain) at byte 4.

"""
    make_mem_location(type::CUmemLocationType, id::Integer) -> CUmemLocation

Describe a memory location that is identified by a single `id`, such as a device ordinal.
"""
function make_mem_location(type::CUmemLocationType, id::Integer)
    loc = Ref(CUmemLocation(ntuple(_ -> UInt8(0), Val(8))))
    GC.@preserve loc begin
        ptr = Base.unsafe_convert(Ptr{CUmemLocation}, loc)
        ptr.type = type
        ptr.id = Cint(id)
    end
    return loc[]
end

"""
    make_localized_mem_location(dev::CuDevice, domain::Integer) -> CUmemLocation

Describe the memory that is local to locality domain `domain` of `dev`, such as a single
die of a multi-die GPU.
"""
function make_localized_mem_location(dev::CuDevice, domain::Integer)
    loc = Ref(CUmemLocation(ntuple(_ -> UInt8(0), Val(8))))
    GC.@preserve loc begin
        ptr = Base.unsafe_convert(Ptr{CUmemLocation}, loc)
        ptr.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        # Clang.jl types the anonymous `localized` struct as `Cvoid`, so store its fields directly
        localized = convert(Ptr{UInt8}, ptr.localized)
        unsafe_store!(localized, UInt8(deviceid(dev)), 1)
        unsafe_store!(localized, UInt8(domain), 2)
    end
    return loc[]
end

"""
    locality_domain_count([dev::CuDevice]) -> Int

The number of locality domains of a device, i.e., parts with their own SMs and nearby memory,
such as the dies of a multi-die GPU. Drivers that don't support them report a single one.
"""
function locality_domain_count(dev::CuDevice=device())
    count = Ref{Cint}(1)
    res = unchecked_cuDeviceGetAttribute(count, DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, dev)
    return res == SUCCESS ? max(Int(count[]), 1) : 1
end

"""
    locality_domain(ptr::CuPtr) -> Union{Nothing,Int}

The locality domain that the allocation `ptr` points into was placed in, or `nothing` if it
wasn't placed in one.
"""
function locality_domain(ptr::CuPtr)
    domain = Ref{Cint}(-1)
    cuPointerGetAttribute(domain, POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, ptr)
    return domain[] < 0 ? nothing : Int(domain[])
end

"""
    resident_locations(ptr::CuPtr, bytes::Integer; granularity::Integer=bytes)

Where the pages of managed memory, or of pageable host memory, currently are: the most common
`CUmemLocation` for every `granularity` bytes. The driver rejects other memory, which doesn't
move. Use [`locality_domain`](@ref) to find out where that was placed.
"""
function resident_locations(ptr::CuPtr, bytes::Integer; granularity::Integer=bytes)
    locations = Vector{CUmemLocation}(undef, cld(bytes, granularity))
    cuMemGetLocationInfo(ptr, bytes, granularity, 0, locations)
    return locations
end

function _vmm_alloc_prop(dev::CuDevice; compress::Bool=false)
    prop = Ref(CUmemAllocationProp(ntuple(_ -> UInt8(0), Val(32))))
    GC.@preserve prop begin
        prop_ptr = Base.unsafe_convert(Ptr{CUmemAllocationProp}, prop)
        prop_ptr.type = CU_MEM_ALLOCATION_TYPE_PINNED
        prop_ptr.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE
        prop_ptr.location = make_mem_location(CU_MEM_LOCATION_TYPE_DEVICE, deviceid(dev))
        comp_flag = compress ? Cuchar(CU_MEM_ALLOCATION_COMP_GENERIC) :
                               Cuchar(CU_MEM_ALLOCATION_COMP_NONE)
        flags_ptr = prop_ptr.allocFlags
        flags_ptr.compressionType = comp_flag
    end
    return prop[]
end

function _vmm_set_access(va_ptr::CUdeviceptr, mapped_size::Int, dev::CuDevice)
    location = make_mem_location(CU_MEM_LOCATION_TYPE_DEVICE, deviceid(dev))
    access_desc = Ref(CUmemAccessDesc(location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE))
    cuMemSetAccess(va_ptr, Csize_t(mapped_size), access_desc, Csize_t(1))
    return
end

function _vmm_set_access(mem::VMMDeviceMemory, dev::CuDevice)
    va = reinterpret(CUdeviceptr, mem.ptr)
    (va == 0 || mem.mapped_size <= 0) && return
    _vmm_set_access(va, mem.mapped_size, dev)
    return
end

"""
    vmm_allocation_granularity(dev::CuDevice=device(); compress::Bool=false,
                               option::CUmemAllocationGranularity_flags=CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) -> Int

Query the CUDA VMM physical allocation granularity (typically `2 MiB`) for `dev`.
"""
function vmm_allocation_granularity(dev::CuDevice=device(); compress::Bool=false,
                                    option::CUmemAllocationGranularity_flags=CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
    prop = Ref(_vmm_alloc_prop(dev; compress))
    gran = Ref{Csize_t}(0)
    res = unchecked_cuMemGetAllocationGranularity(gran, prop, option)
    if res != SUCCESS && compress
        prop_none = Ref(_vmm_alloc_prop(dev; compress=false))
        cuMemGetAllocationGranularity(gran, prop_none, option)
    elseif res != SUCCESS
        throw_api_error(res)
    end
    return Int(gran[])
end

"""
    alloc_vmm(bytesize::Integer; dev::CuDevice=device(), compress::Bool=true, fallback::Bool=true) -> VMMDeviceMemory

Allocate `bytesize` bytes of device memory using CUDA VMM (`cuMemCreate`,
`cuMemAddressReserve`, `cuMemMap`, `cuMemSetAccess`), requesting hardware lossless
Compute Data Compression (`CU_MEM_ALLOCATION_COMP_GENERIC`) when `compress=true` and
supported by the device. Verifies actual granted compression via
`cuMemGetAllocationPropertiesFromHandle`. If `compress=true` is unsupported or compbit
resources are exhausted and `fallback=true`, falls back to `CU_MEM_ALLOCATION_COMP_NONE`,
with a warning.
"""
function alloc_vmm(bytesize::Integer; dev::CuDevice=device(),
                   compress::Bool=true, fallback::Bool=true)
    bytesize == 0 && return VMMDeviceMemory()
    bytesize > 0 || throw(ArgumentError("bytesize must be non-negative, got $bytesize"))

    ctx = context()
    want_compress = compress && supports_generic_compression(dev)
    if compress && !want_compress && !fallback
        throw(ArgumentError("Device $(name(dev)) does not support CU_MEM_ALLOCATION_COMP_GENERIC"))
    end

    gran = vmm_allocation_granularity(dev; compress=want_compress)
    mapped_size = cld(Int(bytesize), gran) * gran

    handle_ref = Ref{CUmemGenericAllocationHandle}(0)
    prop_ref = Ref(_vmm_alloc_prop(dev; compress=want_compress))
    res = unchecked_cuMemCreate(handle_ref, Csize_t(mapped_size), prop_ref, 0)
    if res != SUCCESS && want_compress && fallback
        # Fallback cleanly if hardware compression pool (compbits) is exhausted or unavailable
        want_compress = false
        gran = vmm_allocation_granularity(dev; compress=false)
        mapped_size = cld(Int(bytesize), gran) * gran
        prop_ref = Ref(_vmm_alloc_prop(dev; compress=false))
        res = unchecked_cuMemCreate(handle_ref, Csize_t(mapped_size), prop_ref, 0)
    end
    res == SUCCESS || throw_api_error(res)
    handle = handle_ref[]

    # Verify granted allocation properties from the driver (mandatory per CUDA VMM spec)
    out_prop_ref = Ref(CUmemAllocationProp(ntuple(_ -> UInt8(0), Val(32))))
    granted_compressed = false
    va_ptr = CUdeviceptr(0)
    mapped = false
    try
        cuMemGetAllocationPropertiesFromHandle(out_prop_ref, handle)
        granted_compressed =
            out_prop_ref[].allocFlags.compressionType == Cuchar(CU_MEM_ALLOCATION_COMP_GENERIC)

        # Reserve granularity-aligned (typically 2 MiB) virtual address range
        va_ref = Ref{CUdeviceptr}(0)
        cuMemAddressReserve(va_ref, Csize_t(mapped_size), Csize_t(gran), CUdeviceptr(0), 0)
        va_ptr = va_ref[]

        # Map physical handle into reserved virtual address range
        cuMemMap(va_ptr, Csize_t(mapped_size), Csize_t(0), handle, 0)
        mapped = true

        # Enable device read/write access
        _vmm_set_access(va_ptr, mapped_size, dev)
    catch
        if mapped && va_ptr != 0
            unchecked_cuMemUnmap(va_ptr, Csize_t(mapped_size))
        end
        if va_ptr != 0
            unchecked_cuMemAddressFree(va_ptr, Csize_t(mapped_size))
        end
        if handle != 0
            unchecked_cuMemRelease(handle)
        end
        rethrow()
    end

    if compress && !granted_compressed
        reason = supports_generic_compression(dev) ?
            "the driver didn't grant it, possibly because resources for compression ran out" :
            "the device doesn't support it"
        @warn "Allocated memory on $(name(dev)) without the compression that was asked for: $reason" maxlog=1 _id=(:alloc_vmm, deviceid(dev), reason)
    end

    return VMMDeviceMemory(dev, ctx, reinterpret(CuPtr{Cvoid}, va_ptr), handle,
                           Int(bytesize), mapped_size, gran, compress, granted_compressed)
end

alloc(::Type{VMMDeviceMemory}, bytesize::Integer; dev::CuDevice=device(),
      compress::Bool=true, fallback::Bool=true) =
    alloc_vmm(bytesize; dev, compress, fallback)

function free(mem::VMMDeviceMemory)
    ptr = mem.ptr
    handle = mem.handle
    mapped_size = mem.mapped_size
    if ptr == CU_NULL && handle == 0
        return
    end
    # Clear fields first so repeated/finalizer calls are idempotent
    mem.ptr = CU_NULL
    mem.handle = CUmemGenericAllocationHandle(0)
    mem.mapped_size = 0
    mem.bytesize = 0

    relaxed_capture_mode() do
        va = reinterpret(CUdeviceptr, ptr)
        if va != 0 && mapped_size > 0
            cuMemUnmap(va, Csize_t(mapped_size))
        end
        if handle != 0
            cuMemRelease(handle)
        end
        if va != 0 && mapped_size > 0
            cuMemAddressFree(va, Csize_t(mapped_size))
        end
    end
    return
end


## host memory

@public HostMemory, register, unregister, MEMHOSTALLOC_PORTABLE, MEMHOSTALLOC_DEVICEMAP, MEMHOSTREGISTER_IOMEMORY, MEMHOSTREGISTER_PORTABLE, MEMHOSTREGISTER_DEVICEMAP, MEMHOSTREGISTER_IOMEMORY

"""
    HostMemory

Pinned memory residing on the CPU, possibly accessible on the GPU.
"""
struct HostMemory <: AbstractMemory
    ctx::CuContext
    ptr::Ptr{Cvoid}
    bytesize::Int

    # whether this memory was allocated from a memory pool
    pooled::Bool
end

HostMemory(ctx::CuContext, ptr::Ptr, bytesize::Integer) = HostMemory(ctx, ptr, bytesize, false)
HostMemory() = HostMemory(context(), C_NULL, 0)

Base.pointer(mem::HostMemory) = mem.ptr
Base.sizeof(mem::HostMemory) = mem.bytesize

Base.show(io::IO, mem::HostMemory) =
    @printf(io, "HostMemory(%s at %p)", Base.format_bytes(sizeof(mem)), Int(pointer(mem)))

Base.convert(::Type{Ptr{T}}, mem::HostMemory) where {T} =
    convert(Ptr{T}, pointer(mem))

function Base.convert(::Type{CuPtr{T}}, mem::HostMemory) where {T}
    pointer(mem) == C_NULL && return convert(CuPtr{T}, CU_NULL)
    # pool memory is accessed using the same address on the device
    mem.pooled && return reinterpret(CuPtr{T}, pointer(mem))
    ptr_ref = Ref{CuPtr{Cvoid}}()
    cuMemHostGetDevicePointer_v2(ptr_ref, pointer(mem), #=flags=# 0)
    convert(CuPtr{T}, ptr_ref[])
end


const MEMHOSTALLOC_PORTABLE = CU_MEMHOSTALLOC_PORTABLE
const MEMHOSTALLOC_DEVICEMAP = CU_MEMHOSTALLOC_DEVICEMAP
const MEMHOSTALLOC_WRITECOMBINED = CU_MEMHOSTALLOC_WRITECOMBINED

"""
    alloc(HostMemory, bytesize::Integer, [flags])

Allocate `bytesize` bytes of page-locked memory on the host. This memory is accessible from
the CPU, and makes it possible to perform faster memory copies to the GPU. Furthermore, if
`flags` is set to `MEMHOSTALLOC_DEVICEMAP` the memory is also accessible from the GPU. These
accesses are direct, and go through the PCI bus. If `flags` is set to
`MEMHOSTALLOC_PORTABLE`, the memory is considered mapped by all CUDA contexts, not just the
one that created the memory, which is useful if the memory needs to be accessed from
multiple devices. Multiple `flags` can be set at one time using a bytewise `OR`:

    flags = MEMHOSTALLOC_PORTABLE | MEMHOSTALLOC_DEVICEMAP

"""
function alloc(::Type{HostMemory}, bytesize::Integer, flags=0)
    bytesize == 0 && return HostMemory()

    ptr_ref = Ref{Ptr{Cvoid}}()
    cuMemHostAlloc(ptr_ref, bytesize, flags)

    return HostMemory(context(), ptr_ref[], bytesize)
end


const MEMHOSTREGISTER_PORTABLE = CU_MEMHOSTREGISTER_PORTABLE
const MEMHOSTREGISTER_DEVICEMAP = CU_MEMHOSTREGISTER_DEVICEMAP
const MEMHOSTREGISTER_IOMEMORY = CU_MEMHOSTREGISTER_IOMEMORY

"""
    register(HostMemory, ptr::Ptr, bytesize::Integer, [flags])

Page-lock the host memory pointed to by `ptr`. Subsequent transfers to and from devices will
be faster, and can be executed asynchronously. If the `MEMHOSTREGISTER_DEVICEMAP` flag is
specified, the buffer will also be accessible directly from the GPU. These accesses are
direct, and go through the PCI bus. If the `MEMHOSTREGISTER_PORTABLE` flag is specified, any
CUDA context can access the memory.
"""
function register(::Type{HostMemory}, ptr::Ptr, bytesize::Integer, flags=0)
    bytesize == 0 && throw(ArgumentError("Cannot register an empty range of memory."))

    cuMemHostRegister_v2(ptr, bytesize, flags)

    return HostMemory(context(), ptr, bytesize)
end

"""
    unregister(::HostMemory)

Unregisters a memory range that was registered with [`register`](@ref).
"""
function unregister(mem::HostMemory)
    cuMemHostUnregister(mem)
end


function free(mem::HostMemory)
    if pointer(mem) != CU_NULL
        cuMemFreeHost(mem)
    end
end


## unified memory

@public UnifiedMemory, prefetch, advise

"""
    UnifiedMemory

Unified memory that is accessible on both the CPU and GPU.
"""
struct UnifiedMemory <: AbstractMemory
    ctx::CuContext
    ptr::CuPtr{Cvoid}
    bytesize::Int

    # whether this memory was allocated from a memory pool
    pooled::Bool
end

UnifiedMemory(ctx::CuContext, ptr::CuPtr, bytesize::Integer) =
    UnifiedMemory(ctx, ptr, bytesize, false)
UnifiedMemory() = UnifiedMemory(context(), CU_NULL, 0)

Base.pointer(mem::UnifiedMemory) = mem.ptr
Base.sizeof(mem::UnifiedMemory) = mem.bytesize

Base.show(io::IO, mem::UnifiedMemory) =
    @printf(io, "UnifiedMemory(%s at %p)", Base.format_bytes(sizeof(mem)), Int(pointer(mem)))

Base.convert(::Type{Ptr{T}}, mem::UnifiedMemory) where {T} =
    convert(Ptr{T}, reinterpret(Ptr{Cvoid}, pointer(mem)))

Base.convert(::Type{CuPtr{T}}, mem::UnifiedMemory) where {T} =
    convert(CuPtr{T}, pointer(mem))

@enum_without_prefix visibility=:public CUmemAttach_flags CU_

"""
    alloc(UnifiedMemory, bytesize::Integer, [flags::CUmemAttach_flags])

Allocate `bytesize` bytes of unified memory. This memory is accessible from both the CPU and
GPU, with the CUDA driver automatically copying upon first access.
"""
function alloc(::Type{UnifiedMemory}, bytesize::Integer,
              flags::CUmemAttach_flags=MEM_ATTACH_GLOBAL)
    bytesize == 0 && return UnifiedMemory()

    ptr_ref = Ref{CuPtr{Cvoid}}()
    cuMemAllocManaged(ptr_ref, bytesize, flags)

    return UnifiedMemory(context(), ptr_ref[], bytesize)
end


function free(mem::UnifiedMemory)
    if pointer(mem) != CU_NULL
        cuMemFree_v2(mem)
    end
end


"""
    prefetch(::UnifiedMemory, [bytes::Integer]; [device::CuDevice], [stream::CuStream])

Prefetches memory to the specified destination device.
"""
function prefetch(mem::UnifiedMemory, bytes::Integer=sizeof(mem);
                  device::CuDevice=device(), stream::CuStream=stream())
    bytes > sizeof(mem) && throw(BoundsError(mem, bytes))
    capture_submission(() -> cuMemPrefetchAsync(mem, bytes, device, stream), stream)
end


@enum_without_prefix visibility=:public CUmem_advise CU_

"""
    advise(::UnifiedMemory, advice::CUDA.CUmem_advise, [bytes::Integer]; [device::CuDevice])

Advise about the usage of a given memory range.
"""
function advise(mem::UnifiedMemory, advice::CUmem_advise, bytes::Integer=sizeof(mem);
                device::CuDevice=device())
    bytes > sizeof(mem) && throw(BoundsError(mem, bytes))
    cuMemAdvise(mem, bytes, advice, device)
end


## array memory

@public ArrayMemory

"""
    ArrayMemory

Array memory residing on the GPU, possibly in a specially-formatted way.
"""
mutable struct ArrayMemory{T,N} <: AbstractMemory
    ctx::CuContext
    ptr::CuArrayPtr{T}
    dims::Dims{N}
end

Base.pointer(mem::ArrayMemory) = mem.ptr
Base.sizeof(mem::ArrayMemory) = error("Opaque array memory does not have a definite size")
Base.size(mem::ArrayMemory) = mem.dims
Base.length(mem::ArrayMemory) = prod(mem.dims)
Base.ndims(mem::ArrayMemory{<:Any,N}) where {N} = N

Base.show(io::IO, mem::ArrayMemory{T,1}) where {T} =
    @printf(io, "%g-element ArrayMemory{%s,%g}(%p)", length(mem), string(T), 1, Int(pointer(mem)))
Base.show(io::IO, mem::ArrayMemory{T}) where {T} =
    @printf(io, "%s ArrayMemory{%s,%g}(%p)", Base.inds2string(size(mem)), string(T), ndims(mem), Int(pointer(mem)))

# array memory is typed, so refuse arbitrary conversions
Base.convert(::Type{CuArrayPtr{T}}, mem::ArrayMemory{T}) where {T} =
    convert(CuArrayPtr{T}, pointer(mem))
# ... except for CuArrayPtr{Nothing}, which is used to call untyped API functions
Base.convert(::Type{CuArrayPtr{Nothing}}, mem::ArrayMemory)  =
    convert(CuArrayPtr{Nothing}, pointer(mem))

"""
    alloc(ArrayMemory, dims::Dims)

Allocate array memory with dimensions `dims`. The memory is accessible on the GPU, but
can only be used in conjunction with special intrinsics (e.g., texture intrinsics).
"""
function alloc(::Type{<:ArrayMemory{T}}, dims::Dims{N}) where {T,N}
    format = convert(CUarray_format, eltype(T))

    if N == 2
        width, height = dims
        depth = 0
        @assert 1 <= width "CUDA 2D array (texture) width must be >= 1"
        # @assert witdh <= CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH
        @assert 1 <= height "CUDA 2D array (texture) height must be >= 1"
        # @assert height <= CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT
    elseif N == 3
        width, height, depth = dims
        @assert 1 <= width "CUDA 3D array (texture) width must be >= 1"
        # @assert witdh <= CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH
        @assert 1 <= height "CUDA 3D array (texture) height must be >= 1"
        # @assert height <= CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT
        @assert 1 <= depth "CUDA 3D array (texture) depth must be >= 1"
        # @assert depth <= CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH
    elseif N == 1
        width = dims[1]
        height = depth = 0
        @assert 1 <= width "CUDA 1D array (texture) width must be >= 1"
        # @assert witdh <= CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH
    else
        "CUDA arrays (texture memory) can only have 1, 2 or 3 dimensions"
    end

    allocateArray_ref = Ref(CUDA_ARRAY3D_DESCRIPTOR(
        width, # Width::Csize_t
        height, # Height::Csize_t
        depth, # Depth::Csize_t
        format, # Format::CUarray_format
        UInt32(nchans(T)), # NumChannels::UInt32
        0))

    handle_ref = Ref{CUarray}()
    # destroying arrays is deferred until memory is reclaimed, so do so when running out
    res = retry_reclaim(isequal(ERROR_OUT_OF_MEMORY)) do
        unchecked_cuArray3DCreate_v2(handle_ref, allocateArray_ref)
    end
    res == SUCCESS || throw_api_error(res)
    ptr = reinterpret(CuArrayPtr{T}, handle_ref[])

    return ArrayMemory{T,N}(context(), ptr, dims)
end

function free(mem::ArrayMemory)
    cuArrayDestroy(mem)
end

function Base.convert(::Type{CUarray_format}, T::Type)
    if T === UInt8
        return CU_AD_FORMAT_UNSIGNED_INT8
    elseif T === UInt16
        return CU_AD_FORMAT_UNSIGNED_INT16
    elseif T === UInt32
        return CU_AD_FORMAT_UNSIGNED_INT32
    elseif T === Int8
        return CU_AD_FORMAT_SIGNED_INT8
    elseif T === Int16
        return CU_AD_FORMAT_SIGNED_INT16
    elseif T === Int32
        return CU_AD_FORMAT_SIGNED_INT32
    elseif T === Float16
        return CU_AD_FORMAT_HALF
    elseif T === Float32
        return CU_AD_FORMAT_FLOAT
    else
        throw(ArgumentError("CUDA does not support texture arrays for element type $T."))
    end
end

nchans(::Type{<:NTuple{C}}) where {C} = C
nchans(::Type) = 1



#
# operations on pointers
#

@public memset, unsafe_copyto!, unsafe_copy2d!, unsafe_copy3d!

## initialization

"""
    memset(mem::CuPtr, value::Union{UInt8,UInt16,UInt32}, len::Integer; [stream::CuStream])

Initialize device memory by copying `val` for `len` times.
"""
memset

for T in [UInt8, UInt16, UInt32]
    bits = 8*sizeof(T)
    fn = Symbol("cuMemsetD$(bits)Async")
    @eval function memset(ptr::CuPtr{$T}, value::$T, len::Integer; stream::CuStream=stream())
        capture_submission(stream) do
            $(getproperty(CUDACore, fn))(ptr, value, len, stream)
        end
        return
    end
end


## copy operations

# XXX: also provide low-level memcpy?

function Base.unsafe_copyto!(dst::Ptr{T}, src::CuPtr{T}, N::Integer;
                             stream::CuStream=stream(), async::Bool=false) where T
    nbytes = N*aligned_sizeof(T)
    nbytes == 0 && return dst
    capture_submission(stream) do
        if in_capture(stream)
            # a captured copy writes to the destination whenever the graph is launched, but
            # we can't keep host memory that's only known by its pointer alive until then
            throw(CaptureError("cannot copy to host memory while capturing a graph; use an array backed by `HostMemory` instead"))
        end
        # `src` may be pooled host memory, which some drivers don't accept as the source of
        # `cuMemcpyDtoHAsync`, so let the driver infer the direction
        cuMemcpyAsync(reinterpret(CuPtr{Cvoid}, dst), src, nbytes, stream)
    end
    async || synchronize(stream)
    return dst
end

function Base.unsafe_copyto!(dst::CuPtr{T}, src::Ptr{T}, N::Integer;
                             stream::CuStream=stream(), async::Bool=false) where T
    nbytes = N*aligned_sizeof(T)
    nbytes == 0 && return dst
    capture_submission(stream) do
        # a captured copy reads from the source whenever the graph is launched, but we can't
        # keep host memory that's only known by its pointer alive until then, so copy the
        # data to memory that the graph keeps alive
        staged = in_capture(stream) ? stage_host_memory(src, nbytes, stream) : src
        # (see `unsafe_copyto!(::Ptr, ::CuPtr)`)
        cuMemcpyAsync(dst, reinterpret(CuPtr{Cvoid}, staged), nbytes, stream)
    end
    async || synchronize(stream)
    return dst
end

function Base.unsafe_copyto!(dst::CuPtr{T}, src::CuPtr{T}, N::Integer;
                             stream::CuStream=stream(),
                             async::Bool=false) where T
    nbytes = N*aligned_sizeof(T)
    nbytes == 0 && return dst
    dst_dev = device(dst)
    src_dev = device(src)
    # (memory from a host pool reports the device of the pool's location, i.e. device 0)
    peer = dst_dev != src_dev &&
           memory_type(dst) == MEMORYTYPE_DEVICE && memory_type(src) == MEMORYTYPE_DEVICE
    capture_submission(stream) do
        if !peer
            # these pointers may refer to host memory (e.g., from `HostMemory` arrays), so
            # let the driver infer the direction. `cuMemcpyDtoDAsync` reads memory from a
            # host pool when the copy is enqueued, instead of in stream order.
            cuMemcpyAsync(dst, src, nbytes, stream)
        else
            cuMemcpyPeerAsync(dst, context(dst_dev),
                              src, context(src_dev),
                              nbytes, stream)
        end
    end
    async || synchronize(stream)
    return dst
end

function Base.unsafe_copyto!(dst::CuArrayPtr{T}, doffs::Integer, src::Ptr{T}, N::Integer;
                             stream::CuStream=stream(),
                             async::Bool=false) where T
    nbytes = N*aligned_sizeof(T)
    nbytes == 0 && return dst
    capture_submission(() -> cuMemcpyHtoAAsync_v2(dst, doffs, src, nbytes, stream), stream)
    async || synchronize(stream)
    return dst
end

function Base.unsafe_copyto!(dst::Ptr{T}, src::CuArrayPtr{T}, soffs::Integer, N::Integer;
                             stream::CuStream=stream(),
                             async::Bool=false) where T
    nbytes = N*aligned_sizeof(T)
    nbytes == 0 && return dst
    capture_submission(() -> cuMemcpyAtoHAsync_v2(dst, src, soffs, nbytes, stream), stream)
    async || synchronize(stream)
    return dst
end

# synchronous copies can't be part of a capture
function check_synchronous_copy()
    if current_capture_scope() !== nothing
        throw(CaptureError("cannot perform a synchronous copy while capturing a graph"))
    end
end

function Base.unsafe_copyto!(dst::CuArrayPtr{T}, doffs::Integer, src::CuPtr{T},
                             N::Integer) where {T}
    check_synchronous_copy()
    cuMemcpyDtoA_v2(dst, doffs, src, N*aligned_sizeof(T))
end

function Base.unsafe_copyto!(dst::CuPtr{T}, src::CuArrayPtr{T}, soffs::Integer,
                             N::Integer) where {T}
    check_synchronous_copy()
    cuMemcpyAtoD_v2(dst, src, soffs, N*aligned_sizeof(T))
end

Base.unsafe_copyto!(dst::CuArrayPtr, src, N::Integer; kwargs...) =
    Base.unsafe_copyto!(dst, 0, src, N; kwargs...)

Base.unsafe_copyto!(dst, src::CuArrayPtr, N::Integer; kwargs...) =
    Base.unsafe_copyto!(dst, src, 0, N; kwargs...)

"""
    unsafe_copy2d!(dst, dstTyp, src, srcTyp, width, height=1;
                   dstPos=(1,1), dstPitch=0,
                   srcPos=(1,1), srcPitch=0,
                   async=false, stream=nothing)

Perform a 2D memory copy between pointers `src` and `dst`, at respectively position `srcPos`
and `dstPos` (1-indexed). Pitch can be specified for both the source and destination;
consult the CUDA documentation for more details. This call is executed asynchronously if
`async` is set, otherwise `stream` is synchronized.
"""
function unsafe_copy2d!(dst::Union{Ptr{T},CuPtr{T},CuArrayPtr{T}}, dstTyp::Type{<:AbstractMemory},
                        src::Union{Ptr{T},CuPtr{T},CuArrayPtr{T}}, srcTyp::Type{<:AbstractMemory},
                        width::Integer, height::Integer=1;
                        dstPos::CuDim=(1,1), dstPitch::Integer=0,
                        srcPos::CuDim=(1,1), srcPitch::Integer=0,
                        async::Bool=false, stream::CuStream=CUDACore.stream()) where T
    srcPos = CuDim3(srcPos)
    @assert srcPos.z == 1
    dstPos = CuDim3(dstPos)
    @assert dstPos.z == 1

    srcMemoryType, srcHost, srcDevice, srcArray = if srcTyp == HostMemory
        CU_MEMORYTYPE_HOST,
        src::Ptr,
        0,
        0
    elseif srcTyp == DeviceMemory || srcTyp == VMMDeviceMemory
        CU_MEMORYTYPE_DEVICE,
        0,
        src::CuPtr,
        0
    elseif srcTyp == UnifiedMemory
        CU_MEMORYTYPE_UNIFIED,
        0,
        reinterpret(CuPtr{Cvoid}, src),
        0
    elseif srcTyp == ArrayMemory
        CU_MEMORYTYPE_ARRAY,
        0,
        0,
        src::CuArrayPtr
    end

    dstMemoryType, dstHost, dstDevice, dstArray = if dstTyp == HostMemory
        CU_MEMORYTYPE_HOST,
        dst::Ptr,
        0,
        0
    elseif dstTyp == DeviceMemory || dstTyp == VMMDeviceMemory
        CU_MEMORYTYPE_DEVICE,
        0,
        dst::CuPtr,
        0
    elseif dstTyp == UnifiedMemory
        CU_MEMORYTYPE_UNIFIED,
        0,
        reinterpret(CuPtr{Cvoid}, dst),
        0
    elseif dstTyp == ArrayMemory
        CU_MEMORYTYPE_ARRAY,
        0,
        0,
        dst::CuArrayPtr
    end

    params_ref = Ref(CUDA_MEMCPY2D(
        # source
        (srcPos.x-1)*aligned_sizeof(T), srcPos.y-1,
        srcMemoryType, srcHost, srcDevice, srcArray,
        srcPitch,
        # destination
        (dstPos.x-1)*aligned_sizeof(T), dstPos.y-1,
        dstMemoryType, dstHost, dstDevice, dstArray,
        dstPitch,
        # extent
        width*aligned_sizeof(T), height
    ))
    capture_submission(() -> cuMemcpy2DAsync_v2(params_ref, stream), stream)
    async || synchronize(stream)
    return dst
end

"""
    unsafe_copy3d!(dst, dstTyp, src, srcTyp, width, height=1, depth=1;
                   dstPos=(1,1,1), dstPitch=0, dstHeight=0,
                   srcPos=(1,1,1), srcPitch=0, srcHeight=0,
                   async=false, stream=nothing)

Perform a 3D memory copy between pointers `src` and `dst`, at respectively position `srcPos`
and `dstPos` (1-indexed). Both pitch and height can be specified for both the source and
destination; consult the CUDA documentation for more details. This call is executed
asynchronously if `async` is set, otherwise `stream` is synchronized.
"""
function unsafe_copy3d!(dst::Union{Ptr{T},CuPtr{T},CuArrayPtr{T}}, dstTyp::Type{<:AbstractMemory},
                        src::Union{Ptr{T},CuPtr{T},CuArrayPtr{T}}, srcTyp::Type{<:AbstractMemory},
                        width::Integer, height::Integer=1, depth::Integer=1;
                        dstPos::CuDim=(1,1,1), srcPos::CuDim=(1,1,1),
                        dstPitch::Integer=0, dstHeight::Integer=0,
                        srcPitch::Integer=0, srcHeight::Integer=0,
                        async::Bool=false, stream::CuStream=stream()) where T
    srcPos = CuDim3(srcPos)
    dstPos = CuDim3(dstPos)

    # Work around JuliaGPU/CUDA.jl#863. Checking which allocator produced the
    # pointer would cost more than applying the offset correction unconditionally.
    if v"11.2" <= driver_version() <= v"11.3"
        srcOffset = (srcPos.x-1)*aligned_sizeof(T) + srcPitch*((srcPos.y-1) + srcHeight*(srcPos.z-1))
        dstOffset = (dstPos.x-1)*aligned_sizeof(T) + dstPitch*((dstPos.y-1) + dstHeight*(dstPos.z-1))
    else
        srcOffset = 0
        dstOffset = 0
    end

    srcMemoryType, srcHost, srcDevice, srcArray = if srcTyp == HostMemory
        CU_MEMORYTYPE_HOST,
        src::Ptr + srcOffset,
        0,
        0
    elseif srcTyp == DeviceMemory || srcTyp == VMMDeviceMemory
        CU_MEMORYTYPE_DEVICE,
        0,
        src::CuPtr + srcOffset,
        0
    elseif srcTyp == UnifiedMemory
        CU_MEMORYTYPE_UNIFIED,
        0,
        reinterpret(CuPtr{Cvoid}, src) + srcOffset,
        0
    elseif srcTyp == ArrayMemory
        CU_MEMORYTYPE_ARRAY,
        0,
        0,
        src::CuArrayPtr
    end

    dstMemoryType, dstHost, dstDevice, dstArray = if dstTyp == HostMemory
        CU_MEMORYTYPE_HOST,
        dst::Ptr + dstOffset,
        0,
        0
    elseif dstTyp == DeviceMemory || dstTyp == VMMDeviceMemory
        CU_MEMORYTYPE_DEVICE,
        0,
        dst::CuPtr + dstOffset,
        0
    elseif dstTyp == UnifiedMemory
        CU_MEMORYTYPE_UNIFIED,
        0,
        reinterpret(CuPtr{Cvoid}, dst) + dstOffset,
        0
    elseif dstTyp == ArrayMemory
        CU_MEMORYTYPE_ARRAY,
        0,
        0,
        dst::CuArrayPtr
    end

    params_ref = Ref(CUDA_MEMCPY3D(
        # source
        srcOffset==0 ? (srcPos.x-1)*aligned_sizeof(T) : 0,
        srcOffset==0 ? srcPos.y-1             : 0,
        srcOffset==0 ? srcPos.z-1             : 0,
        0, # LOD
        srcMemoryType, srcHost, srcDevice, srcArray,
        C_NULL, # reserved
        srcPitch, srcHeight,
        # destination
        dstOffset==0 ? (dstPos.x-1)*aligned_sizeof(T) : 0,
        dstOffset==0 ? dstPos.y-1             : 0,
        dstOffset==0 ? dstPos.z-1             : 0,
        0, # LOD
        dstMemoryType, dstHost, dstDevice, dstArray,
        C_NULL, # reserved
        dstPitch, dstHeight,
        # extent
        width*aligned_sizeof(T), height, depth
    ))
    capture_submission(() -> cuMemcpy3DAsync_v2(params_ref, stream), stream)
    async || synchronize(stream)
    return dst
end



#
# auxiliary functionality
#

## pointer attributes

# whether memory was allocated from a memory pool
function from_pool(ptr::Union{Ptr,CuPtr})
    pool = Ref{Ptr{Cvoid}}(C_NULL)
    res = unchecked_cuPointerGetAttribute(pool, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                                          reinterpret(CuPtr{Cvoid}, ptr))
    return res == SUCCESS && pool[] != C_NULL
end

export attribute, attribute!, memory_type, is_managed
@public host_pointer, device_pointer, is_pinned

# TODO: iterable struct

"""
    attribute(X, ptr::Union{Ptr,CuPtr}, attr)

Returns attribute `attr` about pointer `ptr`. The type of the returned value depends on the
attribute, and as such must be passed as the `X` parameter.
"""
function attribute(X::Type, ptr::Union{Ptr{T},CuPtr{T}}, attr::CUpointer_attribute) where {T}
    ptr = reinterpret(CuPtr{T}, ptr)
    data_ref = Ref{X}()
    cuPointerGetAttribute(data_ref, attr, ptr)
    return data_ref[]
end

"""
    attribute!(ptr::Union{Ptr,CuPtr}, attr, val)

Sets attribute` attr` on a pointer `ptr` to `val`.
"""
function attribute!(ptr::Union{Ptr{T},CuPtr{T}}, attr::CUpointer_attribute, val) where {T}
    ptr = reinterpret(CuPtr{T}, ptr)
    cuPointerSetAttribute(Ref(val), attr, ptr)
    return
end

@enum_without_prefix visibility=:public CUpointer_attribute CU_

# some common attributes

"""
    context(ptr)

Identify the context memory was allocated in.
"""
context(ptr::Union{Ptr,CuPtr}) =
    unsafe_wrap(CuContext, attribute(CUcontext, ptr, POINTER_ATTRIBUTE_CONTEXT))

"""
    device(ptr)

Identify the device memory was allocated on.
"""
device(x::Union{Ptr,CuPtr}) =
    CuDevice(convert(Int, attribute(Cuint, x, POINTER_ATTRIBUTE_DEVICE_ORDINAL)))

@enum_without_prefix visibility=:public CUmemorytype CU_
memory_type(x) = CUmemorytype(attribute(Cuint, x, POINTER_ATTRIBUTE_MEMORY_TYPE))

is_managed(x) = convert(Bool, attribute(Cuint, x, POINTER_ATTRIBUTE_IS_MANAGED))

"""
    host_pointer(ptr::CuPtr)

Returns the host pointer value through which `ptr`` may be accessed by by the
host program.
"""
host_pointer(x::CuPtr{T}) where {T} =
    attribute(Ptr{T}, x, POINTER_ATTRIBUTE_HOST_POINTER)

"""
    device_pointer(ptr::Ptr)

Returns the device pointer value through which `ptr` may be accessed by kernels
running in the current context.
"""
device_pointer(x::Ptr{T}) where {T} =
    attribute(CuPtr{T}, x, POINTER_ATTRIBUTE_HOST_POINTER)

function is_pinned(ptr::Ptr)
    # unlike `cuPointerGetAttribute`, this doesn't fail for memory unknown to CUDA (which
    # takes a slow error path), but returns a null memory type instead
    attr = Ref(POINTER_ATTRIBUTE_MEMORY_TYPE)
    memory_type = Ref{Cuint}(0)
    GC.@preserve memory_type begin
        data = Ref(Base.unsafe_convert(Ptr{Cvoid}, memory_type))
        cuPointerGetAttributes(1, attr, data, reinterpret(CuPtr{Nothing}, ptr))
    end
    return memory_type[] == CU_MEMORYTYPE_HOST
end



#
# other
#

@public memory_info, free_memory, total_memory

## memory info

function memory_info()
    free_ref = Ref{Csize_t}()
    total_ref = Ref{Csize_t}()
    cuMemGetInfo_v2(free_ref, total_ref)
    return convert(Int, free_ref[]), convert(Int, total_ref[])
end

"""
    free_memory()

Returns the free amount of memory (in bytes), available for allocation by the CUDA context.
"""
free_memory() = Int(memory_info()[1])

"""
    total_memory()

Returns the total amount of memory (in bytes), available for allocation by the CUDA context.
"""
total_memory() = Int(memory_info()[2])
