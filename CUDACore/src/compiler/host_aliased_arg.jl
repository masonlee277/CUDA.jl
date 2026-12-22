# host-only alias extents for device arrays that don't know which memory they cover
#
# A device array that only stores a pointer keeps kernel signatures small, but `alias_key`
# needs its extent. Converting the host array returns the device array in a
# `HostAliasedArg`, which carries the extent up to the launch. `alias_key` reads it, and
# the carrier is replaced by the array it holds in the signature that is compiled and in
# the arguments that are passed.

"""
    CUDACore.AliasExtent(start, stop, axes=nothing)

The bytes `[start, stop)` that a device array covers, and the `axes` of the array.
"""
struct AliasExtent{A}
    start::UInt
    stop::UInt
    axes::A
end
AliasExtent(start, stop) = AliasExtent(start, stop, nothing)

"""
    CUDACore.StaticAliasExtent{Offset,Bytes,Axes}()

The `Bytes` bytes that a device array covers, starting `Offset` bytes after its `pointer`, and
the `Axes` of the array. Use it if the type of the host array determines them.
"""
struct StaticAliasExtent{Offset,Bytes,Axes} end

"""
    CUDACore.HostAliasedArg(dev, extent)

The device array `dev`, which covers the memory described by the [`AliasExtent`](@ref) or
[`StaticAliasExtent`](@ref) `extent`. Return it from `Adapt.adapt_structure(::KernelAdaptor, x)`
for a device array type whose `alias_extent` is `nothing`. Kernels are compiled for, and
launched with, `dev` itself.

Prefer a `StaticAliasExtent`, which takes no memory. LLVM needs minutes to compile host
functions that copy arguments with hundreds of arrays if every array is several words long.

The axes in `extent` are for host code that is given converted arguments, if `dev` doesn't
know its own.
"""
struct HostAliasedArg{T,N,D<:AbstractArray{T,N},E<:Union{AliasExtent,StaticAliasExtent}} <: AbstractArray{T,N}
    dev::D
    extent::E
end

@inline alias_pointer_offset(::Type{<:HostAliasedArg{T,N,D}}) where {T,N,D} = alias_pointer_offset(D)
@inline alias_streaming_aligned(a::HostAliasedArg) = alias_streaming_aligned(a.dev)
@inline alias_extent(a::HostAliasedArg) = alias_extent(a.extent, a.dev)
@inline alias_extent(extent::AliasExtent, dev) = (extent.start, extent.stop)
@inline function alias_extent(::StaticAliasExtent{Offset,Bytes}, dev) where {Offset,Bytes}
    start = UInt(pointer(dev)) + Offset % UInt
    return start, start + Bytes % UInt
end

extent_axes(extent::AliasExtent) = extent.axes
extent_axes(::StaticAliasExtent{Offset,Bytes,Axes}) where {Offset,Bytes,Axes} = Axes

function Base.axes(a::HostAliasedArg)
    ax = extent_axes(a.extent)
    return ax === nothing ? axes(a.dev) : ax
end
Base.size(a::HostAliasedArg) = map(length, axes(a))

# The parent of `dev` covers the same memory. An array type that doesn't define its parent is its
# own, by default of Julia, which is only right if indices start at 1.
function Base.parent(a::HostAliasedArg)
    p = parent(a.dev)
    p === a.dev || return HostAliasedArg(p, AliasExtent(alias_extent(a)...))
    all(ax -> first(ax) == 1, axes(a)) ||
        throw(ArgumentError("$(typeof(a.dev)) doesn't define its parent, and the indices of this array don't start at 1"))
    return a
end

function Base.show(io::IO, a::HostAliasedArg)
    start, stop = alias_extent(a)
    print(io, "HostAliasedArg(", typeof(a.dev), ", ", repr(start), ":", repr(stop), ")")
end
Base.show(io::IO, ::MIME"text/plain", a::HostAliasedArg) = show(io, a)

# (only looks at type parameters, as adapted wrappers are parametric in the arrays they hold)
carries_extent(@nospecialize(T)) =
    T isa DataType && (T <: HostAliasedArg || any(carries_extent, T.parameters))

"""
    CUDACore.device_type(T)

The type that a kernel sees for a converted argument of type `T`: `T` with the device array
type `D` in place of every `HostAliasedArg{<:Any,<:Any,D}`.
"""
function device_type(@nospecialize(T))
    carries_extent(T) || return T
    T <: HostAliasedArg && return device_type(T.parameters[3])
    parameters = Any[device_type(p) for p in T.parameters]
    T <: Tuple && return Tuple{parameters...}
    D = T.name.wrapper{parameters...}
    all(i -> fieldtype(D, i) === device_type(fieldtype(T, i)), 1:fieldcount(T)) ||
        throw(ArgumentError("cannot replace the device arrays in a kernel argument of type $T"))
    return D
end

# rebuilds `x` without calling constructors, which may validate or convert the fields
function device_value_expr(@nospecialize(T), x)
    D = device_type(T)
    D === T && return x
    T <: HostAliasedArg && return device_value_expr(T.parameters[3], :(getfield($x, :dev)))
    fields = Any[device_value_expr(fieldtype(T, i), :(getfield($x, $i))) for i in 1:fieldcount(T)]
    return T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, D, fields...)
end

"""
    CUDACore.device_value(x)

The converted kernel argument `x` as the `device_type(typeof(x))` that is passed to a kernel.
"""
@inline @generated device_value(x::T) where {T} = device_value_expr(T, :x)
