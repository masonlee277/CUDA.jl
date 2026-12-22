# host-only alias extents for device arrays that don't know which memory they cover
#
# A device array that only stores a pointer keeps kernel signatures small, but `alias_key`
# needs its extent. Converting the host array returns the device array in a
# `HostAliasedArg`, which carries the extent up to the launch. `alias_key` reads it, and
# the carrier is replaced by the array it holds in the signature that is compiled and in
# the arguments that are passed.

"""
    CUDACore.HostAliasedArg(dev, start, stop, streaming_aligned, axes=nothing)

The device array `dev`, which covers the bytes `[start, stop)`. Return it from
`Adapt.adapt_structure(::KernelAdaptor, x)` for a device array type whose `alias_extent` is
`nothing`. Kernels are compiled for, and launched with, `dev` itself.

`streaming_aligned` is the array's `alias_streaming_aligned`. `axes` is for host code that is
given converted arguments, if `dev` doesn't know its own.
"""
struct HostAliasedArg{T,N,D<:AbstractArray{T,N},A<:Union{Nothing,NTuple{N,UnitRange{Int}}}} <: AbstractArray{T,N}
    dev::D
    start::UInt
    stop::UInt
    streaming_aligned::Bool
    axes::A
end
HostAliasedArg(dev, start, stop, streaming_aligned) =
    HostAliasedArg(dev, start, stop, streaming_aligned, nothing)

@inline alias_pointer_offset(::Type{<:HostAliasedArg{T,N,D}}) where {T,N,D} = alias_pointer_offset(D)
@inline alias_extent(a::HostAliasedArg) = (a.start, a.stop)
@inline alias_streaming_aligned(a::HostAliasedArg) = a.streaming_aligned

Base.axes(a::HostAliasedArg) = a.axes === nothing ? axes(a.dev) : a.axes
Base.size(a::HostAliasedArg) = map(length, axes(a))
Base.show(io::IO, a::HostAliasedArg) =
    print(io, "HostAliasedArg(", typeof(a.dev), ", ", repr(a.start), ":", repr(a.stop), ")")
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
