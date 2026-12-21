# launch-time alias information for kernel arguments
#
# At launch, the converted arguments of a kernel tell exactly which memory every device
# array in them covers. Arrays that cover disjoint memory get different alias classes,
# which GPUCompiler turns into scoped `noalias` metadata on the accesses the kernel makes
# through them. The classes are encoded in an `alias_key` that is part of the compiler
# params, so kernels are compiled once for every aliasing pattern they are launched with.

"""
    CUDACore.ARGUMENT_ALIASING

Whether to specialize kernels on which of their array arguments alias each other.
"""
const ARGUMENT_ALIASING = Ref(true)

"""
    CUDACore.ARGUMENT_INVARIANT_LOADS

Whether kernels that are specialized on argument aliasing load arrays they don't write to
through the non-coherent cache (`ld.global.nc`).
"""
const ARGUMENT_INVARIANT_LOADS = Ref(false)

# byte offset of the global-memory pointer in a leaf device-array type `T`, or `nothing`
# if `T` is not a leaf. custom device-array types can extend this together with
# `alias_extent` to participate in argument alias specialization.
@inline alias_pointer_offset(::Type) = nothing
@inline alias_pointer_offset(::Type{<:CuDeviceArray{<:Any,<:Any,AS.Global}}) = 0

# whether loads from a leaf device-array type (or any leaf nested inside a wrapper type)
# may be marked `!invariant.load` (`ld.global.nc`) when the kernel does not write to its
# alias class.
@inline alias_invariant(::Type) = false
@inline alias_invariant(::Type{<:Const{<:Any,<:Any,AS.Global}}) = true

# the device arrays in the global address space that are reachable through the fields of
# an argument of type `T`: their argument index, pointer byte offset, and invariant flag.
function _alias_leaves!(leaves, @nospecialize(T), arg::Int, offset::Int, invariant::Bool)
    T isa DataType && isconcretetype(T) || return leaves
    inv = invariant || alias_invariant(T)
    ptr_offset = alias_pointer_offset(T)
    if ptr_offset !== nothing
        push!(leaves, (arg, offset + Int(ptr_offset), inv))
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr)
        for i in 1:fieldcount(T)
            _alias_leaves!(leaves, fieldtype(T, i), arg,
                           offset + Int(fieldoffset(T, i)), inv)
        end
    end
    return leaves
end

function _alias_leaves(@nospecialize(sig))
    leaves = Tuple{Int,Int,Bool}[]
    for (i, T) in enumerate(sig.parameters)
        _alias_leaves!(leaves, T, i, 0, false)
    end
    return leaves
end

# the bytes `[start, stop)` a device array covers, including the selector bytes of
# isbits-union arrays. custom device-array types extending `alias_pointer_offset` must
# also define `alias_extent(a) -> Tuple{UInt,UInt}`.
@inline function alias_extent(a::CuDeviceArray{T}) where {T}
    start = UInt(a.ptr)
    nbytes = Base.isbitsunion(T) ? a.maxsize + a.len : a.len * aligned_sizeof(T)
    return start, start + UInt(nbytes)
end

const MAX_ALIAS_LEAVES = 16
const MAX_DISJOINT_LEAVES = 64

# sentinel key indicating that every leaf is in its own disjoint class. cannot collide with
# any `alias_partition` key because leaf 1 always gets class 0 (low nibble `0x0`).
const ALL_DISJOINT_KEY = typemax(UInt64)

# partition arrays into classes of overlapping ones, numbered by first appearance and
# packed in 4 bits per array. returns 0 when all arrays are in a single class.
@inline function alias_partition(starts::NTuple{L,UInt}, stops::NTuple{L,UInt}) where {L}
    labels = ntuple(identity, Val(L))
    for i in 1:L, j in i+1:L
        si, ei, sj, ej = starts[i], stops[i], starts[j], stops[j]
        (si < ei && sj < ej && si < ej && sj < ei) || continue
        li, lj = labels[i], labels[j]
        li == lj && continue
        labels = map(l -> l == lj ? li : l, labels)
    end
    key = UInt64(0)
    nclasses = 0
    seen = ntuple(_ -> 0, Val(L))    # label => class
    for i in 1:L
        l = labels[i]
        if seen[l] == 0
            nclasses += 1
            seen = Base.setindex(seen, nclasses, l)
        end
        key |= UInt64(seen[l] - 1) << (4 * (i - 1))
    end
    return nclasses >= 2 ? key : UInt64(0)
end

# check whether all `[start, stop)` extents are pairwise disjoint, ignoring empty extents
@inline function all_disjoint(starts::NTuple{L,UInt}, stops::NTuple{L,UInt}) where {L}
    @inbounds for i in 1:L-1
        si, ei = starts[i], stops[i]
        si < ei || continue
        overlap = false
        for j in i+1:L
            sj, ej = starts[j], stops[j]
            overlap |= (sj < ej) & (si < ej) & (sj < ei)
        end
        overlap && return false
    end
    return true
end

# collect `(starts, stops)` tuples of leaf extents across kernel arguments, or `nothing`
# once more than `MAX_DISJOINT_LEAVES` leaves are encountered. `alias_pointer_offset` is
# queried in normal (non-generator) code so downstream extensions work across world ages.
@inline _cat_tuples(a::NTuple{M,UInt}, b::NTuple{N,UInt}) where {M,N} =
    M == 0 ? b : N == 0 ? a : ntuple(i -> @inbounds(i <= M ? a[i] : b[i - M]), Val(M + N))

@inline function _cat_extents(a, b)
    (a === nothing || b === nothing) && return nothing
    sa, ea = a
    sb, eb = b
    length(sa) + length(sb) > MAX_DISJOINT_LEAVES && return nothing
    return _cat_tuples(sa, sb), _cat_tuples(ea, eb)
end

function _tree_cat_extents(syms)
    n = length(syms)
    n == 0 && return :((), ())
    n == 1 && return syms[1]
    mid = n ÷ 2
    return :(_cat_extents($(_tree_cat_extents(syms[1:mid])),
                          $(_tree_cat_extents(syms[mid+1:end]))))
end

@inline function _alias_extents(x::T) where {T}
    if alias_pointer_offset(T) !== nothing
        s, e = alias_extent(x)
        return (s,), (e,)
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0
        return _field_alias_extents(x)
    else
        return (), ()
    end
end

@inline @generated function _field_alias_extents(x::T) where {T}
    n = fieldcount(T)
    n == 0 && return :((), ())
    ft1 = fieldtype(T, 1)
    if n > 1 && ft1 isa DataType && isconcretetype(ft1) && all(i -> fieldtype(T, i) === ft1, 2:n)
        return quote
            first_ext = _alias_extents(getfield(x, 1))
            first_ext === nothing && return nothing
            k = length(first_ext[1])
            k == 0 && return (), ()
            $n * k > MAX_DISJOINT_LEAVES && return nothing
            _unrolled_field_alias_extents(x)
        end
    end
    return :(_unrolled_field_alias_extents(x))
end

@inline @generated function _unrolled_field_alias_extents(x::T) where {T}
    syms = Symbol[]
    assigns = Expr[]
    for i in 1:fieldcount(T)
        ft = fieldtype(T, i)
        ft isa DataType && isconcretetype(ft) || continue
        s = gensym(:ext)
        push!(syms, s)
        push!(assigns, :($s = _alias_extents(getfield(x, $i))))
    end
    isempty(syms) && return :((), ())
    quote
        $(assigns...)
        $(_tree_cat_extents(syms))
    end
end

# Allocation-free equivalent of `argument_types(args) === TT` (avoids constructing a runtime
# `Tuple` type when `TT` contains `Type{T}` parameters).
@inline @generated function matches_signature(args::A, ::Type{TT}) where {A<:Tuple,TT<:Tuple}
    (TT isa DataType && !Base.isvatuple(TT) && fieldcount(A) == fieldcount(TT)) || return false
    checks = Expr[]
    for i in 1:fieldcount(A)
        ti = fieldtype(TT, i)
        ai = fieldtype(A, i)
        if isconcretetype(ai) && !(ai === DataType || ai === UnionAll ||
                                   ai === Union || ai === Core.TypeofBottom)
            ai === ti || return false
        elseif ti isa DataType && ti.name === Type.body.name && !(ti.parameters[1] isa TypeVar)
            p = ti.parameters[1]
            if p isa UnionAll
                push!(checks, :(args[$i] isa UnionAll && args[$i] == $(QuoteNode(p))))
            else
                push!(checks, :(args[$i] === $(QuoteNode(p))))
            end
        else
            push!(checks, :(Core.Typeof(args[$i]) === $(QuoteNode(ti))))
        end
    end
    isempty(checks) && return true
    return foldr((a, b) -> Expr(:&&, a, b), checks)
end

"""
    alias_key(f, args::Tuple) -> UInt64

The aliasing pattern of the device arrays in converted kernel arguments: for up to
`MAX_ALIAS_LEAVES` arrays, the class of each array packed in 4 bits in argument field
order; for up to `MAX_DISJOINT_LEAVES` pairwise-disjoint arrays, `ALL_DISJOINT_KEY`; or
0 for no information.
"""
function alias_key(f::F, args::Tuple) where {F}
    ARGUMENT_ALIASING[] || return UInt64(0)
    ext = _cat_extents(_alias_extents(f), _field_alias_extents(args))
    ext === nothing && return UInt64(0)
    starts, stops = ext
    L = length(starts)
    if 2 <= L <= MAX_ALIAS_LEAVES
        return alias_partition(starts, stops)
    elseif MAX_ALIAS_LEAVES < L <= MAX_DISJOINT_LEAVES
        return all_disjoint(starts, stops) ? ALL_DISJOINT_KEY : UInt64(0)
    else
        return UInt64(0)
    end
end

# compile-time count of alias leaves in a type `T`, mirroring `_alias_extents` without
# querying `alias_pointer_offset` inside a `@generated` generator
@inline function _alias_leaf_count(::Type{T}) where {T}
    if !(T isa DataType) || !isconcretetype(T)
        return 0
    elseif alias_pointer_offset(T) !== nothing
        return 1
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0
        return _field_alias_leaf_count(T)
    else
        return 0
    end
end

@inline @generated function _field_alias_leaf_count(::Type{T}) where {T}
    (T isa DataType && !Base.isvatuple(T)) || return 0
    n = fieldcount(T)
    n == 0 && return 0
    ft1 = fieldtype(T, 1)
    if n > 1 && ft1 isa DataType && isconcretetype(ft1) && all(i -> fieldtype(T, i) === ft1, 2:n)
        return :($n * _alias_leaf_count($ft1))
    end
    terms = Expr[]
    for i in 1:n
        ft = fieldtype(T, i)
        ft isa DataType && isconcretetype(ft) || continue
        push!(terms, :(_alias_leaf_count($ft)))
    end
    isempty(terms) && return 0
    return foldl((a, b) -> :($a + $b), terms)
end

# canonical `alias_key` when all `L` leaves are pairwise disjoint
@inline function disjoint_alias_key(L::Int)
    if 2 <= L <= MAX_ALIAS_LEAVES
        return 0xfedcba9876543210 & (typemax(UInt64) >> (4 * (MAX_ALIAS_LEAVES - L)))
    elseif MAX_ALIAS_LEAVES < L <= MAX_DISJOINT_LEAVES
        return ALL_DISJOINT_KEY
    else
        return UInt64(0)
    end
end

"""
    default_alias_key(::Type{F}, ::Type{TT}) -> UInt64

Return the all-disjoint `alias_key` for a converted callable of type `F` and converted
argument types `TT`, or `UInt64(0)` when argument aliasing is disabled or the leaf count
is outside `2:MAX_DISJOINT_LEAVES`.
"""
@inline function default_alias_key(::Type{F}, ::Type{TT}) where {F,TT<:Tuple}
    ARGUMENT_ALIASING[] || return UInt64(0)
    L = _alias_leaf_count(F) + _field_alias_leaf_count(TT)
    return disjoint_alias_key(L)
end

function GPUCompiler.kernel_argument_alias_classes(@nospecialize(job::AnyCUDAJob))
    key = job.config.params.alias_key
    key == 0 && return nothing
    # `compile` runs in `initialization_world`, so invoke `_alias_leaves` in `job.world`
    # to see `alias_pointer_offset` methods defined by downstream packages.
    leaves = Base.invoke_in_world(job.world, _alias_leaves, job.source.specTypes)
    if key == ALL_DISJOINT_KEY
        return [(arg, offset, j) for (j, (arg, offset, _)) in enumerate(leaves)]
    end
    return [(arg, offset, Int((key >> (4 * (j - 1))) & 0xf) + 1)
            for (j, (arg, offset, _)) in enumerate(leaves)]
end

function GPUCompiler.kernel_argument_invariant_loads(@nospecialize(job::AnyCUDAJob))
    job.config.params.alias_invariant && return true
    key = job.config.params.alias_key
    key == 0 && return false
    leaves = Base.invoke_in_world(job.world, _alias_leaves, job.source.specTypes)
    any(last, leaves) || return false
    if key == ALL_DISJOINT_KEY
        return Int[j for (j, (_, _, inv)) in enumerate(leaves) if inv]
    end
    # only mark a class invariant when every leaf in the class opted in
    class_inv = Dict{Int,Bool}()
    for (j, (_, _, inv)) in enumerate(leaves)
        c = Int((key >> (4 * (j - 1))) & 0xf) + 1
        class_inv[c] = get(class_inv, c, true) & inv
    end
    classes = Int[c for (c, inv) in class_inv if inv]
    return isempty(classes) ? false : sort!(classes)
end
