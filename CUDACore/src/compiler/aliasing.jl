# launch-time alias information for kernel arguments
#
# At launch, the converted arguments of a kernel tell exactly which memory every device
# array in them covers. Arrays that cover disjoint memory get different alias classes,
# which GPUCompiler turns into scoped `noalias` metadata on the accesses the kernel makes
# through them. The classes are encoded in an `alias_key` that is part of the compiler
# params, so kernels are compiled once for every aliasing pattern they are launched with.
#
# Key encoding (5 mutually disjoint representations):
#   - `UInt64(0)`: no aliasing information (all leaves in one class, or < 2 leaves)
#   - 2 <= L <= 16 (`MAX_ALIAS_LEAVES`): 4-bit class ids in `UInt64` (low nibble `0x0`), or an
#     `AliasPartition` if some of the arrays are the same one (see `with_same_pointers`)
#   - 17 <= L <= 256 (`MAX_DISJOINT_LEAVES`): `ALL_DISJOINT_KEY` (`typemax(UInt64)`,
#     low nibble `0xf`) when pairwise disjoint, or zero-alloc `AliasPartition`
#     (`NTuple{32, UInt64}`, 1 byte per leaf, 1-based class id `1..255`) when partially
#     aliased (Wave 4J sound duplicate-pointer partitioning raised to 256 leaves)
#   - L > 256 (when `MAX_DISJOINT_LEAVES_LIMIT[] > MAX_DISJOINT_LEAVES`): dynamic
#     side-table fallback keyed by `LARGE_ALIAS_KEY_TAG` (low nibble `0x1`) or
#     `ALL_DISJOINT_KEY` when pairwise disjoint.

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

"""
    CUDACore.ARGUMENT_STREAMING_STORES

Whether kernels on `sm_80+` emit streaming write-only stores (`STG.E.NA desc[UR4]`) on
proven write-only, 32B-aligned-pitch array arguments.
"""
const ARGUMENT_STREAMING_STORES = Ref(false)

"""
    CUDACore.ARGUMENT_L2_256B_LOADS

Whether kernels on `sm_90+` emit `ld.global[.nc].L2::256B` (`LDG.E.LTC256B`) on proven
read-only, unit-stride (`tid.x`) array loads.
"""
const ARGUMENT_L2_256B_LOADS = Ref(false)

"""
    CUDACore.ARGUMENT_BOUNDS

Whether to specialize kernels on the magnitude of the integers and array offsets in their
arguments (see `ArgumentBounds`), so that most of these are computed in 32 bits. Listing `F56`
in the environment variable `AEOLUS_INFRA_DISABLE` when Julia starts turns it off.
"""
const ARGUMENT_BOUNDS = Ref(true)

# Alignment check for streaming stores: base pointer AND leading row pitch must be 32B-aligned
# (prevents unaligned H=5 sector-eviction regressions such as Nx+2H = 138/778/1034).
@inline function alias_streaming_aligned(a::CuDeviceArray{T,N}) where {T,N}
    (UInt(a.ptr) & UInt(31)) == 0 || return false
    N == 1 && return true
    row_bytes = size(a, 1) * aligned_sizeof(T)
    return (row_bytes & 31) == 0
end
@inline alias_streaming_aligned(a::ConstDeviceArray) = alias_streaming_aligned(a.a)
@inline alias_streaming_aligned(::Any) = false

"""
    CUDACore.ARGUMENT_SAME_POINTERS

Whether to specialize kernels on which of the arrays in their arguments are the same one, so that they load and compute
with it only once. Off, since few kernels compute with the same array in several places. Listing `F128` in the environment
variable `AEOLUS_INFRA_ENABLE` when Julia starts turns it on.
"""
const ARGUMENT_SAME_POINTERS = Ref(false)

# byte offset of the global-memory pointer in a leaf device-array type `T`, or `nothing`
# if `T` is not a leaf. custom device-array types can extend this together with
# `alias_extent` to participate in argument alias specialization.
@inline alias_pointer_offset(::Type) = nothing
@inline alias_pointer_offset(::Type{<:CuDeviceArray{<:Any,<:Any,AS.Global}}) = 0
@inline alias_pointer_offset(::Type{ConstDeviceArray{T,N,AS.Global,A}}) where {T,N,A} = alias_pointer_offset(A)

# whether loads from a leaf device-array type (or any leaf nested inside a wrapper type)
# may be marked `!invariant.load` (`ld.global.nc`) when the kernel does not write to its
# alias class.
@inline alias_invariant(::Type) = false
@inline alias_invariant(::Type{<:Const{<:Any,<:Any,AS.Global}}) = true
@inline alias_invariant(::Type{<:ConstDeviceArray{<:Any,<:Any,AS.Global}}) = true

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
# also define `alias_extent(a) -> Union{Tuple{UInt,UInt},Nothing}`. an array that doesn't know
# its extent (`nothing`) may overlap every other one, so the launch gets no alias information.
@inline function alias_extent(a::CuDeviceArray{T}) where {T}
    start = UInt(a.ptr)
    nbytes = Base.isbitsunion(T) ? a.maxsize + a.len : a.len * aligned_sizeof(T)
    return start, start + UInt(nbytes)
end
@inline alias_extent(a::ConstDeviceArray) = alias_extent(a.a)

const MAX_ALIAS_LEAVES = 16
const MAX_DISJOINT_LEAVES = 8 * ALIAS_PARTITION_WORDS
const MAX_DISJOINT_LEAVES_LIMIT = Ref(MAX_DISJOINT_LEAVES)

# sentinel key indicating that every leaf is in its own disjoint class. cannot collide with
# any `alias_partition` key because leaf 1 always gets class 0 (low nibble `0x0`).
const ALL_DISJOINT_KEY = typemax(UInt64)

# dynamic partition side-table fallback for kernels exceeding `MAX_DISJOINT_LEAVES` (256)
# when `MAX_DISJOINT_LEAVES_LIMIT[] > MAX_DISJOINT_LEAVES`. Keys carry low nibble `0x1`,
# strictly disjoint from `0x0` (L <= 16 packed keys) and `0xf` (`ALL_DISJOINT_KEY`).
const LARGE_ALIAS_KEY_TAG = UInt64(0x1)
const LARGE_ALIAS_PARTITIONS = Dict{UInt64, Vector{Int}}()
const LARGE_ALIAS_LOCK = ReentrantLock()

struct _AliasScratch
    starts::Vector{UInt}
    stops::Vector{UInt}
    labels::Vector{Int}
    seen::Vector{Int}
    classes::Vector{Int}
    flags::Vector{Bool}
end
_AliasScratch() = _AliasScratch(UInt[], UInt[], Int[], Int[], Int[], Bool[])

@inline function _alias_scratch()
    return get!(_AliasScratch, task_local_storage(), :CUDACore_alias_scratch)::_AliasScratch
end

@inline function alias_class(p::AliasPartition, j::Int)
    w = ((j - 1) >> 3) + 1
    shift = ((j - 1) & 7) << 3
    return Int((p.words[w] >> shift) & 0xff)
end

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

@inline function _bitset256_mask(L::Int)
    if L <= 128
        return typemax(UInt128) >> (128 - L), UInt128(0)
    else
        return typemax(UInt128), typemax(UInt128) >> (256 - L)
    end
end

# partition `MAX_ALIAS_LEAVES < L <= MAX_DISJOINT_LEAVES` (up to 256) arrays into
# transitive overlap equivalence classes numbered by first appearance, packed one byte
# per leaf in `AliasPartition` with zero heap allocations.
@noinline function alias_partition_large(starts::NTuple{L,UInt}, stops::NTuple{L,UInt}) where {L}
    un_lo, un_hi = _bitset256_mask(L)
    words = ntuple(_ -> UInt64(0), Val(ALIAS_PARTITION_WORDS))
    nclasses = 0
    @inbounds for seed in 1:L
        if seed <= 128
            b_lo = UInt128(1) << (seed - 1)
            (un_lo & b_lo) == 0 && continue
            un_lo &= ~b_lo
            b_hi = UInt128(0)
        else
            b_hi = UInt128(1) << (seed - 129)
            (un_hi & b_hi) == 0 && continue
            un_hi &= ~b_hi
            b_lo = UInt128(0)
        end
        nclasses += 1
        c = UInt64(nclasses)
        # no leaf `< seed` can overlap `seed` (any such leaf would have absorbed `seed`)
        su, eu = starts[seed], stops[seed]
        overlap = false
        if su < eu && (un_lo != 0 || un_hi != 0)
            for v in seed+1:L
                sv, ev = starts[v], stops[v]
                overlap |= (sv < ev) & (su < ev) & (sv < eu)
            end
        end
        if !overlap
            if nclasses <= 255
                w = ((seed - 1) >> 3) + 1
                shift = ((seed - 1) & 7) << 3
                words = Base.setindex(words, words[w] | (c << shift), w)
            end
            continue
        end
        fr_lo, fr_hi = b_lo, b_hi
        cp_lo, cp_hi = b_lo, b_hi
        while fr_lo != 0 || fr_hi != 0
            if fr_lo != 0
                u = trailing_zeros(fr_lo) + 1
                fr_lo &= fr_lo - UInt128(1)
            else
                u = trailing_zeros(fr_hi) + 129
                fr_hi &= fr_hi - UInt128(1)
            end
            su, eu = starts[u], stops[u]
            su < eu || continue
            sc_lo = un_lo
            while sc_lo != 0
                v = trailing_zeros(sc_lo) + 1
                bit_v = sc_lo & -sc_lo
                sc_lo &= sc_lo - UInt128(1)
                sv, ev = starts[v], stops[v]
                if (sv < ev) & (su < ev) & (sv < eu)
                    un_lo &= ~bit_v
                    fr_lo |= bit_v
                    cp_lo |= bit_v
                end
            end
            sc_hi = un_hi
            while sc_hi != 0
                v = trailing_zeros(sc_hi) + 129
                bit_v = sc_hi & -sc_hi
                sc_hi &= sc_hi - UInt128(1)
                sv, ev = starts[v], stops[v]
                if (sv < ev) & (su < ev) & (sv < eu)
                    un_hi &= ~bit_v
                    fr_hi |= bit_v
                    cp_hi |= bit_v
                end
            end
        end
        while cp_lo != 0
            idx = trailing_zeros(cp_lo)
            cp_lo &= cp_lo - UInt128(1)
            w = (idx >> 3) + 1
            shift = (idx & 7) << 3
            words = Base.setindex(words, words[w] | (c << shift), w)
        end
        while cp_hi != 0
            idx = trailing_zeros(cp_hi) + 128
            cp_hi &= cp_hi - UInt128(1)
            w = (idx >> 3) + 1
            shift = (idx & 7) << 3
            words = Base.setindex(words, words[w] | (c << shift), w)
        end
    end
    nclasses < 2 && return UInt64(0)
    nclasses == L && return ALL_DISJOINT_KEY
    return AliasPartition(words)
end

# Allocation-free extent walker for kernels exceeding `MAX_DISJOINT_LEAVES` (256)
# when `MAX_DISJOINT_LEAVES_LIMIT[] > MAX_DISJOINT_LEAVES`.
@inline function _push_alias_extents!(starts::Vector{UInt}, stops::Vector{UInt}, x::T, limit::Int) where {T}
    if alias_pointer_offset(T) !== nothing
        length(starts) >= limit && return false
        extent = alias_extent(x)
        extent === nothing && return false
        s, e = extent
        push!(starts, s)
        push!(stops, e)
        return true
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0
        return _push_field_alias_extents!(starts, stops, x, limit)
    else
        return true
    end
end

@inline @generated function _push_field_alias_extents!(starts::Vector{UInt}, stops::Vector{UInt}, x::T, limit::Int) where {T}
    n = fieldcount(T)
    n == 0 && return :true
    stmts = Expr[]
    for i in 1:n
        ft = fieldtype(T, i)
        ft isa DataType && isconcretetype(ft) || continue
        push!(stmts, :(_push_alias_extents!(starts, stops, getfield(x, $i), limit) || return false))
    end
    isempty(stmts) && return :true
    quote
        $(stmts...)
        return true
    end
end

function _large_alias_key(starts::Vector{UInt}, stops::Vector{UInt}, scratch::_AliasScratch)
    L = length(starts)
    L < 2 && return UInt64(0)
    disjoint = true
    @inbounds for i in 1:L-1
        si, ei = starts[i], stops[i]
        si < ei || continue
        for j in i+1:L
            sj, ej = starts[j], stops[j]
            if (sj < ej) & (si < ej) & (sj < ei)
                disjoint = false
                break
            end
        end
        disjoint || break
    end
    disjoint && return ALL_DISJOINT_KEY

    labels = scratch.labels
    seen = scratch.seen
    classes = scratch.classes
    resize!(labels, L)
    resize!(seen, L)
    resize!(classes, L)
    @inbounds for i in 1:L
        labels[i] = i
        seen[i] = 0
    end
    @inbounds for i in 1:L-1
        si, ei = starts[i], stops[i]
        si < ei || continue
        for j in i+1:L
            sj, ej = starts[j], stops[j]
            (sj < ej && si < ej && sj < ei) || continue
            li, lj = labels[i], labels[j]
            li == lj && continue
            for k in 1:L
                if labels[k] == lj
                    labels[k] = li
                end
            end
        end
    end
    nclasses = 0
    @inbounds for i in 1:L
        l = labels[i]
        c = seen[l]
        if c == 0
            nclasses += 1
            seen[l] = nclasses
            c = nclasses
        end
        classes[i] = c
    end
    nclasses >= 2 || return UInt64(0)
    # An array that begins where the first one of its class does has the negative number of the class (see `with_same_pointers`)
    if ARGUMENT_SAME_POINTERS[]
        @inbounds for i in 1:L
            first = findfirst(==(labels[i]), labels)
            first < i && starts[first] == starts[i] && (classes[i] = -classes[i])
        end
    end

    h = hash(L, UInt(0x9e3779b97f4a7c15))
    @inbounds for i in 1:L
        h = hash(classes[i], h)
    end
    key = (UInt64(h) << 4) | LARGE_ALIAS_KEY_TAG
    Base.@lock LARGE_ALIAS_LOCK begin
        existing = get(LARGE_ALIAS_PARTITIONS, key, nothing)
        if existing === nothing
            LARGE_ALIAS_PARTITIONS[key] = copy(classes)
        elseif existing != classes
            while true
                key = ((key >> 4) + UInt64(1)) << 4 | LARGE_ALIAS_KEY_TAG
                ex2 = get(LARGE_ALIAS_PARTITIONS, key, nothing)
                if ex2 === nothing
                    LARGE_ALIAS_PARTITIONS[key] = copy(classes)
                    break
                elseif ex2 == classes
                    break
                end
            end
        end
    end
    return key
end

function _lookup_large_partition(key::UInt64)
    Base.@lock LARGE_ALIAS_LOCK begin
        classes = get(LARGE_ALIAS_PARTITIONS, key, nothing)
        return classes === nothing ? nothing : abs.(classes)
    end
end

# whether each array is the same one as the first of its class, for a key of more than 256 arrays
_same_in_large_partition(key::UInt64) = Base.@lock LARGE_ALIAS_LOCK LARGE_ALIAS_PARTITIONS[key] .< 0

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
        extent = alias_extent(x)
        extent === nothing && return nothing
        s, e = extent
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
    alias_key(f, args::Tuple) -> AliasKey

The aliasing pattern of the device arrays in converted kernel arguments: for up to
`MAX_ALIAS_LEAVES` (16) arrays, the class of each array packed in 4 bits in argument field
order; for `MAX_ALIAS_LEAVES < L <= MAX_DISJOINT_LEAVES` (256) arrays, `ALL_DISJOINT_KEY`
when pairwise disjoint or an `AliasPartition` encoding the equivalence classes of
overlapping arrays; for `> MAX_DISJOINT_LEAVES` arrays when `MAX_DISJOINT_LEAVES_LIMIT[]`
is raised, a `LARGE_ALIAS_KEY_TAG` (`0x1`) side-table key or `ALL_DISJOINT_KEY`; or
`UInt64(0)` for no information.
"""
function alias_key(f::F, args::Tuple) where {F}
    ARGUMENT_ALIASING[] || return UInt64(0)
    limit = MAX_DISJOINT_LEAVES_LIMIT[]
    ext = _cat_extents(_alias_extents(f), _field_alias_extents(args))
    if ext !== nothing
        starts, stops = ext
        L = length(starts)
        L > limit && return UInt64(0)
        if 2 <= L <= MAX_ALIAS_LEAVES
            return with_same_pointers(alias_partition(starts, stops), starts)
        elseif MAX_ALIAS_LEAVES < L <= MAX_DISJOINT_LEAVES
            all_disjoint(starts, stops) && return ALL_DISJOINT_KEY
            return with_same_pointers(alias_partition_large(starts, stops), starts)
        else
            return UInt64(0)
        end
    end
    limit > MAX_DISJOINT_LEAVES || return UInt64(0)
    scratch = _alias_scratch()
    empty!(scratch.starts)
    empty!(scratch.stops)
    (_push_alias_extents!(scratch.starts, scratch.stops, f, limit) &&
     _push_field_alias_extents!(scratch.starts, scratch.stops, args, limit)) || return UInt64(0)
    return _large_alias_key(scratch.starts, scratch.stops, scratch)
end

# `key` with a bit for every array that begins where the first one of its class does. An array without a class or
# elements has a class of its own. The key is compared at every launch, so a kernel only runs with arrays that are the same.
@inline function with_same_pointers(key::AliasKey, starts::NTuple{L,UInt}) where {L}
    (ARGUMENT_SAME_POINTERS[] && key !== UInt64(0) && key !== ALL_DISJOINT_KEY) || return key
    words = ntuple(_ -> UInt64(0), Val(ALIAS_PARTITION_WORDS))
    same = ntuple(_ -> UInt64(0), Val(ALIAS_PARTITION_WORDS ÷ 8))
    found = false
    @inbounds for j in 1:L
        c = _leaf_class(key, j)
        w = ((j - 1) >> 3) + 1
        words = Base.setindex(words, words[w] | (UInt64(c) << (((j - 1) & 7) << 3)), w)
        i = 1
        while _leaf_class(key, i) != c
            i += 1
        end
        if i < j && starts[i] == starts[j]
            w = ((j - 1) >> 6) + 1
            same = Base.setindex(same, same[w] | (UInt64(1) << ((j - 1) & 63)), w)
            found = true
        end
    end
    return found ? AliasPartition(words, same) : key
end

@inline _leaf_class(key::AliasPartition, j::Int) = alias_class(key, j)
@inline _leaf_class(key::UInt64, j::Int) = Int((key >> (4 * (j - 1))) & 0xf) + 1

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

"""
    pointer_displacement(x) -> Int

How many bytes a kernel moves the pointers of its arrays by, at most, because of its converted
argument `x`, in order to access other memory than these arrays cover (see `alias_extent`).
Extend this for arguments that make a kernel do so, e.g. with the distance to other copies of
the arrays: kernels are compiled to compute offsets with as few bits as the arrays need.

By default this is the sum over the fields of `x`, so that such an argument also counts inside
of tuples and other arguments.
"""
@inline function pointer_displacement(x::T) where {T}
    if isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0
        return _combine_fields(pointer_displacement, x)
    else
        return 0
    end
end

# the largest distance in bytes between the pointer a device array holds and either end of the
# memory it covers, for all arrays in the converted kernel arguments
@inline function _pointer_distance(x::T) where {T}
    if alias_pointer_offset(T) !== nothing
        extent = alias_extent(x)
        extent === nothing && return UNKNOWN_DISTANCE
        start, stop = extent
        ref = Ref(x)
        ptr = GC.@preserve ref unsafe_load(Ptr{UInt}(Base.unsafe_convert(Ptr{T}, ref)) +
                                           alias_pointer_offset(T))
        return max(abs((ptr - start) % Int), abs((stop - ptr) % Int))
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0
        return _combine_fields(_pointer_distance, x)
    else
        return 0
    end
end

# the largest magnitude of all `Int64`s in the converted kernel arguments
@inline function _integer_magnitude(x::T) where {T}
    if x isa Int64
        return x == typemin(Int64) ? typemax(Int64) : abs(x)
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0
        return _combine_fields(_integer_magnitude, x)
    else
        return 0
    end
end

@inline @generated function _combine_fields(f, x::T) where {T}
    n = fieldcount(T)
    # only the fields that `_alias_leaves` and `_integer_leaves` look at
    fields = filter(i -> isconcretetype(fieldtype(T, i)), 1:n)
    combine = f === typeof(pointer_displacement) ? :+ : :max
    if n > 1 && length(fields) == n && allequal(fieldtype(T, i) for i in 1:n)
        return quote
            largest = f(getfield(x, 1))
            for i in 2:$n
                largest = $combine(largest, f(getfield(x, i)))
            end
            return largest
        end
    end
    return foldl((a, i) -> :($combine($a, f(getfield(x, $i)))), fields; init=0)
end

const MIN_ARGUMENT_REACH = 0x1f    # signed 32-bit byte offsets
const MAX_ARGUMENT_REACH = 0x23    # signed 32-bit multiples of 16 bytes
const UNKNOWN_DISTANCE = 1 << 60

"""
    argument_bounds(f, args::Tuple) -> ArgumentBounds

The strongest bounds that hold for a converted callable and its converted arguments.
"""
@inline function argument_bounds(f::F, args::Tuple) where {F}
    ARGUMENT_BOUNDS[] || return ArgumentBounds()
    distance = max(_pointer_distance(f), _combine_fields(_pointer_distance, args)) +
               pointer_displacement(f) + _combine_fields(pointer_displacement, args)
    bits = 64 - leading_zeros(distance + 1 << 24)
    reach = bits > MAX_ARGUMENT_REACH ? 0x00 : max(bits % UInt8, MIN_ARGUMENT_REACH)
    magnitude = max(_integer_magnitude(f), _combine_fields(_integer_magnitude, args))
    return ArgumentBounds(reach, magnitude <= 1 << 30)
end

# the bounds to compile a kernel for when its arguments aren't known yet
default_argument_bounds() =
    ARGUMENT_BOUNDS[] ? ArgumentBounds(MIN_ARGUMENT_REACH, true) : ArgumentBounds()

# the bounds that a kernel needs, instead of the ones it was `compiled` for, to be launched with
# arguments of which `actual` ones hold. what it wasn't compiled to assume stays that way.
@inline function weaken(compiled::ArgumentBounds, actual::ArgumentBounds)
    reach = compiled.reach == 0 || actual.reach == 0 ? 0x00 : max(compiled.reach, actual.reach)
    return ArgumentBounds(reach, compiled.small_integers & actual.small_integers)
end

function GPUCompiler.kernel_argument_reach(@nospecialize(job::CUDAKernelJob))
    reach = job.config.params.argument_bounds.reach
    reach == 0 && return nothing
    leaves = Base.invoke_in_world(job.world, _alias_leaves, job.source.specTypes)
    return [(arg, offset, Int(reach)) for (arg, offset, _) in leaves]
end

function GPUCompiler.kernel_argument_small_integers(@nospecialize(job::CUDAKernelJob))
    job.config.params.argument_bounds.small_integers || return nothing
    leaves = Tuple{Int,Int}[]
    for (arg, T) in enumerate(job.source.specTypes.parameters)
        _integer_leaves!(leaves, T, arg, 0)
    end
    return leaves
end

# where the `Int64`s are that `_integer_magnitude` looks at
function _integer_leaves!(leaves, @nospecialize(T), arg::Int, offset::Int)
    T isa DataType && isconcretetype(T) || return leaves
    if T === Int64
        push!(leaves, (arg, offset))
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr)
        for i in 1:fieldcount(T)
            _integer_leaves!(leaves, fieldtype(T, i), arg, offset + Int(fieldoffset(T, i)))
        end
    end
    return leaves
end

# canonical `alias_key` when all `L` leaves are pairwise disjoint
@inline function disjoint_alias_key(L::Int)
    limit = MAX_DISJOINT_LEAVES_LIMIT[]
    L > limit && return UInt64(0)
    if 2 <= L <= MAX_ALIAS_LEAVES
        return 0xfedcba9876543210 & (typemax(UInt64) >> (4 * (MAX_ALIAS_LEAVES - L)))
    elseif MAX_ALIAS_LEAVES < L <= limit
        return ALL_DISJOINT_KEY
    else
        return UInt64(0)
    end
end

"""
    default_alias_key(::Type{F}, ::Type{TT}) -> UInt64

Return the all-disjoint `alias_key` for a converted callable of type `F` and converted
argument types `TT`, or `UInt64(0)` when argument aliasing is disabled or the leaf count
is outside `2:MAX_DISJOINT_LEAVES_LIMIT[]`.
"""
@inline function default_alias_key(::Type{F}, ::Type{TT}) where {F,TT<:Tuple}
    ARGUMENT_ALIASING[] || return UInt64(0)
    L = _alias_leaf_count(F) + _field_alias_leaf_count(TT)
    return disjoint_alias_key(L)
end

function GPUCompiler.kernel_argument_alias_classes(@nospecialize(job::CUDAKernelJob))
    key = job.config.params.alias_key
    key === UInt64(0) && return nothing
    # `compile` runs in `initialization_world`, so invoke `_alias_leaves` in `job.world`
    # to see `alias_pointer_offset` methods defined by downstream packages.
    leaves = Base.invoke_in_world(job.world, _alias_leaves, job.source.specTypes)
    if key === ALL_DISJOINT_KEY
        return [(arg, offset, j) for (j, (arg, offset, _)) in enumerate(leaves)]
    elseif key isa AliasPartition
        return [(arg, offset, alias_class(key, j))
                for (j, (arg, offset, _)) in enumerate(leaves)]
    elseif (key & UInt64(0xf)) == LARGE_ALIAS_KEY_TAG
        classes = _lookup_large_partition(key)
        classes === nothing && return nothing
        length(classes) == length(leaves) || return nothing
        return [(arg, offset, classes[j]) for (j, (arg, offset, _)) in enumerate(leaves)]
    end
    return [(arg, offset, Int((key >> (4 * (j - 1))) & 0xf) + 1)
            for (j, (arg, offset, _)) in enumerate(leaves)]
end

function GPUCompiler.kernel_argument_same_pointers(@nospecialize(job::CUDAKernelJob))
    key = job.config.params.alias_key
    is_same = if key isa AliasPartition && any(!iszero, key.same)
        j -> (key.same[((j - 1) >> 6) + 1] >> ((j - 1) & 63)) & 1 == 1
    elseif key isa UInt64 && key !== ALL_DISJOINT_KEY && (key & UInt64(0xf)) == LARGE_ALIAS_KEY_TAG
        same = _same_in_large_partition(key)
        any(same) || return nothing
        j -> same[j]
    else
        return nothing
    end
    first_of_class = Dict{Int,Tuple{Int,Int}}()
    found = NTuple{4,Int}[]
    for (j, (arg, offset, class)) in enumerate(GPUCompiler.kernel_argument_alias_classes(job))
        first = get!(first_of_class, class, (arg, offset))
        is_same(j) && push!(found, (arg, offset, first...))
    end
    return found
end

function GPUCompiler.kernel_argument_invariant_loads(@nospecialize(job::CUDAKernelJob))
    job.config.params.alias_invariant && return true
    key = job.config.params.alias_key
    key === UInt64(0) && return false
    leaves = Base.invoke_in_world(job.world, _alias_leaves, job.source.specTypes)
    any(last, leaves) || return false
    if key === ALL_DISJOINT_KEY
        return Int[j for (j, (_, _, inv)) in enumerate(leaves) if inv]
    end
    # only mark a class invariant when every leaf in the class opted in
    if !(key isa AliasPartition) && (key & UInt64(0xf)) == LARGE_ALIAS_KEY_TAG
        part = _lookup_large_partition(key)
        part === nothing && return false
        length(part) == length(leaves) || return false
        class_inv = Dict{Int,Bool}()
        for (j, (_, _, inv)) in enumerate(leaves)
            c = part[j]
            class_inv[c] = get(class_inv, c, true) & inv
        end
        classes = Int[c for (c, inv) in class_inv if inv]
        return isempty(classes) ? false : sort!(classes)
    end
    class_inv = Dict{Int,Bool}()
    for (j, (_, _, inv)) in enumerate(leaves)
        c = key isa AliasPartition ? alias_class(key, j) : Int((key >> (4 * (j - 1))) & 0xf) + 1
        class_inv[c] = get(class_inv, c, true) & inv
    end
    classes = Int[c for (c, inv) in class_inv if inv]
    return isempty(classes) ? false : sort!(classes)
end

function _kernel_argument_streaming_stores(@nospecialize(job::CUDAKernelJob))
    mask = job.config.params.alias_streaming_mask
    mask == 0 && return false
    if mask == typemax(UInt64)
        # All classes certified aligned (including >64-leaf kernels up to 256+ leaves)
        spec = GPUCompiler.kernel_argument_alias_classes(job)
        spec === nothing && return true
        return sort!(unique(Int[c for (_, _, c) in spec]))
    end
    classes = Int[]
    for bit in 0:63
        ((mask >> bit) & UInt64(1)) != 0 && push!(classes, bit + 1)
    end
    return classes
end

_kernel_argument_l2_256b_loads(@nospecialize(job::CUDAKernelJob)) =
    job.config.params.alias_l2_256b

if isdefined(GPUCompiler, :kernel_argument_streaming_stores)
    GPUCompiler.kernel_argument_streaming_stores(@nospecialize(job::CUDAKernelJob)) =
        _kernel_argument_streaming_stores(job)
end
if isdefined(GPUCompiler, :kernel_argument_l2_256b_loads)
    GPUCompiler.kernel_argument_l2_256b_loads(@nospecialize(job::CUDAKernelJob)) =
        _kernel_argument_l2_256b_loads(job)
end

@inline function _push_aligned_flags!(flags::Vector{Bool}, x::T) where {T}
    if alias_pointer_offset(T) !== nothing
        push!(flags, alias_streaming_aligned(x))
    elseif isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0
        _push_field_aligned_flags!(flags, x)
    end
    return flags
end

@inline @generated function _push_field_aligned_flags!(flags::Vector{Bool}, x::T) where {T}
    n = fieldcount(T)
    n == 0 && return :flags
    stmts = Expr[]
    for i in 1:n
        ft = fieldtype(T, i)
        ft isa DataType && isconcretetype(ft) || continue
        push!(stmts, :(_push_aligned_flags!(flags, getfield(x, $i))))
    end
    isempty(stmts) && return :flags
    quote
        $(stmts...)
        return flags
    end
end

"""
    streaming_aligned_mask(f, args::Tuple, key::AliasKey) -> UInt64

Compute the bitmask of alias classes (bit `c-1` = class `c`) whose EVERY leaf array
argument satisfies 32-byte base-pointer and leading-row-pitch alignment (`alias_streaming_aligned`).
Supports `<=16` packed keys, `ALL_DISJOINT_KEY` (up to 256+ leaves; returns `typemax(UInt64)`
when `L > 64` and all leaves are aligned), `AliasPartition` (up to 256 leaves), and
`LARGE_ALIAS_KEY_TAG` (`0x1`) fallback partitions.
"""
function streaming_aligned_mask(f::F, args::Tuple, key::AliasKey) where {F}
    key === UInt64(0) && return UInt64(0)
    scratch = _alias_scratch()
    flags = scratch.flags
    empty!(flags)
    _push_aligned_flags!(flags, f)
    _push_field_aligned_flags!(flags, args)
    L = length(flags)
    L == 0 && return UInt64(0)
    if key === ALL_DISJOINT_KEY
        if L > 64
            return all(flags) ? typemax(UInt64) : UInt64(0)
        end
        mask = UInt64(0)
        @inbounds for j in 1:L
            flags[j] && (mask |= UInt64(1) << (j - 1))
        end
        return mask
    elseif key isa AliasPartition
        max_c = 0
        @inbounds for j in 1:L
            c = alias_class(key, j)
            c > 0 || return UInt64(0)
            c > max_c && (max_c = c)
        end
        if max_c > 64
            return all(flags) ? typemax(UInt64) : UInt64(0)
        end
        present = UInt64(0)
        all_ok = typemax(UInt64)
        @inbounds for j in 1:L
            bit = UInt64(1) << (alias_class(key, j) - 1)
            present |= bit
            flags[j] || (all_ok &= ~bit)
        end
        return present & all_ok
    elseif (key & UInt64(0xf)) == LARGE_ALIAS_KEY_TAG
        part = _lookup_large_partition(key)
        part === nothing && return UInt64(0)
        length(part) == L || return UInt64(0)
        max_c = maximum(part)
        if max_c > 64
            return all(flags) ? typemax(UInt64) : UInt64(0)
        end
        present = UInt64(0)
        all_ok = typemax(UInt64)
        @inbounds for j in 1:L
            bit = UInt64(1) << (part[j] - 1)
            present |= bit
            flags[j] || (all_ok &= ~bit)
        end
        return present & all_ok
    end
    present = UInt64(0)
    all_ok = typemax(UInt64)
    @inbounds for j in 1:L
        c = Int((key >> (4 * (j - 1))) & 0xf)
        bit = UInt64(1) << c
        present |= bit
        flags[j] || (all_ok &= ~bit)
    end
    return present & all_ok
end
