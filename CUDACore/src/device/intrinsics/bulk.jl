# Asynchronous bulk copies between global and shared memory (`UBLKCP`), additions into global
# memory (`UBLKRED`), L2 prefetches (`UBLKPF`) and zero fills (`UMEMSETS`)
#
# These work on contiguous bytes and need no tensor map. Every thread that executes one of them
# issues it, so call them from one elected thread; see `elect_one_sync`.

export bulk_load!, bulk_store!, bulk_add!, bulk_zero!, bulk_prefetch_l2, bulk_transfer_bytes,
       create_l2_evict_last_policy, tma_wait_group, tma_add_3d!

"""
    bulk_transfer_bytes(T, n)

The size of a bulk transfer of `n` elements of type `T`, which is also the number of bytes to
expect on the barrier of a [`bulk_load!`](@ref). Throws an `ArgumentError` if it is not a
positive multiple of 16.
"""
function bulk_transfer_bytes(::Type{T}, n::Integer) where T
    bytes = n * sizeof(T)
    bytes > 0 && bytes % 16 == 0 ||
        throw(ArgumentError("Bulk transfers move a positive multiple of 16 bytes, got $n elements of $T ($bytes bytes)."))
    return Int32(bytes)
end

@device_function @inline function create_l2_evict_last_policy()::UInt64
    require_sm_80()
    return @asmcall("createpolicy.fractional.L2::evict_last.b64 \$0, 1.0;",
                    "=l", false, UInt64, Tuple{})
end

"""
    bulk_load!(dst, src, bytes, barrier[, policy])

Start to copy `bytes` bytes from global memory at `src` to shared memory at `dst`, and count
them on `barrier` (from [`mbarrier_init!`](@ref)) as they arrive. `dst`, `src` and `bytes` must
be multiples of 16. `policy` is an L2 cache policy.
"""
@device_function @inline function bulk_load!(dst::UInt32, src::LLVMPtr{<:Any, AS.Global}, bytes::Int32, barrier::UInt32)
    require_sm_90()
    @asmcall("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [\$0], [\$1], \$2, [\$3];",
             "r,l,r,r,~{memory}", true, Cvoid, Tuple{UInt32, UInt64, Int32, UInt32},
             dst, reinterpret(UInt64, src), bytes, barrier)
    return nothing
end

@device_function @inline function bulk_load!(dst::UInt32, src::LLVMPtr{<:Any, AS.Global}, bytes::Int32, barrier::UInt32,
                                             policy::UInt64)
    require_sm_90()
    @asmcall("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [\$0], [\$1], \$2, [\$3], \$4;",
             "r,l,r,r,l,~{memory}", true, Cvoid, Tuple{UInt32, UInt64, Int32, UInt32, UInt64},
             dst, reinterpret(UInt64, src), bytes, barrier, policy)
    return nothing
end

"""
    bulk_store!(dst, src, bytes)

Start to copy `bytes` bytes from shared memory at `src` to global memory at `dst`. All three must
be multiples of 16. The shared memory can be written again after `tma_commit_group()` and
`tma_wait_group_read(Val(0))`, and the global memory read after `tma_wait_group(Val(0))`.
"""
@device_function @inline function bulk_store!(dst::LLVMPtr{<:Any, AS.Global}, src::UInt32, bytes::Int32)
    require_sm_90()
    @asmcall("cp.async.bulk.global.shared::cta.bulk_group [\$0], [\$1], \$2;",
             "l,r,r,~{memory}", true, Cvoid, Tuple{UInt64, UInt32, Int32},
             reinterpret(UInt64, dst), src, bytes)
    return nothing
end

"""
    bulk_add!(dst, src, bytes)

Start to add the elements of shared memory at `src` to those of global memory at `dst`, where they
are summed without a load to the core. The rules for sizes, alignment and completion are those of
[`bulk_store!`](@ref). Each sum is rounded once, to nearest, like `+`. The result is that of
`dst[i] += src[i]` if no element is updated twice at the same time.
"""
@device_function @inline @generated function bulk_add!(dst::LLVMPtr{T, AS.Global}, src::UInt32, bytes::Int32) where T
    type = T === Float32 ? "f32" : T === Float64 ? "f64" : T === Float16 ? "noftz.f16" :
           T === UInt32  ? "u32" : T === Int32   ? "s32" : T === UInt64  ? "u64"       :
           return :(throw(ArgumentError("Bulk additions do not support this element type")))
    asm = "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.$type [\$0], [\$1], \$2;"
    quote
        require_sm_90()
        @asmcall($asm, "l,r,r,~{memory}", true, Cvoid, Tuple{UInt64, UInt32, Int32},
                 reinterpret(UInt64, dst), src, bytes)
        return nothing
    end
end

"""
    bulk_zero!(dst, bytes)

Set `bytes` bytes of global memory at `dst` to zero. Both must be multiples of 8.
"""
@device_function @inline function bulk_zero!(dst::LLVMPtr{<:Any, AS.Global}, bytes::Int64)
    require_sm_100()
    @asmcall("st.bulk [\$0], \$1, 0;", "l,l,~{memory}", true, Cvoid, Tuple{UInt64, Int64},
             reinterpret(UInt64, dst), bytes)
    return nothing
end

"""
    bulk_prefetch_l2(src, bytes[, policy])

Start to fetch `bytes` bytes of global memory at `src` into the L2 cache. One thread fetches the
data for all; unlike a prefetch by every thread, this takes one instruction.
"""
@device_function @inline function bulk_prefetch_l2(src::LLVMPtr{<:Any, AS.Global}, bytes::Int32)
    require_sm_90()
    @asmcall("cp.async.bulk.prefetch.L2.global [\$0], \$1;", "l,r", true, Cvoid, Tuple{UInt64, Int32},
             reinterpret(UInt64, src), bytes)
    return nothing
end

@device_function @inline function bulk_prefetch_l2(src::LLVMPtr{<:Any, AS.Global}, bytes::Int32, policy::UInt64)
    require_sm_90()
    @asmcall("cp.async.bulk.prefetch.L2.global.L2::cache_hint [\$0], \$1, \$2;", "l,r,l", true, Cvoid,
             Tuple{UInt64, Int32, UInt64}, reinterpret(UInt64, src), bytes, policy)
    return nothing
end

# Wait until at most `N` committed groups of bulk operations have not finished
@device_function @inline @generated function tma_wait_group(::Val{N}) where N
    asm = "cp.async.bulk.wait_group $(Int(N));"
    quote
        require_sm_90()
        @asmcall($asm, "~{memory}", true, Cvoid, Tuple{})
        return nothing
    end
end

"""
    tma_add_3d!(tensormap, src, x, y, z)

Like [`bulk_add!`](@ref) for the box of a 3D tensor map with its first element at the 0-based
position `(x, y, z)`. The element type is that of the tensor map.
"""
@device_function @inline function tma_add_3d!(tensormap::UInt64, src::UInt32, x::Int32, y::Int32, z::Int32)
    require_sm_90()
    @asmcall("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [\$0, {\$1, \$2, \$3}], [\$4];",
             "l,r,r,r,r,~{memory}", true, Cvoid, Tuple{UInt64, Int32, Int32, Int32, UInt32},
             tensormap, x, y, z, src)
    return nothing
end
