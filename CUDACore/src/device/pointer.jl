# CUDA-specific operations on pointers with address spaces

## adrspace aliases

export AS

module AS

const Generic       = 0
const Global        = 1
const Shared        = 3
const Constant      = 4
const Local         = 5
const Tensor        = 6
const SharedCluster = 7

end

export shared_u32_ptr

@device_function @llvmgenerated builder function shared_u32_ptr(
    ptr::LLVMPtr{T, AS.Shared}
)::UInt32 where {T}
    # In NVPTX, addrspace(3) pointers are 32-bit CTA shared offsets (trunc of ptrtoint).
    p64 = ptrtoint!(builder, ptr, LLVM.Int64Type())
    trunc!(builder, p64, LLVM.Int32Type())
end


## ldg

const LDGTypes = (UInt8, UInt16, UInt32, UInt64, Int8, Int16, Int32, Int64,
                  Float32, Float64)

# a load from addrspace(1) carrying `!invariant.load` metadata, which the NVPTX back-end
# lowers to `ld.global.nc`. A single method covers both scalar and vector element types,
# since `convert(LLVMType, T)` maps `NTuple{N, VecElement{T}}` to `<N x T>`.
@device_function @llvmgenerated builder function _pointerref_ldg(ptr::LLVMPtr{T,AS.Global},
                                                                 i::Int,
                                                                 ::Val{align})::T where {T, align}
    eltyp = convert(LLVMType, T)
    if supports_typed_pointers(LLVM.context())
        ptr = bitcast!(builder, ptr, LLVM.PointerType(eltyp, AS.Global))
    end
    ld = load!(builder, eltyp, inbounds_gep!(builder, eltyp, ptr, [i]); align)
    ld.metadata[MD_tbaa] = tbaa_addrspace(AS.Global)
    ld.metadata[MD_invariant_load] = MDNode(Metadata[])
    ld
end

@device_function @inline pointerref_ldg(ptr::LLVMPtr{T,AS.Global}, i::Int,
                                        align::Val) where {T} =
    _pointerref_ldg(ptr, i - 1, align)

# interface

export unsafe_cached_load

# Like `unsafe_load`, the index is widened to `Int` before reaching the intrinsic so that
# an unsigned index is zero-extended in Julia, rather than sign-extended by `getelementptr`.
@inline unsafe_cached_load(p::LLVMPtr{<:Union{LDGTypes...},AS.Global}, i::Integer=1, align::Val=Val(1)) =
    pointerref_ldg(p, Int(i), align)
# other element types, e.g. `ComplexF32` or `NTuple{4,Float32}`. LLVM drops `!invariant.load`
# when it splits a load of such an aggregate into loads of its fields, or a vector load into
# loads of its elements, so `pointerref_ldg` wouldn't reliably result in `ld.global.nc`.
# like CUDA C's `__ldg` for vector types, use inline assembly for elements that can be
# loaded at once. that matters before Volta, where `ld.global.nc` uses a separate cache.
@inline function unsafe_cached_load(p::LLVMPtr{T,AS.Global}, i::Integer=1,
                                    ::Val{align}=Val(1)) where {T,align}
    if isbitstype(T) && sizeof(T) in (4, 8, 16) && align >= sizeof(T)
        q = p + (Int(i)-1) * aligned_sizeof(T)
        reinterpret_bits(T, ldg_bits(Val(sizeof(T)), UInt64(UInt(q))))
    elseif isbitstype(T) && sizeof(T) > 0
        pointerref_ldg(p, Int(i), Val(align))
    else
        unsafe_load(p, i, Val(align))
    end
end

# Mark all inline PTX `ld.global.nc` helpers `nounwind memory(read)` so
# `ArgumentAliasScopesPass` (`may_write`) never treats them as mutating argument memory.
@device_function ldg_bits(::Val{4}, addr::UInt64) = Base.llvmcall(("""
    define i32 @entry(i64 %0) #0 {
        %v = call i32 asm "ld.global.nc.b32 \$0, [\$1];", "=r,l"(i64 %0) #1
        ret i32 %v
    }
    attributes #0 = { alwaysinline nounwind }
    attributes #1 = { nounwind memory(read) }
""", "entry"), UInt32, Tuple{UInt64}, addr)

@device_function ldg_bits(::Val{8}, addr::UInt64) = Base.llvmcall(("""
    define i64 @entry(i64 %0) #0 {
        %v = call i64 asm "ld.global.nc.b64 \$0, [\$1];", "=l,l"(i64 %0) #1
        ret i64 %v
    }
    attributes #0 = { alwaysinline nounwind }
    attributes #1 = { nounwind memory(read) }
""", "entry"), UInt64, Tuple{UInt64}, addr)

@device_function ldg_bits(::Val{16}, addr::UInt64) = Base.llvmcall(("""
    define <2 x i64> @entry(i64 %0) #0 {
        %v = call { i64, i64 } asm "ld.global.nc.v2.b64 {\$0, \$1}, [\$2];", "=l,=l,l"(i64 %0) #1
        %a = extractvalue { i64, i64 } %v, 0
        %b = extractvalue { i64, i64 } %v, 1
        %r0 = insertelement <2 x i64> poison, i64 %a, i32 0
        %r = insertelement <2 x i64> %r0, i64 %b, i32 1
        ret <2 x i64> %r
    }
    attributes #0 = { alwaysinline nounwind }
    attributes #1 = { nounwind memory(read) }
""", "entry"), NTuple{2,VecElement{UInt64}}, Tuple{UInt64}, addr)

# NOTE: fall back to normal unsafe_load for unsupported types
unsafe_cached_load(p::LLVMPtr, i::Integer=1, align::Val=Val(1)) =
    unsafe_load(p, i, align)


## L2 cache eviction hints (sm_80+, PTX ISA 7.4+)

@public unsafe_load_evict_last, unsafe_cached_load_evict_last,
        unsafe_load_evict_first, unsafe_store_evict_first!

@device_function @inline has_l2_eviction_hints() =
    compute_capability() >= sv"8.0" && ptx_isa_version() >= sv"7.4"

# PTX ISA 7.4+ L2 eviction descriptors for sm_80+. Marking the inline asm `readnone nounwind`
# lets LLVM GVN/CSE and LICM merge repeated calls and hoist the descriptor out of loops.
@device_function l2_policy_evict_last() = Base.llvmcall(
    ("""define i64 @entry() #0 {
            %p = call i64 asm "createpolicy.fractional.L2::evict_last.b64 \$0, 1.0;", "=l"() #1
            ret i64 %p
        }
        attributes #0 = { alwaysinline readnone nounwind }
        attributes #1 = { readnone nounwind }""", "entry"),
    UInt64, Tuple{})

@device_function l2_policy_evict_first() = Base.llvmcall(
    ("""define i64 @entry() #0 {
            %p = call i64 asm "createpolicy.fractional.L2::evict_first.b64 \$0, 1.0;", "=l"() #1
            ret i64 %p
        }
        attributes #0 = { alwaysinline readnone nounwind }
        attributes #1 = { readnone nounwind }""", "entry"),
    UInt64, Tuple{})

@device_function ld_evict_bits(::Val{4}, addr::UInt64, policy::UInt64) = Base.llvmcall(
    ("""define i32 @entry(i64 %0, i64 %1) #0 {
            %v = call i32 asm sideeffect "ld.global.L2::cache_hint.b32 \$0, [\$1], \$2;", "=r,l,l"(i64 %0, i64 %1)
            ret i32 %v
        }
        attributes #0 = { alwaysinline readonly }""", "entry"),
    UInt32, Tuple{UInt64,UInt64}, addr, policy)

@device_function ld_evict_bits(::Val{8}, addr::UInt64, policy::UInt64) = Base.llvmcall(
    ("""define i64 @entry(i64 %0, i64 %1) #0 {
            %v = call i64 asm sideeffect "ld.global.L2::cache_hint.b64 \$0, [\$1], \$2;", "=l,l,l"(i64 %0, i64 %1)
            ret i64 %v
        }
        attributes #0 = { alwaysinline readonly }""", "entry"),
    UInt64, Tuple{UInt64,UInt64}, addr, policy)

@device_function ld_evict_bits(::Val{16}, addr::UInt64, policy::UInt64) = Base.llvmcall(
    ("""define <4 x i32> @entry(i64 %0, i64 %1) #0 {
            %v = call { i32, i32, i32, i32 } asm sideeffect "ld.global.L2::cache_hint.v4.b32 {\$0, \$1, \$2, \$3}, [\$4], \$5;", "=r,=r,=r,=r,l,l"(i64 %0, i64 %1)
            %a = extractvalue { i32, i32, i32, i32 } %v, 0
            %b = extractvalue { i32, i32, i32, i32 } %v, 1
            %c = extractvalue { i32, i32, i32, i32 } %v, 2
            %d = extractvalue { i32, i32, i32, i32 } %v, 3
            %r0 = insertelement <4 x i32> poison, i32 %a, i32 0
            %r1 = insertelement <4 x i32> %r0, i32 %b, i32 1
            %r2 = insertelement <4 x i32> %r1, i32 %c, i32 2
            %r = insertelement <4 x i32> %r2, i32 %d, i32 3
            ret <4 x i32> %r
        }
        attributes #0 = { alwaysinline readonly }""", "entry"),
    NTuple{4,VecElement{UInt32}}, Tuple{UInt64,UInt64}, addr, policy)

@device_function ldg_evict_bits(::Val{4}, addr::UInt64, policy::UInt64) = Base.llvmcall(
    """%v = call i32 asm "ld.global.nc.L2::cache_hint.b32 \$0, [\$1], \$2;", "=r,l,l"(i64 %0, i64 %1)
       ret i32 %v""", UInt32, Tuple{UInt64,UInt64}, addr, policy)

@device_function ldg_evict_bits(::Val{8}, addr::UInt64, policy::UInt64) = Base.llvmcall(
    """%v = call i64 asm "ld.global.nc.L2::cache_hint.b64 \$0, [\$1], \$2;", "=l,l,l"(i64 %0, i64 %1)
       ret i64 %v""", UInt64, Tuple{UInt64,UInt64}, addr, policy)

@device_function ldg_evict_bits(::Val{16}, addr::UInt64, policy::UInt64) = Base.llvmcall(
    """%v = call { i32, i32, i32, i32 } asm "ld.global.nc.L2::cache_hint.v4.b32 {\$0, \$1, \$2, \$3}, [\$4], \$5;", "=r,=r,=r,=r,l,l"(i64 %0, i64 %1)
       %a = extractvalue { i32, i32, i32, i32 } %v, 0
       %b = extractvalue { i32, i32, i32, i32 } %v, 1
       %c = extractvalue { i32, i32, i32, i32 } %v, 2
       %d = extractvalue { i32, i32, i32, i32 } %v, 3
       %r0 = insertelement <4 x i32> poison, i32 %a, i32 0
       %r1 = insertelement <4 x i32> %r0, i32 %b, i32 1
       %r2 = insertelement <4 x i32> %r1, i32 %c, i32 2
       %r = insertelement <4 x i32> %r2, i32 %d, i32 3
       ret <4 x i32> %r""", NTuple{4,VecElement{UInt32}}, Tuple{UInt64,UInt64}, addr, policy)

@device_function st_evict_bits!(::Val{4}, addr::UInt64, val::UInt32, policy::UInt64) = Base.llvmcall(
    """call void asm sideeffect "st.global.L2::cache_hint.b32 [\$0], \$1, \$2;", "l,r,l,~{memory}"(i64 %0, i32 %1, i64 %2)
       ret void""", Cvoid, Tuple{UInt64,UInt32,UInt64}, addr, val, policy)

@device_function st_evict_bits!(::Val{8}, addr::UInt64, val::UInt64, policy::UInt64) = Base.llvmcall(
    """call void asm sideeffect "st.global.L2::cache_hint.b64 [\$0], \$1, \$2;", "l,l,l,~{memory}"(i64 %0, i64 %1, i64 %2)
       ret void""", Cvoid, Tuple{UInt64,UInt64,UInt64}, addr, val, policy)

@device_function st_evict_bits!(::Val{16}, addr::UInt64, val::NTuple{4,VecElement{UInt32}}, policy::UInt64) = Base.llvmcall(
    """%v0 = extractelement <4 x i32> %1, i32 0
       %v1 = extractelement <4 x i32> %1, i32 1
       %v2 = extractelement <4 x i32> %1, i32 2
       %v3 = extractelement <4 x i32> %1, i32 3
       call void asm sideeffect "st.global.L2::cache_hint.v4.b32 [\$0], {\$1, \$2, \$3, \$4}, \$5;", "l,r,r,r,r,l,~{memory}"(i64 %0, i32 %v0, i32 %v1, i32 %v2, i32 %v3, i64 %2)
       ret void""", Cvoid, Tuple{UInt64,NTuple{4,VecElement{UInt32}},UInt64}, addr, val, policy)

@inline evict_bits_type(::Val{4}) = UInt32
@inline evict_bits_type(::Val{8}) = UInt64
@inline evict_bits_type(::Val{16}) = NTuple{4,VecElement{UInt32}}

@inline function unsafe_load_evict_last(p::LLVMPtr{T,AS.Global}, i::Integer=1,
                                        ::Val{align}=Val(1)) where {T,align}
    if has_l2_eviction_hints() && isbitstype(T) && sizeof(T) in (4, 8, 16) && align >= sizeof(T)
        q = p + (Int(i) - 1) * aligned_sizeof(T)
        return reinterpret_bits(T, ld_evict_bits(Val(sizeof(T)), UInt64(UInt(q)), l2_policy_evict_last()))
    end
    return unsafe_load(p, i, Val(align))
end
@inline unsafe_load_evict_last(p::LLVMPtr, i::Integer=1, align::Val=Val(1)) = unsafe_load(p, i, align)

@inline function unsafe_cached_load_evict_last(p::LLVMPtr{T,AS.Global}, i::Integer=1,
                                               ::Val{align}=Val(1)) where {T,align}
    if has_l2_eviction_hints() && isbitstype(T) && sizeof(T) in (4, 8, 16) && align >= sizeof(T)
        q = p + (Int(i) - 1) * aligned_sizeof(T)
        return reinterpret_bits(T, ldg_evict_bits(Val(sizeof(T)), UInt64(UInt(q)), l2_policy_evict_last()))
    end
    return unsafe_cached_load(p, i, Val(align))
end
@inline unsafe_cached_load_evict_last(p::LLVMPtr, i::Integer=1, align::Val=Val(1)) = unsafe_cached_load(p, i, align)

@inline function unsafe_load_evict_first(p::LLVMPtr{T,AS.Global}, i::Integer=1,
                                         ::Val{align}=Val(1)) where {T,align}
    if has_l2_eviction_hints() && isbitstype(T) && sizeof(T) in (4, 8, 16) && align >= sizeof(T)
        q = p + (Int(i) - 1) * aligned_sizeof(T)
        return reinterpret_bits(T, ld_evict_bits(Val(sizeof(T)), UInt64(UInt(q)), l2_policy_evict_first()))
    end
    return unsafe_load(p, i, Val(align))
end
@inline unsafe_load_evict_first(p::LLVMPtr, i::Integer=1, align::Val=Val(1)) = unsafe_load(p, i, align)

@inline function unsafe_store_evict_first!(p::LLVMPtr{T,AS.Global}, x, i::Integer=1,
                                           ::Val{align}=Val(1)) where {T,align}
    if has_l2_eviction_hints() && isbitstype(T) && sizeof(T) in (4, 8, 16) && align >= sizeof(T)
        v = convert(T, x)::T
        q = p + (Int(i) - 1) * aligned_sizeof(T)
        st_evict_bits!(Val(sizeof(T)), UInt64(UInt(q)), reinterpret_bits(evict_bits_type(Val(sizeof(T))), v),
                       l2_policy_evict_first())
        return p
    end
    return unsafe_store!(p, x, i, Val(align))
end
@inline unsafe_store_evict_first!(p::LLVMPtr, x, i::Integer=1, align::Val=Val(1)) = unsafe_store!(p, x, i, align)


## L2 cache discards (sm_80+, PTX ISA 7.4+)

@public unsafe_discard!, L2_DISCARD_BYTES

"The number of bytes that [`unsafe_discard!`](@ref) drops, and the alignment that it requires."
const L2_DISCARD_BYTES = 128

@device_function discard_bits!(addr::UInt64) = Base.llvmcall(
    """call void asm sideeffect "discard.global.L2 [\$0], 128;", "l,~{memory}"(i64 %0)
       ret void""", Cvoid, Tuple{UInt64}, addr)

"""
    CUDACore.unsafe_discard!(p::LLVMPtr{T,AS.Global})

Drop the $L2_DISCARD_BYTES bytes at `p` from the L2 cache, without writing them back to memory if
they had been modified. `p` has to be aligned to as many bytes.

The bytes are undefined until they are written again. A discard acts like a write: it races with
every other access to these bytes that isn't ordered with it by a barrier or by the end of the
kernel, including reads by other threads. A single thread per $L2_DISCARD_BYTES bytes should do it.

This only saves memory bandwidth, and does nothing on compute capabilities below 8.0.
"""
@inline function unsafe_discard!(p::LLVMPtr{<:Any,AS.Global})
    has_l2_eviction_hints() && discard_bits!(UInt64(UInt(p)))
    return
end
