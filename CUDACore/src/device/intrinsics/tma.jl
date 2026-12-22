# Hopper (sm_90 / sm_90a) & Blackwell (sm_100 / sm_100a) TMA, MBarrier,
# Thread-Block Cluster Multicast, and Dynamic Register Reallocation (`setmaxnreg`).

@static if isdefined(GPUCompiler, :CGridConstant) && isdefined(GPUCompiler, :grid_constant_pointer)
    using GPUCompiler: CGridConstant, grid_constant_pointer
else
    """
        CGridConstant{T}

    Fallback wrapper when loaded against a `GPUCompiler` version without `CGridConstant`.
    Use a `GPUCompiler` with `CGridConstant` support to emit `__grid_constant__`
    (`.param .align 64 .b8`) TMA descriptors.
    """
    struct CGridConstant{T}
        val::T
    end

    @noinline function grid_constant_pointer(x::CGridConstant{T})::UInt64 where {T}
        error("`grid_constant_pointer` requires a GPUCompiler version with `CGridConstant` support")
    end
end

export CGridConstant, grid_constant_pointer
export elect_one_sync, create_l2_evict_first_policy
export mbarrier_init!, mbarrier_init_cluster_fence, mbarrier_expect_tx!,
       mbarrier_try_wait, mbarrier_wait!
export tma_fence_async, tma_commit_group, tma_wait_group_read, tma_prefetch_tensormap
export tma_load_3d!, tma_load_3d_multicast!, tma_store_3d!, tma_store_3d_evict_first!
export TMA3DStencilTile, load_halo_tile!, load_halo_tile_multicast!, store_interior_tile_evict_first!
export setmaxnreg_inc!, setmaxnreg_dec!, barrier_cta_sync_named
export tma_replace_address!, tma_fence_tensormap_release, tma_fence_tensormap_acquire
export cluster_shared_pointer, cluster_store_async!

## Uniform warp election & L2 streaming policy (sm_90+)

@device_function @inline function elect_one_sync()::Bool
    require_sm_90()
    r = @asmcall(
        """{
            .reg .pred %p;
            elect.sync _|%p, 0xffffffff;
            selp.u32 \$0, 1, 0, %p;
        }""",
        "=r", true, UInt32, Tuple{}
    )
    return r != 0x00000000
end

@device_function @inline function create_l2_evict_first_policy()::UInt64
    require_sm_80()
    return @asmcall(
        "createpolicy.fractional.L2::evict_first.b64 \$0, 1.0;",
        "=l", false, UInt64, Tuple{}
    )
end

## Asynchronous MBarrier primitives (sm_90+)

@device_function @inline function mbarrier_init!(mbar_u32::UInt32, arrive_count::Int32=Int32(1))
    require_sm_90()
    @asmcall(
        "mbarrier.init.shared::cta.b64 [\$0], \$1;",
        "r,r", true, Cvoid, Tuple{UInt32, Int32},
        mbar_u32, arrive_count
    )
    return nothing
end

@device_function @inline mbarrier_init!(mbar::CuDeviceArray{UInt64, <:Any, AS.Shared}, arrive_count::Int32=Int32(1)) =
    mbarrier_init!(shared_u32_ptr(pointer(mbar)), arrive_count)

@device_function @inline function mbarrier_init_cluster_fence()
    require_sm_90()
    @asmcall("fence.mbarrier_init.release.cluster;", "~{memory}", true, Cvoid, Tuple{})
    return nothing
end

@device_function @inline function mbarrier_expect_tx!(mbar_u32::UInt32, tx_bytes::Int32)
    require_sm_90()
    @asmcall(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [\$0], \$1;",
        "r,r", true, Cvoid, Tuple{UInt32, Int32},
        mbar_u32, tx_bytes
    )
    return nothing
end

@device_function @inline mbarrier_expect_tx!(mbar::CuDeviceArray{UInt64, <:Any, AS.Shared}, tx_bytes::Int32) =
    mbarrier_expect_tx!(shared_u32_ptr(pointer(mbar)), tx_bytes)

@device_function @inline function mbarrier_try_wait(mbar_u32::UInt32, parity::Int32)::Bool
    require_sm_90()
    done = @asmcall(
        """{
            .reg .pred %p;
            mbarrier.try_wait.parity.shared::cta.b64 %p, [\$1], \$2;
            selp.u32 \$0, 1, 0, %p;
        }""",
        "=r,r,r,~{memory}", true, UInt32, Tuple{UInt32, Int32},
        mbar_u32, parity
    )
    return done != 0x00000000
end

@device_function @inline function mbarrier_wait!(mbar_u32::UInt32, parity::Int32)
    require_sm_90()
    while !mbarrier_try_wait(mbar_u32, parity)
    end
    return nothing
end

@device_function @inline mbarrier_wait!(mbar::CuDeviceArray{UInt64, <:Any, AS.Shared}, parity::Int32) =
    mbarrier_wait!(shared_u32_ptr(pointer(mbar)), parity)

## 3D TMA Bulk Tensor Copy Intrinsics (`UTMALDG.3D` / `UTMASTG.3D`, sm_90+ / sm_90a+)

@device_function @inline function tma_fence_async()
    require_sm_90()
    @asmcall("fence.proxy.async.shared::cta;", "~{memory}", true, Cvoid, Tuple{})
    return nothing
end

@device_function @inline function tma_commit_group()
    require_sm_90()
    @asmcall("cp.async.bulk.commit_group;", "~{memory}", true, Cvoid, Tuple{})
    return nothing
end

@device_function @inline @generated function tma_wait_group_read(::Val{N}) where {N}
    asm = "cp.async.bulk.wait_group.read $(Int(N));"
    quote
        require_sm_90()
        @asmcall($asm, "~{memory}", true, Cvoid, Tuple{})
        return nothing
    end
end

@device_function @inline function tma_prefetch_tensormap(tmap_ptr::UInt64)
    require_sm_90()
    @asmcall("prefetch.tensormap [\$0];", "l", true, Cvoid, Tuple{UInt64}, tmap_ptr)
    return nothing
end

@device_function @inline tma_prefetch_tensormap(tmap::CGridConstant{CUtensorMap}) =
    tma_prefetch_tensormap(grid_constant_pointer(tmap))

@device_function @inline function tma_load_3d!(smem_u32::UInt32, tmap_ptr::UInt64,
                                               cx::Int32, cy::Int32, cz::Int32,
                                               mbar_u32::UInt32)
    require_sm_90()
    @asmcall(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [\$0], [\$1, {\$2, \$3, \$4}], [\$5];",
        "r,l,r,r,r,r,~{memory}", true, Cvoid,
        Tuple{UInt32, UInt64, Int32, Int32, Int32, UInt32},
        smem_u32, tmap_ptr, cx, cy, cz, mbar_u32
    )
    return nothing
end

@device_function @inline function tma_load_3d!(smem::CuDeviceArray{<:Any, <:Any, AS.Shared},
                                               tmap::CGridConstant{CUtensorMap},
                                               cx::Int32, cy::Int32, cz::Int32,
                                               mbar::CuDeviceArray{UInt64, <:Any, AS.Shared})
    tma_load_3d!(shared_u32_ptr(pointer(smem)), grid_constant_pointer(tmap),
                 cx, cy, cz, shared_u32_ptr(pointer(mbar)))
end

@device_function @inline function tma_load_3d_multicast!(smem_u32::UInt32, tmap_ptr::UInt64,
                                                         cx::Int32, cy::Int32, cz::Int32,
                                                         mbar_u32::UInt32, mcast_mask::UInt16)
    require_sm_90a()
    @asmcall(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [\$0], [\$1, {\$2, \$3, \$4}], [\$5], \$6;",
        "r,l,r,r,r,r,h,~{memory}", true, Cvoid,
        Tuple{UInt32, UInt64, Int32, Int32, Int32, UInt32, UInt16},
        smem_u32, tmap_ptr, cx, cy, cz, mbar_u32, mcast_mask
    )
    return nothing
end

@device_function @inline function tma_load_3d_multicast!(smem::CuDeviceArray{<:Any, <:Any, AS.Shared},
                                                         tmap::CGridConstant{CUtensorMap},
                                                         cx::Int32, cy::Int32, cz::Int32,
                                                         mbar::CuDeviceArray{UInt64, <:Any, AS.Shared},
                                                         mcast_mask::UInt16)
    tma_load_3d_multicast!(shared_u32_ptr(pointer(smem)), grid_constant_pointer(tmap),
                           cx, cy, cz, shared_u32_ptr(pointer(mbar)), mcast_mask)
end

@device_function @inline function tma_store_3d!(tmap_ptr::UInt64, smem_u32::UInt32,
                                                cx::Int32, cy::Int32, cz::Int32)
    require_sm_90()
    @asmcall(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [\$0, {\$1, \$2, \$3}], [\$4];",
        "l,r,r,r,r,~{memory}", true, Cvoid,
        Tuple{UInt64, Int32, Int32, Int32, UInt32},
        tmap_ptr, cx, cy, cz, smem_u32
    )
    return nothing
end

@device_function @inline function tma_store_3d_evict_first!(tmap_ptr::UInt64, smem_u32::UInt32,
                                                            cx::Int32, cy::Int32, cz::Int32,
                                                            policy::UInt64=create_l2_evict_first_policy())
    require_sm_90()
    @asmcall(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [\$0, {\$1, \$2, \$3}], [\$4], \$5;",
        "l,r,r,r,r,l,~{memory}", true, Cvoid,
        Tuple{UInt64, Int32, Int32, Int32, UInt32, UInt64},
        tmap_ptr, cx, cy, cz, smem_u32, policy
    )
    return nothing
end

@device_function @inline function tma_store_3d_evict_first!(tmap::CGridConstant{CUtensorMap},
                                                            smem::CuDeviceArray{<:Any, <:Any, AS.Shared},
                                                            cx::Int32, cy::Int32, cz::Int32,
                                                            policy::UInt64=create_l2_evict_first_policy())
    tma_store_3d_evict_first!(grid_constant_pointer(tmap), shared_u32_ptr(pointer(smem)),
                              cx, cy, cz, policy)
end

"""
    tma_replace_address!(tensormap, address)

Point the tensor map at `tensormap`, a generic address of global memory, to the array at `address`, which
has the same size and strides. `address` must be a multiple of 16. The thread that does this then calls
[`tma_fence_tensormap_release`](@ref), and each thread that uses the tensor map afterwards, once it is
synchronized with that thread, [`tma_fence_tensormap_acquire`](@ref).
"""
@device_function @inline function tma_replace_address!(tensormap::UInt64, address::UInt64)
    require_sm_90a()
    @asmcall("tensormap.replace.tile.global_address.global.b1024.b64 [\$0], \$1;",
             "l,l,~{memory}", true, Cvoid, Tuple{UInt64, UInt64}, tensormap, address)
    return nothing
end

"""
    tma_fence_tensormap_release()

Make tensor maps written by this thread visible to the bulk copies of the device; see
[`tma_replace_address!`](@ref).
"""
@device_function @inline function tma_fence_tensormap_release()
    require_sm_90()
    @asmcall("fence.proxy.tensormap::generic.release.gpu;", "~{memory}", true, Cvoid, Tuple{})
    return nothing
end

"""
    tma_fence_tensormap_acquire(tensormap)

Let the bulk copies of this thread see changes to the tensor map at the address `tensormap`; see
[`tma_replace_address!`](@ref).
"""
@device_function @inline function tma_fence_tensormap_acquire(tensormap::UInt64)
    require_sm_90()
    @asmcall("fence.proxy.tensormap::generic.acquire.gpu [\$0], 128;", "l,~{memory}", true, Cvoid,
             Tuple{UInt64}, tensormap)
    return nothing
end

"""
    cluster_shared_pointer(ptr, blockidx)

The address in shared memory of block `blockidx` of the cluster (1-based, like
[`linearBlockIdxInCluster`](@ref)) that corresponds to `ptr` in this block.
"""
@device_function @inline function cluster_shared_pointer(ptr::UInt32, blockidx::Int32)::UInt32
    require_sm_90()
    return @asmcall("mapa.shared::cluster.u32 \$0, \$1, \$2;", "=r,r,r", false,
                    UInt32, Tuple{UInt32, Int32}, ptr, blockidx - Int32(1))
end

"""
    cluster_store_async!(dst, values::NTuple{4, Float32}, barrier)

Store four values in the shared memory of a block of the cluster, and count their 16 bytes on `barrier` in
that block when they have arrived. Both addresses are from [`cluster_shared_pointer`](@ref), and `dst` is a
multiple of 16. The receiving block expects the bytes with [`mbarrier_expect_tx!`](@ref) and waits for them
with [`mbarrier_wait!`](@ref), so that the cluster does not have to synchronize.
"""
@device_function @inline function cluster_store_async!(dst::UInt32, values::NTuple{4, Float32}, barrier::UInt32)
    require_sm_90()
    @asmcall("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [\$0], {\$1, \$2, \$3, \$4}, [\$5];",
             "r,f,f,f,f,r,~{memory}", true, Cvoid,
             Tuple{UInt32, Float32, Float32, Float32, Float32, UInt32},
             dst, values..., barrier)
    return nothing
end

## High-Level Device `TMA3DStencilTile` Stencil Pipeline Abstraction

"""
    TMA3DStencilTile{T, Tx, Ty, Tz, Bx, By, Bz}

Zero-overhead device-side 3D TMA stencil tile controller holding uniform descriptor
pointers, 128B-aligned shared-memory staging handles, `mbarrier`, and L2 `evict_first`
cache policy. Construct inside a kernel from `CGridConstant{CUtensorMap}` arguments
and 128B-aligned `CuStaticSharedArray` buffers.
"""
struct TMA3DStencilTile{T, Tx, Ty, Tz, Bx, By, Bz}
    tmap_in_ptr::UInt64
    tmap_out_ptr::UInt64
    smem_in_u32::UInt32
    smem_out_u32::UInt32
    mbar_u32::UInt32
    evict_policy::UInt64
end

@device_function @inline function TMA3DStencilTile(
    ::Val{InBox}, ::Val{OutBox},
    tmap_in::CGridConstant{CUtensorMap},
    tmap_out::CGridConstant{CUtensorMap},
    smem_in::CuDeviceArray{T, <:Any, AS.Shared},
    smem_out::CuDeviceArray{T, <:Any, AS.Shared},
    mbar::CuDeviceArray{UInt64, <:Any, AS.Shared}
) where {T, InBox, OutBox}
    Tx, Ty, Tz = InBox
    Bx, By, Bz = OutBox
    return TMA3DStencilTile{T, Tx, Ty, Tz, Bx, By, Bz}(
        grid_constant_pointer(tmap_in),
        grid_constant_pointer(tmap_out),
        shared_u32_ptr(pointer(smem_in)),
        shared_u32_ptr(pointer(smem_out)),
        shared_u32_ptr(pointer(mbar)),
        create_l2_evict_first_policy()
    )
end

@device_function @inline function load_halo_tile!(tile::TMA3DStencilTile{T, Tx, Ty, Tz},
                                                  cx::Int32, cy::Int32, cz::Int32,
                                                  parity::Int32, is_leader::Bool) where {T, Tx, Ty, Tz}
    tx_bytes = Int32(Tx * Ty * Tz * sizeof(T))
    if is_leader
        mbarrier_expect_tx!(tile.mbar_u32, tx_bytes)
        tma_load_3d!(tile.smem_in_u32, tile.tmap_in_ptr, cx, cy, cz, tile.mbar_u32)
    end
    mbarrier_wait!(tile.mbar_u32, parity)
    return nothing
end

@device_function @inline function load_halo_tile_multicast!(tile::TMA3DStencilTile{T, Tx, Ty, Tz},
                                                            cx::Int32, cy::Int32, cz::Int32,
                                                            parity::Int32,
                                                            is_cta_leader::Bool,
                                                            is_cluster_mcast_issuer::Bool,
                                                            mcast_mask::UInt16) where {T, Tx, Ty, Tz}
    tx_bytes = Int32(Tx * Ty * Tz * sizeof(T))
    if is_cta_leader
        mbarrier_expect_tx!(tile.mbar_u32, tx_bytes)
        if is_cluster_mcast_issuer
            tma_load_3d_multicast!(tile.smem_in_u32, tile.tmap_in_ptr,
                                   cx, cy, cz, tile.mbar_u32, mcast_mask)
        end
    end
    mbarrier_wait!(tile.mbar_u32, parity)
    return nothing
end

@device_function @inline function store_interior_tile_evict_first!(tile::TMA3DStencilTile,
                                                                   ox::Int32, oy::Int32, oz::Int32,
                                                                   is_leader::Bool)
    tma_fence_async()
    sync_threads()
    if is_leader
        tma_store_3d_evict_first!(tile.tmap_out_ptr, tile.smem_out_u32,
                                  ox, oy, oz, tile.evict_policy)
        tma_commit_group()
        tma_wait_group_read(Val(0))
    end
    return nothing
end

## Dynamic Register Reallocation (`setmaxnreg.inc` / `setmaxnreg.dec`, sm_90a / sm_100a / sm_100f)

@device_function @inline @generated function setmaxnreg_inc!(::Val{N}) where {N}
    n = Int(N)
    (24 <= n <= 256 && n % 8 == 0) ||
        error("setmaxnreg_inc! requires 24 <= N <= 256 and N % 8 == 0; got $n")
    asm = "setmaxnreg.inc.sync.aligned.u32 $n;"
    quote
        require_sm_90a()
        @asmcall($asm, "", true, Cvoid, Tuple{})
        return nothing
    end
end

@device_function @inline @generated function setmaxnreg_dec!(::Val{N}) where {N}
    n = Int(N)
    (24 <= n <= 256 && n % 8 == 0) ||
        error("setmaxnreg_dec! requires 24 <= N <= 256 and N % 8 == 0; got $n")
    asm = "setmaxnreg.dec.sync.aligned.u32 $n;"
    quote
        require_sm_90a()
        @asmcall($asm, "", true, Cvoid, Tuple{})
        return nothing
    end
end

@device_function @inline @generated function barrier_cta_sync_named(::Val{Id}, ::Val{NThreads}) where {Id, NThreads}
    asm = "bar.sync $(Int(Id)), $(Int(NThreads));"
    quote
        @asmcall($asm, "~{memory}", true, Cvoid, Tuple{})
        return nothing
    end
end
