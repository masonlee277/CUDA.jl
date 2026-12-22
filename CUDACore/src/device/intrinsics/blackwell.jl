# Blackwell (sm_100 / sm_100a / sm_100f) Exclusive Silicon Primitives:
#   1. Cluster Launch Control (`clusterlaunchcontrol.try_cancel` -> `UGETNEXTWORKID.SELFCAST`)
#   2. Non-MMA `tcgen05` Tensor Memory (`TMEM`: 256 KiB/SM, `STTM.x4`/`LDTM.x4`) Spill Scratchpad

export clc_try_cancel!, clc_query_is_canceled, clc_query_first_ctaid, clc_query_cancel,
       @clc_worksteal
export tmem_alloc!, tmem_relinquish_alloc_permit!, tmem_dealloc!,
       tmem_st_x4!, tmem_ld_x4, tmem_st_x8!, tmem_ld_x8, tmem_wait_st!, tmem_wait_ld!,
       TMEMScratchSlot, allocate_tmem_scratch, spill_x4!, reload_x4, spill_x8!, reload_x8,
       free_tmem_scratch!, tmem_columns

## 1. Blackwell Cluster Launch Control (`CLC`, sm_100+)

@device_function @inline function clc_try_cancel!(resp_smem_u32::UInt32, mbar_smem_u32::UInt32)
    require_sm_100()
    @asmcall(
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [\$0], [\$1];",
        "r,r,~{memory}", true, Cvoid, Tuple{UInt32, UInt32},
        resp_smem_u32, mbar_smem_u32
    )
    return nothing
end

@device_function @inline function clc_query_is_canceled(resp_smem_u32::UInt32)::Bool
    require_sm_100()
    ok = @asmcall(
        """{
            .reg .b128 %res;
            .reg .pred %p;
            ld.shared.b128 %res, [\$1];
            clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p, %res;
            selp.u32 \$0, 1, 0, %p;
        }""",
        "=r,r,~{memory}", true, UInt32, Tuple{UInt32},
        resp_smem_u32
    )
    return ok != 0x00000000
end

# Fused single-`LDS.128` query returning `(is_canceled::UInt32, ctaid_x::Int32, ctaid_y::Int32, ctaid_z::Int32)` (0-based PTX ids).
@device_function @llvmgenerated builder function _clc_query_cancel_raw(
    resp_smem_u32::UInt32
)::NTuple{4, UInt32}
    i32 = LLVM.Int32Type()
    ret_ty = LLVM.StructType([i32, i32, i32, i32])
    ft = LLVM.FunctionType(ret_ty, [i32])
    asm_str = """{
        .reg .b128 %res;
        .reg .pred %p;
        ld.shared.b128 %res, [\$4];
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p, %res;
        selp.u32 \$0, 1, 0, %p;
        mov.u32 \$1, 0;
        mov.u32 \$2, 0;
        mov.u32 \$3, 0;
        @%p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 \$1, %res;
        @%p clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 \$2, %res;
        @%p clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 \$3, %res;
    }"""
    ia = LLVM.InlineAsm(ft, asm_str, "=r,=r,=r,=r,r,~{memory}", true)
    res = call!(builder, ft, ia, [resp_smem_u32])
    out = LLVM.UndefValue(LLVM.ArrayType(i32, 4))
    for k in 0:3
        v = extract_value!(builder, res, k)
        out = insert_value!(builder, out, v, k)
    end
    out
end

@device_function @inline function clc_query_first_ctaid(resp_smem_u32::UInt32)::NTuple{3, Int32}
    require_sm_100()
    raw = _clc_query_cancel_raw(resp_smem_u32)
    return ((raw[2] % Int32) + Int32(1), (raw[3] % Int32) + Int32(1), (raw[4] % Int32) + Int32(1))
end

@device_function @inline function clc_query_cancel(resp_smem_u32::UInt32)
    require_sm_100()
    raw = _clc_query_cancel_raw(resp_smem_u32)
    return (raw[1] != 0x00000000,
            (raw[2] % Int32) + Int32(1),
            (raw[3] % Int32) + Int32(1),
            (raw[4] % Int32) + Int32(1))
end

"""
    @clc_worksteal (bx, by, bz) begin
        ...
    end

Blackwell (`sm_100+`) hardware dynamic work-stealing loop using `clusterlaunchcontrol.try_cancel`
(`UGETNEXTWORKID.SELFCAST`). Each CTA processes its initial 1-based `(bx, by, bz)` tile and then
repeatedly steals unlaunched CTAs directly from the hardware grid scheduler with **zero global
atomics**, **zero worklist VRAM**, and full CUDA Graph compatibility.
"""
macro clc_worksteal(coords, body)
    (coords isa Expr && coords.head === :tuple && length(coords.args) == 3) ||
        error("@clc_worksteal expects a 3-tuple `(bx, by, bz)` as first argument")
    bx, by, bz = coords.args
    quote
        # 16B-aligned .b128 response buffer + 8B mbarrier in CTA shared memory (24 B total!)
        local _clc_resp = $(@__MODULE__).CuStaticSharedArray(UInt32, 4, Val(16))
        local _clc_mbar = $(@__MODULE__).CuStaticSharedArray(UInt64, 1, Val(8))
        local _clc_resp_u32 = $(@__MODULE__).shared_u32_ptr(pointer(_clc_resp))
        local _clc_mbar_u32 = $(@__MODULE__).shared_u32_ptr(pointer(_clc_mbar))
        local _clc_ltid = ($(@__MODULE__).threadIdx().z - Int32(1)) * $(@__MODULE__).blockDim().y * $(@__MODULE__).blockDim().x +
                          ($(@__MODULE__).threadIdx().y - Int32(1)) * $(@__MODULE__).blockDim().x +
                          ($(@__MODULE__).threadIdx().x - Int32(1))
        local _clc_t0 = (_clc_ltid == Int32(0))
        if _clc_t0
            $(@__MODULE__).mbarrier_init!(_clc_mbar_u32, Int32(1))
        end
        $(@__MODULE__).sync_threads()

        local $(esc(bx)) = $(@__MODULE__).blockIdx().x
        local $(esc(by)) = $(@__MODULE__).blockIdx().y
        local $(esc(bz)) = $(@__MODULE__).blockIdx().z
        local _clc_parity = Int32(0)

        while true
            $(esc(body))

            # Ensure all threads finished the current tile before reusing `_clc_resp`
            $(@__MODULE__).sync_threads()
            if _clc_t0
                $(@__MODULE__).mbarrier_expect_tx!(_clc_mbar_u32, Int32(16))
                $(@__MODULE__).clc_try_cancel!(_clc_resp_u32, _clc_mbar_u32)
            end
            $(@__MODULE__).mbarrier_wait!(_clc_mbar_u32, _clc_parity)
            _clc_parity = _clc_parity ⊻ Int32(1)

            local _clc_ok, _next_bx, _next_by, _next_bz = $(@__MODULE__).clc_query_cancel(_clc_resp_u32)
            _clc_ok || break
            $(esc(bx)) = _next_bx
            $(esc(by)) = _next_by
            $(esc(bz)) = _next_bz
        end
    end
end

## 2. Blackwell Non-MMA `tcgen05` Tensor Memory (`TMEM`) Spill Scratchpad (`sm_100a` / `sm_100f`)

@device_function @inline @generated function tmem_alloc!(smem_u32::UInt32, ::Val{Cols}) where {Cols}
    c = Int(Cols)
    (c in (32, 64, 128, 256, 512)) ||
        error("tcgen05.alloc requires power-of-2 Cols in {32, 64, 128, 256, 512}; got $c")
    asm = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [\$0], $c;"
    quote
        require_sm_100a_or_f()
        @asmcall($asm, "r,~{memory}", true, Cvoid, Tuple{UInt32}, smem_u32)
        return nothing
    end
end

@device_function @inline function tmem_relinquish_alloc_permit!()
    require_sm_100a_or_f()
    @asmcall("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", "", true, Cvoid, Tuple{})
    return nothing
end

@device_function @inline @generated function tmem_dealloc!(taddr::UInt32, ::Val{Cols}) where {Cols}
    c = Int(Cols)
    (c in (32, 64, 128, 256, 512)) ||
        error("tcgen05.dealloc requires power-of-2 Cols in {32, 64, 128, 256, 512}; got $c")
    asm = "tcgen05.dealloc.cta_group::1.sync.aligned.b32 \$0, $c;"
    quote
        require_sm_100a_or_f()
        @asmcall($asm, "r,~{memory}", true, Cvoid, Tuple{UInt32}, taddr)
        return nothing
    end
end

@device_function @inline function tmem_wait_st!()
    require_sm_100a_or_f()
    @asmcall("tcgen05.wait::st.sync.aligned;", "~{memory}", true, Cvoid, Tuple{})
    return nothing
end

@device_function @inline function tmem_wait_ld!()
    require_sm_100a_or_f()
    @asmcall("tcgen05.wait::ld.sync.aligned;", "~{memory}", true, Cvoid, Tuple{})
    return nothing
end

@device_function @inline function tmem_st_x4!(taddr::UInt32,
                                              v0::Float32, v1::Float32, v2::Float32, v3::Float32)
    require_sm_100a_or_f()
    @asmcall(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [\$0], {\$1, \$2, \$3, \$4};",
        "r,r,r,r,r,~{memory}", true, Cvoid,
        Tuple{UInt32, UInt32, UInt32, UInt32, UInt32},
        taddr, reinterpret(UInt32, v0), reinterpret(UInt32, v1),
        reinterpret(UInt32, v2), reinterpret(UInt32, v3)
    )
    return nothing
end

@device_function @inline function tmem_st_x8!(taddr::UInt32,
                                              v0::Float32, v1::Float32, v2::Float32, v3::Float32,
                                              v4::Float32, v5::Float32, v6::Float32, v7::Float32)
    require_sm_100a_or_f()
    @asmcall(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [\$0], {\$1, \$2, \$3, \$4, \$5, \$6, \$7, \$8};",
        "r,r,r,r,r,r,r,r,r,~{memory}", true, Cvoid,
        Tuple{UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32},
        taddr,
        reinterpret(UInt32, v0), reinterpret(UInt32, v1), reinterpret(UInt32, v2), reinterpret(UInt32, v3),
        reinterpret(UInt32, v4), reinterpret(UInt32, v5), reinterpret(UInt32, v6), reinterpret(UInt32, v7)
    )
    return nothing
end

@device_function @llvmgenerated builder function _tmem_ld_x4_raw(taddr::UInt32)::NTuple{4, UInt32}
    i32 = LLVM.Int32Type()
    ret_ty = LLVM.StructType([i32, i32, i32, i32])
    ft = LLVM.FunctionType(ret_ty, [i32])
    ia = LLVM.InlineAsm(ft,
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {\$0, \$1, \$2, \$3}, [\$4];",
        "=r,=r,=r,=r,r,~{memory}", true)
    res = call!(builder, ft, ia, [taddr])
    out = LLVM.UndefValue(LLVM.ArrayType(i32, 4))
    for k in 0:3
        out = insert_value!(builder, out, extract_value!(builder, res, k), k)
    end
    out
end

@device_function @inline function tmem_ld_x4(taddr::UInt32)::NTuple{4, Float32}
    require_sm_100a_or_f()
    r = _tmem_ld_x4_raw(taddr)
    return (reinterpret(Float32, r[1]), reinterpret(Float32, r[2]),
            reinterpret(Float32, r[3]), reinterpret(Float32, r[4]))
end

@device_function @llvmgenerated builder function _tmem_ld_x8_raw(taddr::UInt32)::NTuple{8, UInt32}
    i32 = LLVM.Int32Type()
    ret_ty = LLVM.StructType([i32, i32, i32, i32, i32, i32, i32, i32])
    ft = LLVM.FunctionType(ret_ty, [i32])
    ia = LLVM.InlineAsm(ft,
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {\$0, \$1, \$2, \$3, \$4, \$5, \$6, \$7}, [\$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,r,~{memory}", true)
    res = call!(builder, ft, ia, [taddr])
    out = LLVM.UndefValue(LLVM.ArrayType(i32, 8))
    for k in 0:7
        out = insert_value!(builder, out, extract_value!(builder, res, k), k)
    end
    out
end

@device_function @inline function tmem_ld_x8(taddr::UInt32)::NTuple{8, Float32}
    require_sm_100a_or_f()
    r = _tmem_ld_x8_raw(taddr)
    return (reinterpret(Float32, r[1]), reinterpret(Float32, r[2]),
            reinterpret(Float32, r[3]), reinterpret(Float32, r[4]),
            reinterpret(Float32, r[5]), reinterpret(Float32, r[6]),
            reinterpret(Float32, r[7]), reinterpret(Float32, r[8]))
end

const TMEM_COLUMNS_PER_CORE = 512

"""
    tmem_columns(requests...)

The number of tensor memory columns to allocate for all `requests` together: the smallest power of 2 from
32 to 512 that holds them. The size of the allocation limits the number of blocks per core, to 2 for 256
columns, for example. Throws an `ArgumentError` if a combined allocation is larger than that of the largest
request alone, since the kernels should then be separate.
"""
function tmem_columns(request::Integer)
    1 ≤ request ≤ TMEM_COLUMNS_PER_CORE ||
        throw(ArgumentError("Tensor memory has $TMEM_COLUMNS_PER_CORE columns, got a request for $request."))
    return max(32, nextpow(2, request))
end

function tmem_columns(requests::Integer...)
    largest = tmem_columns(maximum(requests))
    sum(requests) ≤ largest ||
        throw(ArgumentError("Requests for $(join(requests, " + ")) columns of tensor memory do not fit in the \
                             $largest columns of the largest one. Allocate them in separate kernels."))
    return largest
end

"""
    TMEMScratchSlot{Cols}

Per-CTA Blackwell Tensor Memory (`TMEM`) register-spill scratchpad for 128-thread (4-warp)
warpgroup kernels. Each thread gets `Cols` private 32-bit (`Float32`) on-chip SRAM slots
(`128` lanes × `Cols` columns × `4 B`) without touching the GPR file, shared memory, L1, or
local/DRAM stack!

Hardware contract (`sm_100a` / `sm_100f`):
- CTA must have 128 threads (4 warps matching Blackwell's 4 × 32-lane TMEM sub-partitions).
- Warp 0 executes `tcgen05.alloc` / `relinquish_alloc_permit` / `dealloc` warp-convergently.
- Every `spill_x4!` / `reload_x4` / `spill_x8!` / `reload_x8` must be reached warp-convergently
  (all 32 lanes active, e.g., outside divergent `if` branches or at structured loop boundaries).
"""
struct TMEMScratchSlot{Cols}
    base_taddr::UInt32
end

@device_function @inline function allocate_tmem_scratch(::Val{Cols})::TMEMScratchSlot{Cols} where {Cols}
    taddr_smem = CuStaticSharedArray(UInt32, 1, Val(4))
    smem_u32 = shared_u32_ptr(pointer(taddr_smem))
    ltid = (threadIdx().z - Int32(1)) * blockDim().y * blockDim().x +
           (threadIdx().y - Int32(1)) * blockDim().x +
           (threadIdx().x - Int32(1))
    warp_id = ltid >>> Int32(5)
    if warp_id == Int32(0)
        tmem_alloc!(smem_u32, Val(Cols))
        tmem_relinquish_alloc_permit!()
    end
    sync_threads()
    base = @inbounds taddr_smem[1]
    # Add warp's 32-lane datapath row offset into bits [31:16]:
    # Warp w in 0..3 owns TMEM lanes (32*w .. 32*w+31).
    lane_base = UInt32((warp_id & Int32(3)) << Int32(5)) << UInt32(16)
    return TMEMScratchSlot{Cols}(base + lane_base)
end

@device_function @inline function spill_x4!(slot::TMEMScratchSlot, col_offset::Int32,
                                            v0::Float32, v1::Float32, v2::Float32, v3::Float32)
    tmem_st_x4!(slot.base_taddr + col_offset % UInt32, v0, v1, v2, v3)
    return nothing
end

@device_function @inline function spill_x8!(slot::TMEMScratchSlot, col_offset::Int32,
                                            v0::Float32, v1::Float32, v2::Float32, v3::Float32,
                                            v4::Float32, v5::Float32, v6::Float32, v7::Float32)
    tmem_st_x8!(slot.base_taddr + col_offset % UInt32, v0, v1, v2, v3, v4, v5, v6, v7)
    return nothing
end

@device_function @inline function reload_x4(slot::TMEMScratchSlot, col_offset::Int32)::NTuple{4, Float32}
    return tmem_ld_x4(slot.base_taddr + col_offset % UInt32)
end

@device_function @inline function reload_x8(slot::TMEMScratchSlot, col_offset::Int32)::NTuple{8, Float32}
    return tmem_ld_x8(slot.base_taddr + col_offset % UInt32)
end

# Load eight columns at each address, then wait for all loads. `tcgen05.ld` does not write its registers until
# the wait, which the compiler does not know, so both have to be in one piece of assembly.
@device_function @inline @generated function tmem_ld_x8_wait(addresses::NTuple{N, UInt32}) where N
    words = 8N
    loads = map(1:N) do n
        registers = join(["\$$r" for r in 8(n - 1):(8n - 1)], ", ")
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$registers}, [\$$(words + n - 1)];"
    end
    assembly = join(loads, " ") * " tcgen05.wait::ld.sync.aligned;"
    constraints = join([Base.fill("=r", words); Base.fill("r", N); "~{memory}"], ",")
    registers = "{" * join(Base.fill("i32", words), ", ") * "}"
    inputs = join(["i32 %a$n" for n in 1:N], ", ")
    copies = map(0:(words - 1)) do r
        "%v$r = extractvalue $registers %loaded, $r\n" *
        "%w$(r + 1) = insertvalue [$words x i32] %w$r, i32 %v$r, $r"
    end
    ir = """
        define [$words x i32] @entry($inputs) #0 {
            %loaded = call $registers asm sideeffect "$assembly", "$constraints"($inputs)
            %w0 = insertvalue [$words x i32] undef, i32 0, 0
            $(join(copies, "\n"))
            ret [$words x i32] %w$words
        }
        attributes #0 = { alwaysinline }"""
    arguments = [:(addresses[$n]) for n in 1:N]
    results = [Expr(:tuple, (:(reinterpret(Float32, words[$(8(n - 1) + r)])) for r in 1:8)...) for n in 1:N]
    return quote
        Base.@_inline_meta
        require_sm_100a_or_f()
        words = Base.llvmcall(($ir, "entry"), NTuple{$words, UInt32}, Tuple{$(Base.fill(UInt32, N)...)}, $(arguments...))
        return ($(results...),)
    end
end

"""
    reload_x8(slot, column_offsets::NTuple{N, Int32})

The eight columns of `slot` from each offset on, as an `NTuple{N, NTuple{8, Float32}}`. Unlike the method for
one offset, this one waits for the loads, so the values can be used right away.
"""
@device_function @inline reload_x8(slot::TMEMScratchSlot, column_offsets::NTuple{N, Int32}) where N =
    tmem_ld_x8_wait(map(offset -> (@inline; slot.base_taddr + offset % UInt32), column_offsets))

@device_function @inline function free_tmem_scratch!(slot::TMEMScratchSlot{Cols}) where {Cols}
    sync_threads()
    ltid = (threadIdx().z - Int32(1)) * blockDim().y * blockDim().x +
           (threadIdx().y - Int32(1)) * blockDim().x +
           (threadIdx().x - Int32(1))
    if (ltid >>> Int32(5)) == Int32(0)
        # Warp 0 has lane_base == 0, so slot.base_taddr == raw allocated base address!
        tmem_dealloc!(slot.base_taddr, Val(Cols))
    end
    return nothing
end
