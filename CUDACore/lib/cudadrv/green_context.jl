# Green Context management (CUDA 12.4+ spatial SM partitioning)

export CuGreenContext, split_sm_resources, auto_sm_split
@public sm_resource, sm_count, sm_partition_granularity, split_green_contexts, predict_green_ctx_overlap,
        split_by_locality_domain, workqueue_config_resource, WORKQUEUE_SCOPE_DEVICE_CTX,
        WORKQUEUE_SCOPE_GREEN_CTX_BALANCED

@enum_without_prefix visibility=:public CUgreenCtxCreate_flags CU_
@enum_without_prefix visibility=:public CUdevSmResourceSplitByCount_flags CU_
@enum_without_prefix visibility=:public CUdevResourceType CU_
@enum_without_prefix visibility=:public CUdevWorkqueueConfigScope CU_

@inline _zero_dev_resource() = CUdevResource(ntuple(_ -> 0x00, Val(144)))

function _check_green_ctx_support()
    driver_version() >= v"12.4" ||
        error("CUDA Green Contexts require CUDA driver 12.4 or higher (found $(driver_version()))")
    return nothing
end

"""
    sm_resource([dev::CuDevice]) -> CUdevResource
    sm_resource(gctx::CuGreenContext) -> CUdevResource

Query the SM device resource (`CU_DEV_RESOURCE_TYPE_SM`) of a device or green context.
"""
function sm_resource(dev::CuDevice=device())
    _check_green_ctx_support()
    res = Ref(_zero_dev_resource())
    cuDeviceGetDevResource(dev, res, DEV_RESOURCE_TYPE_SM)
    return res[]
end

"""
    sm_partition_granularity([dev::CuDevice]; flags=0)

Return a named tuple `(; sm_count, min_partition_size, coscheduled_alignment, granularity)`
describing the hardware SM partitioning constraints for `dev` (e.g., granularity `2` on
Turing `sm_75`, `8` on Hopper `sm_90` and Blackwell `sm_100`).
"""
function sm_partition_granularity(dev::CuDevice=device(); flags::Integer=0)
    res = sm_resource(dev)
    sm = res.sm
    total = Int(sm.smCount)
    min_part = Int(sm.minSmPartitionSize)
    cosched = Int(sm.smCoscheduledAlignment)
    ignore_cosched = (UInt32(flags) & UInt32(DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING)) != 0
    gran = ignore_cosched ? min(min_part, 2) : max(min_part, cosched)
    gran = max(gran, 1)
    return (; sm_count=total, min_partition_size=min_part,
              coscheduled_alignment=cosched, granularity=gran)
end

"""
    split_by_locality_domain([dev::CuDevice]) -> Vector{CUdevResource}

Split the SMs of `dev` into those of each of its [`locality_domain_count`](@ref) domains. Memory
of the same domain is close to them (see [`localized_memory_pool`](@ref)).
"""
function split_by_locality_domain(dev::CuDevice=device())
    input = sm_resource(dev)
    count = locality_domain_count(dev)
    count == 1 && return [input]
    # an SM count of 0 asks for all that there are
    params = map(0:count-1) do domain
        CU_DEV_SM_RESOURCE_GROUP_PARAMS(0, 0, 0, CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID, domain,
                                        ntuple(_ -> Cuint(0), Val(11)))
    end
    results = Base.fill(_zero_dev_resource(), count)
    cuDevSmResourceSplit(results, Cuint(count), Ref(input), Ref(_zero_dev_resource()), Cuint(0), params)
    return results
end

"""
    workqueue_config_resource([dev::CuDevice]; scope=WORKQUEUE_SCOPE_GREEN_CTX_BALANCED,
                              concurrency=nothing) -> CUdevResource

Describe which hardware queues a green context submits its work to. By default, green contexts
with this resource use queues that don't overlap, when possible, so that work in one doesn't wait
for unrelated work in another. `concurrency` is the number of streams expected to be active.
"""
function workqueue_config_resource(dev::CuDevice=device();
                                   scope::CUdevWorkqueueConfigScope=WORKQUEUE_SCOPE_GREEN_CTX_BALANCED,
                                   concurrency::Union{Nothing,Integer}=nothing)
    _check_green_ctx_support()
    res = Ref(_zero_dev_resource())
    cuDeviceGetDevResource(dev, res, DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG)
    config = res[].wqConfig
    GC.@preserve res begin
        ptr = Base.unsafe_convert(Ptr{CUdevResource}, res)
        ptr.wqConfig = CUdevWorkqueueConfigResource(
            config.device, something(concurrency, config.wqConcurrencyLimit), scope)
    end
    return res[]
end

"""
    CuGreenContext(dev::CuDevice, resource::CUdevResource; flags=GREEN_CTX_DEFAULT_STREAM)
    CuGreenContext(resource::CUdevResource; dev=device(), flags=GREEN_CTX_DEFAULT_STREAM)
    CuGreenContext(f::Function, dev::CuDevice, resource::CUdevResource; kwargs...)

Create a CUDA Green Context provisioning the hardware resources described by `resource`
(typically obtained from [`split_sm_resources`](@ref)) on `dev`.

A green context shares the address space and allocations of `dev`'s primary context while
spatially restricting kernels launched on streams created via `CuStream(gctx)` to its
provisioned SMs.

Pass a vector to combine SMs with other resources (see [`workqueue_config_resource`](@ref)).
"""
mutable struct CuGreenContext
    const handle::CUgreenCtx
    Base.@atomic valid::Bool
    const dev::CuDevice
    const ctx::CuContext
    const sm_count::Int

    function CuGreenContext(dev::CuDevice, resource::Union{CUdevResource,Vector{CUdevResource}};
                            flags::Union{Integer,CUgreenCtxCreate_flags}=GREEN_CTX_DEFAULT_STREAM)
        _check_green_ctx_support()
        # Ensure the primary context is active before creating a green context
        # (avoids repeated primary context bring-up/teardown).
        primary_ctx = context(dev)
        resources = resource isa Vector ? resource : [resource]
        desc_ref = Ref{CUdevResourceDesc}(C_NULL)
        cuDevResourceGenerateDesc(desc_ref, resources, Cuint(length(resources)))

        handle_ref = Ref{CUgreenCtx}(C_NULL)
        cuGreenCtxCreate(handle_ref, desc_ref[], dev, UInt32(flags))
        handle = handle_ref[]

        # Query the actual provisioned SM count from the created green context.
        actual_res = Ref(_zero_dev_resource())
        cuGreenCtxGetDevResource(handle, actual_res, DEV_RESOURCE_TYPE_SM)
        nsms = Int(actual_res[].sm.smCount)

        obj = new(handle, true, dev, primary_ctx, nsms)
        resource_finalizer(obj)
        return obj
    end
end

CuGreenContext(resource::Union{CUdevResource,Vector{CUdevResource}}; dev::CuDevice=device(),
               flags::Union{Integer,CUgreenCtxCreate_flags}=GREEN_CTX_DEFAULT_STREAM) =
    CuGreenContext(dev, resource; flags)

function CuGreenContext(f::Function, dev::CuDevice,
                        resource::Union{CUdevResource,Vector{CUdevResource}}; kwargs...)
    gctx = CuGreenContext(dev, resource; kwargs...)
    try
        return f(gctx)
    finally
        unsafe_destroy!(gctx)
    end
end

Base.unsafe_convert(::Type{CUgreenCtx}, gctx::CuGreenContext) = gctx.handle
Base.:(==)(a::CuGreenContext, b::CuGreenContext) = a.handle == b.handle
Base.hash(gctx::CuGreenContext, h::UInt) = hash(gctx.handle, h)

isvalid(gctx::CuGreenContext) = Base.@atomic :acquire gctx.valid
device(gctx::CuGreenContext) = gctx.dev
sm_count(gctx::CuGreenContext) = gctx.sm_count

function sm_resource(gctx::CuGreenContext)
    isvalid(gctx) || throw(ArgumentError("Cannot query resource of a destroyed CuGreenContext"))
    res = Ref(_zero_dev_resource())
    cuGreenCtxGetDevResource(gctx, res, DEV_RESOURCE_TYPE_SM)
    return res[]
end

function unique_id(gctx::CuGreenContext)
    id_ref = Ref{Culonglong}()
    cuGreenCtxGetId(gctx, id_ref)
    return id_ref[]
end

function CuContext(gctx::CuGreenContext)
    handle_ref = Ref{CUcontext}()
    cuCtxFromGreenCtx(handle_ref, gctx)
    return unsafe_wrap(CuContext, handle_ref[]; own=false)
end

"""
    unsafe_destroy!(gctx::CuGreenContext)

Immediately destroy a green context. Any streams previously created on `gctx` become
detached and may only be destroyed via `unsafe_destroy!` / GC finalization.
"""
function unsafe_destroy!(gctx::CuGreenContext)
    _, swapped = Base.@atomicreplace gctx.valid true => false
    swapped || return nothing
    cuGreenCtxDestroy(gctx)
    return nothing
end

function Base.show(io::IO, gctx::CuGreenContext)
    print(io, "CuGreenContext(")
    @printf(io, "%p", gctx.handle)
    print(io, ", ", gctx.sm_count, " SMs, ", gctx.dev)
    isvalid(gctx) || print(io, ", destroyed")
    print(io, ")")
end

# Align requested SM counts to architecture granularity (`gran`, e.g. 2 on sm_75, 8 on sm_90/sm_100)
# while guaranteeing every group has at least `min_count` SMs and `sum(counts) <= total_sms`.
function _align_sm_counts(total_sms::Int, gran::Int, sm_counts::NTuple{N,Integer};
                          min_count::Int=gran) where {N}
    N >= 1 || throw(ArgumentError("sm_counts must contain at least one partition"))
    eff_min = max(gran, cld(min_count, gran) * gran)
    N * eff_min <= total_sms ||
        throw(ArgumentError("Cannot split $total_sms SMs into $N partitions of at least $eff_min SMs (granularity $gran)"))

    counts = Vector{Int}(undef, N)
    for i in 1:N
        c = Int(sm_counts[i])
        c > 0 || throw(ArgumentError("Requested SM count must be positive, got $c"))
        # Nearest multiple of `gran`, floored at `eff_min`
        aligned = max(eff_min, div(c + div(gran, 2), gran) * gran)
        counts[i] = aligned
    end

    # Trim excess from the largest partition(s) if rounding pushed the sum past total_sms
    while sum(counts) > total_sms
        best_idx = 0
        best_val = eff_min
        for i in 1:N
            if counts[i] > best_val
                best_val = counts[i]
                best_idx = i
            end
        end
        best_idx == 0 &&
            throw(ArgumentError("Aligned SM counts $(Tuple(counts)) exceed device SM count $total_sms"))
        counts[best_idx] -= gran
    end

    return NTuple{N,Int}(counts)
end

# SMs that the partitions leave over because they don't fill another group of `gran` SMs, e.g.
# 4 of the 132 SMs of an H100. a split that leaves out whole groups does so on purpose.
function _spare_sms(total_sms::Int, gran::Int, sm_counts::NTuple{N,Int}) where {N}
    rest = total_sms - sum(sm_counts)
    return rest < gran ? rest - rest % 2 : 0    # (SMs are assigned in pairs)
end

# split `input` into structured groups with a single call (CUDA 13.0+), and give `spare` more SMs
# to the largest one.
function _split_sm_groups(input::CUdevResource, gran::Int, sm_counts::NTuple{N,Int},
                          spare::Int) where {N}
    # SMs are assigned to one group after the other. the group with the spare SMs comes last, so
    # that it doesn't break up groups of `gran` SMs that the others need.
    order = spare > 0 ? sortperm([sm_counts...]) : [1:N;]
    params = map(enumerate(order)) do (position, i)
        extra = position == N ? spare : 0
        group_flags = extra > 0 ? CU_DEV_SM_RESOURCE_GROUP_BACKFILL : CU_DEV_SM_RESOURCE_GROUP_DEFAULT
        CU_DEV_SM_RESOURCE_GROUP_PARAMS(Cuint(sm_counts[i] + extra), Cuint(gran), Cuint(0),
                                        Cuint(group_flags), Cuint(0),
                                        ntuple(_ -> Cuint(0), Val(11)))
    end
    results = Base.fill(_zero_dev_resource(), N)
    cuDevSmResourceSplit(results, Cuint(N), Ref(input), Ref(_zero_dev_resource()), Cuint(0), params)
    return NTuple{N,CUdevResource}(results[invperm(order)])
end

"""
    split_sm_resources(dev::CuDevice, sm_counts::NTuple{N,Integer};
                       min_count=nothing, flags=0, backfill=false) -> NTuple{N,CUdevResource}
    split_sm_resources(sm_counts::Tuple; dev=device(), kwargs...)

Partition the SMs of `dev` into `N` strictly disjoint `CUdevResource` groups matching
`sm_counts`, gracefully aligning each count to the architecture's SM partitioning
granularity (`2` SMs on `sm_75`, `8` SMs on `sm_90`/`sm_100`, queried live from
`cuDeviceGetDevResource`).

Uses `cuDevSmResourceSplitByCount` for symmetric splits and full-device 2-way splits, and
`cuDevSmResourceSplit` (CUDA 13.0+) or recursive green-context bisection (CUDA 12.4–12.9)
for general asymmetric multi-way splits.

The SMs of a device don't always fill groups of that granularity: 4 of the 132 SMs of an H100
are left over. With `backfill=true`, a split that uses all groups gives them to its largest
partition. This needs CUDA 13.0 and default `flags`, otherwise these SMs stay idle.
"""
function split_sm_resources(dev::CuDevice, sm_counts::NTuple{N,Integer};
                            min_count::Union{Nothing,Integer}=nothing,
                            flags::Integer=0, backfill::Bool=false) where {N}
    _check_green_ctx_support()
    input_res = sm_resource(dev)
    sm = input_res.sm
    total_sms = Int(sm.smCount)
    min_part = Int(sm.minSmPartitionSize)
    cosched = Int(sm.smCoscheduledAlignment)
    ignore_cosched = (UInt32(flags) & UInt32(DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING)) != 0
    gran = max(1, ignore_cosched ? min(min_part, 2) : max(min_part, cosched))
    eff_min = min_count === nothing ? gran : max(gran, Int(min_count))

    aligned = _align_sm_counts(total_sms, gran, sm_counts; min_count=eff_min)
    structured = driver_version() >= v"13.0" && flags == 0
    spare = backfill && structured ? _spare_sms(total_sms, gran, aligned) : 0
    spare > 0 && return _split_sm_groups(input_res, gran, aligned, spare)

    input_ref = Ref(input_res)
    rem_ref = Ref(_zero_dev_resource())

    # Fast path 1: Uniform partition counts -> single `cuDevSmResourceSplitByCount` call
    if all(==(first(aligned)), aligned)
        results = Base.fill(_zero_dev_resource(), N)
        nb_ref = Ref{Cuint}(N)
        cuDevSmResourceSplitByCount(results, nb_ref, input_ref, rem_ref,
                                    UInt32(flags), Cuint(first(aligned)))
        nb_ref[] >= N ||
            error("cuDevSmResourceSplitByCount returned $(nb_ref[]) groups, expected $N")
        return NTuple{N,CUdevResource}(results)
    end

    # Fast path 2: 2-way full-device asymmetric split -> single `cuDevSmResourceSplitByCount`
    # splitting off group 1 and assigning the exact disjoint remainder to group 2.
    if N == 2 && aligned[1] + aligned[2] == total_sms
        first_part = Base.fill(_zero_dev_resource(), 1)
        nb_ref = Ref{Cuint}(1)
        cuDevSmResourceSplitByCount(first_part, nb_ref, input_ref, rem_ref,
                                    UInt32(flags), Cuint(aligned[1]))
        nb_ref[] == 1 ||
            error("cuDevSmResourceSplitByCount failed to split $(aligned[1]) SMs from $total_sms SMs")
        rem_ref[].type == DEV_RESOURCE_TYPE_SM ||
            error("cuDevSmResourceSplitByCount returned empty remainder for $(aligned[2]) SMs")
        return (first_part[1], rem_ref[])
    end

    # General asymmetric / partial-device / N>=3 split:
    # CUDA 13.0+ provides structured single-call `cuDevSmResourceSplit`.
    structured && return _split_sm_groups(input_res, gran, aligned, 0)

    # Fallback for CUDA 12.4–12.9 (or non-zero SplitByCount flags):
    # Iteratively bisect off each partition via `cuDevSmResourceSplitByCount`.
    results = Vector{CUdevResource}(undef, N)
    current = input_res
    temp_gctxs = CuGreenContext[]
    try
        for i in 1:N
            if i == N && Int(current.sm.smCount) == aligned[i]
                results[i] = current
            else
                part = Base.fill(_zero_dev_resource(), 1)
                nb_ref = Ref{Cuint}(1)
                cur_ref = Ref(current)
                next_rem = Ref(_zero_dev_resource())
                cuDevSmResourceSplitByCount(part, nb_ref, cur_ref, next_rem,
                                            UInt32(flags), Cuint(aligned[i]))
                nb_ref[] == 1 ||
                    error("cuDevSmResourceSplitByCount failed at partition $i ($(aligned[i]) SMs)")
                results[i] = part[1]
                if i < N
                    next_rem[].type == DEV_RESOURCE_TYPE_SM ||
                        error("No remaining SMs available for partition $(i + 1)")
                    if i + 1 == N && Int(next_rem[].sm.smCount) == aligned[N]
                        current = next_rem[]
                    else
                        # CUDA requires wrapping a remainder in a green context before re-splitting
                        tmp = CuGreenContext(dev, next_rem[])
                        push!(temp_gctxs, tmp)
                        current = sm_resource(tmp)
                    end
                end
            end
        end
    finally
        for tmp in temp_gctxs
            unsafe_destroy!(tmp)
        end
    end
    return NTuple{N,CUdevResource}(results)
end

split_sm_resources(sm_counts::Tuple; dev::CuDevice=device(), kwargs...) =
    split_sm_resources(dev, sm_counts; kwargs...)

"""
    split_green_contexts(dev::CuDevice, sm_counts::NTuple{N,Integer};
                         min_count=nothing, flags=0, backfill=false,
                         ctx_flags=GREEN_CTX_DEFAULT_STREAM) -> NTuple{N,CuGreenContext}

Convenience wrapper combining [`split_sm_resources`](@ref) and [`CuGreenContext`](@ref) to
produce `N` strictly disjoint green contexts on `dev`.
"""
function split_green_contexts(dev::CuDevice, sm_counts::NTuple{N,Integer};
                              min_count::Union{Nothing,Integer}=nothing,
                              flags::Integer=0, backfill::Bool=false,
                              ctx_flags::Union{Integer,CUgreenCtxCreate_flags}=GREEN_CTX_DEFAULT_STREAM) where {N}
    resources = split_sm_resources(dev, sm_counts; min_count, flags, backfill)
    gctxs = Vector{CuGreenContext}(undef, N)
    created = 0
    try
        for i in 1:N
            gctxs[i] = CuGreenContext(dev, resources[i]; flags=ctx_flags)
            created = i
        end
    catch
        for i in 1:created
            unsafe_destroy!(gctxs[i])
        end
        rethrow()
    end
    return NTuple{N,CuGreenContext}(gctxs)
end

split_green_contexts(sm_counts::Tuple; dev::CuDevice=device(), kwargs...) =
    split_green_contexts(dev, sm_counts; kwargs...)

# Predict concurrent overlap runtime for an aligned `(n_compute, n_hbm)` SM split on a
# device with `total_sms` SMs. `hbm_min_frac` is the HBM bandwidth saturation knee (~0.35
# on Hopper/Blackwell, ~0.30 on Turing); `hbm_compute_frac` is the SM-scaling share of the
# HBM branch (~0.25 for real PDE stencils/TKE/thermo, 0.0 for pure STREAM copies).
function predict_green_ctx_overlap(total_sms::Int, n_compute::Int, n_hbm::Int,
                                   t_compute::Float64, t_hbm::Float64;
                                   hbm_min_frac::Float64=0.35,
                                   hbm_compute_frac::Float64=0.25,
                                   hbm_contention::Float64=1.03,
                                   overhead_est::Float64=0.0)
    f_c = n_compute / total_sms
    f_h = n_hbm / total_sms
    bw_sat = f_h >= hbm_min_frac ? min(1.0, 0.97 + 0.03 * (f_h - hbm_min_frac) / 0.15) :
                                   0.97 * (f_h / hbm_min_frac)
    lat_share = min(0.25, hbm_compute_frac)
    bw_term = (1.0 - lat_share) * hbm_contention / bw_sat + lat_share / f_h
    t_h_eff = t_hbm * max(bw_term, hbm_compute_frac / f_h)
    return max(t_compute / f_c, t_h_eff) + overhead_est
end

"""
    auto_sm_split(total_sms::Int, gran::Int, t_compute_est::Real, t_hbm_est::Real;
                  hbm_min_frac=0.35, hbm_compute_frac=0.25, hbm_contention=1.03,
                  overhead_est=0.0, min_gain_frac=0.01) -> Union{Nothing,Tuple{Int,Int}}
    auto_sm_split(dev::CuDevice, t_compute_est::Real, t_hbm_est::Real;
                  hbm_min_frac=0.35, flags=0, kwargs...) -> Union{Nothing,Tuple{Int,Int}}

Runtime SM-split selector for disjoint compute/SFU vs HBM [`CuGreenContext`](@ref) overlap.
Respects hardware SM partitioning granularity (`2` on `sm_75`, `8` on `sm_90`/`sm_100`),
automatically shifts between compute-heavy splits (e.g. `(88, 40)` on H100/H200, `(112, 48)`
on B200 under strict `0-ULP`) and balanced splits (e.g. `(72, 56)` / `(80, 80)` under
`div.full` / `C4_sfuDiet`), and returns `nothing` (`1.00×` serial fallback) whenever no
aligned split beats serial execution by at least `min_gain_frac` (zero-regression guarantee).
"""
function auto_sm_split(total_sms::Int, gran::Int, t_compute_est::Real, t_hbm_est::Real;
                       hbm_min_frac::Real=0.35, hbm_compute_frac::Real=0.25,
                       hbm_contention::Real=1.03, overhead_est::Real=0.0,
                       min_gain_frac::Real=0.01)
    usable = (total_sms ÷ gran) * gran
    t_c = Float64(t_compute_est); t_h = Float64(t_hbm_est)
    (t_c <= 0 || t_h <= 0 || usable < 2 * gran) && return nothing
    f_knee = Float64(hbm_min_frac); f_floor = 0.80 * f_knee
    α = clamp(Float64(hbm_compute_frac), 0.0, 1.0)
    best_t = (t_c + t_h) * (1.0 - Float64(min_gain_frac))
    best_split = nothing
    for n_c in gran:gran:(usable - gran)
        n_h = usable - n_c
        (n_h / total_sms < f_floor || n_c / total_sms < 0.20) && continue
        t_ov = predict_green_ctx_overlap(total_sms, n_c, n_h, t_c, t_h;
                                         hbm_min_frac=f_knee, hbm_compute_frac=α,
                                         hbm_contention=Float64(hbm_contention),
                                         overhead_est=Float64(overhead_est))
        if t_ov < best_t
            best_t = t_ov; best_split = (n_c, n_h)
        end
    end
    return best_split
end

function auto_sm_split(dev::CuDevice, t_compute_est::Real, t_hbm_est::Real;
                       hbm_min_frac::Real=0.35, flags::Integer=0, kwargs...)
    info = sm_partition_granularity(dev; flags)
    return auto_sm_split(info.sm_count, info.granularity, t_compute_est, t_hbm_est;
                         hbm_min_frac, kwargs...)
end

auto_sm_split(t_compute_est::Real, t_hbm_est::Real; dev::CuDevice=device(), kwargs...) =
    auto_sm_split(dev, t_compute_est, t_hbm_est; kwargs...)
