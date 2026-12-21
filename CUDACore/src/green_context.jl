# High-level Green Context fork-join orchestration (eager & cross-GreenCtx CUDA Graph capture)

export green_ctx_fork_join!, AutoTuneGreenContext, retune!
@public active_split, is_overlap_active, calibrate!

struct ForkJoinEvents
    fork::CuEvent
    join_a::CuEvent
    join_b::CuEvent
end

const _fork_join_events = Dict{CuContext,ForkJoinEvents}()
const _fork_join_events_lock = Threads.SpinLock()

function _get_fork_join_events(ctx::CuContext)
    @lock _fork_join_events_lock begin
        get!(_fork_join_events, ctx) do
            context!(ctx) do
                relaxed_capture_mode() do
                    ForkJoinEvents(CuEvent(EVENT_DISABLE_TIMING),
                                   CuEvent(EVENT_DISABLE_TIMING),
                                   CuEvent(EVENT_DISABLE_TIMING))
                end
            end
        end
    end
end

"""
    green_ctx_fork_join!(stream_parent::CuStream, stream_a::CuStream, stream_b::CuStream,
                         fn_a, fn_b; events=nothing)

Fork execution from `stream_parent` onto two concurrent streams `stream_a` and `stream_b`
(typically created on disjoint [`CuGreenContext`](@ref) SM partitions), invoke `fn_a()` on
`stream_a` and `fn_b()` on `stream_b`, and join both branches back onto `stream_parent`
using `CuEvent(EVENT_DISABLE_TIMING)` dependencies.

Works seamlessly in **both**:
1. **Eager mode** (outside graph capture): suppresses false inter-sibling `Managed` stream
   handoffs on shared read-only arrays so `fn_a` and `fn_b` truly overlap on hardware, then
   re-parents shared allocations onto `stream_parent` after the join for full memory safety.
2. **CUDA Graph capture mode** (inside `CUDA.capture` / `CUDA.capture!`): records the
   fork/join events and routes `fn_a` / `fn_b` onto `stream_a` / `stream_b` under the active
   capture ID so a single `CuGraph` captures both disjoint Green Context partitions with
   `shared_SMs == 0`.

The caller guarantees that `fn_a` and `fn_b` write to disjoint memory regions (they may
freely share read-only inputs). Returns `(ret_a, ret_b)`.
"""
function green_ctx_fork_join!(stream_parent::CuStream, stream_a::CuStream, stream_b::CuStream,
                              fn_a::FA, fn_b::FB;
                              events::Union{Nothing,Tuple{CuEvent,CuEvent,CuEvent}}=nothing) where {FA,FB}
    tls = task_local_state!()
    ctx = tls.context
    devidx = deviceid(tls.device) + 1

    ev_fork, ev_join_a, ev_join_b = if events === nothing
        cached = _get_fork_join_events(ctx)
        cached.fork, cached.join_a, cached.join_b
    else
        events
    end

    scope = current_capture_scope()
    if scope !== nothing || is_capturing(stream_parent)
        return _fork_join_captured!(tls, devidx, scope, stream_parent, stream_a, stream_b,
                                    ev_fork, ev_join_a, ev_join_b, fn_a, fn_b)
    else
        return _fork_join_eager!(tls, devidx, ctx, stream_parent, stream_a, stream_b,
                                 ev_fork, ev_join_a, ev_join_b, fn_a, fn_b)
    end
end

function _fork_join_captured!(tls::TaskLocalState, devidx::Int,
                              scope::Union{Nothing,CaptureScope},
                              stream_parent::CuStream, stream_a::CuStream, stream_b::CuStream,
                              ev_fork::CuEvent, ev_join_a::CuEvent, ev_join_b::CuEvent,
                              fn_a::FA, fn_b::FB) where {FA,FB}
    # Fork: recording on `stream_parent` and waiting on `stream_a`/`stream_b` automatically
    # brings both green-context streams into the active graph capture under the same capture ID.
    cuEventRecord(ev_fork, stream_parent)
    stream_a != stream_parent && cuStreamWaitEvent(stream_a, ev_fork, 0)
    stream_b != stream_parent && cuStreamWaitEvent(stream_b, ev_fork, 0)

    old_task_stream = tls.streams[devidx]
    old_scope_stream = scope === nothing ? nothing : scope.stream
    local ret_a, ret_b
    try
        if scope !== nothing
            scope.stream = stream_a
        end
        tls.streams[devidx] = stream_a
        ret_a = fn_a()

        if scope !== nothing
            scope.stream = stream_b
        end
        tls.streams[devidx] = stream_b
        ret_b = fn_b()
    finally
        if scope !== nothing && old_scope_stream !== nothing
            scope.stream = old_scope_stream
        end
        tls.streams[devidx] = old_task_stream
    end

    # Join both branches back onto `stream_parent` before capture ends.
    if stream_a != stream_parent
        cuEventRecord(ev_join_a, stream_a)
        cuStreamWaitEvent(stream_parent, ev_join_a, 0)
    end
    if stream_b != stream_parent
        cuEventRecord(ev_join_b, stream_b)
        cuStreamWaitEvent(stream_parent, ev_join_b, 0)
    end

    return (ret_a, ret_b)
end

function _fork_join_eager!(tls::TaskLocalState, devidx::Int, ctx::CuContext,
                           stream_parent::CuStream, stream_a::CuStream, stream_b::CuStream,
                           ev_fork::CuEvent, ev_join_a::CuEvent, ev_join_b::CuEvent,
                           fn_a::FA, fn_b::FB) where {FA,FB}
    # Fork with tracked events so `is_ordered(managed, stream_a/b)` recognizes prior work on `stream_parent`.
    record(ev_fork, stream_parent)
    stream_a != stream_parent && wait(ev_fork, stream_a)
    stream_b != stream_parent && wait(ev_fork, stream_b)

    bind!(stream_a)
    bind!(stream_b)

    old_fork = tls.concurrent_fork
    shared = old_fork === nothing ? empty!(tls.fork_shared) : Any[]
    old_stream = tls.streams[devidx]
    tls.concurrent_fork = ConcurrentFork(stream_parent, stream_a, stream_b, shared)

    local ret_a, ret_b
    try
        tls.streams[devidx] = stream_a
        ret_a = fn_a()

        tls.streams[devidx] = stream_b
        ret_b = fn_b()
    finally
        tls.concurrent_fork = old_fork
        tls.streams[devidx] = old_stream

        # Always join onto `stream_parent` so any submitted work on `stream_a`/`stream_b`
        # is ordered before subsequent operations or host synchronization on `stream_parent`.
        if stream_a != stream_parent
            record(ev_join_a, stream_a)
            wait(ev_join_a, stream_parent)
        end
        if stream_b != stream_parent
            record(ev_join_b, stream_b)
            wait(ev_join_b, stream_parent)
        end

        # Re-parent shared read-only allocations touched by both siblings onto `stream_parent`,
        # which now waits for both `stream_a` and `stream_b`.
        if !isempty(shared)
            parent_gen = generation(stream_parent)
            parent_epoch = stream_epoch(stream_parent)
            for m in shared
                managed = m::Managed
                Base.@lock managed.lock begin
                    if managed.stream === stream_a || managed.stream === stream_b
                        managed.stream = stream_parent
                        managed.stream_ctx = ctx
                        managed.generation = parent_gen
                        managed.epoch = parent_epoch
                        managed.dirty = true
                        managed.waiting = true
                    end
                end
            end
            empty!(shared)
        end
    end

    return (ret_a, ret_b)
end

#####
##### Dynamic-Split AutoTuneGreenContext (Zero-Regression Adaptive Orchestrator)
#####

"""
    AutoTuneGreenContext(dev::CuDevice=device();
                         t_compute_est=nothing, t_hbm_est=nothing,
                         hbm_min_frac=0.35, hbm_compute_frac=0.25,
                         hbm_contention=1.03, overhead_ms=0.105,
                         min_gain_frac=0.01, flags=0,
                         ctx_flags=GREEN_CTX_DEFAULT_STREAM)

Self-tuning [`CuGreenContext`](@ref) pair manager for dynamic compute-vs-HBM overlap.
Uses [`auto_sm_split`](@ref) to pick the optimal architecture-aligned `(n_compute, n_hbm)`
SM partition whenever `retune!` or `calibrate!` is called, and automatically falls back to
serial full-GPU execution (`active_split === nothing`, `1.00×` worst-case guarantee) when
no aligned partition beats serial runtime.

When `retune!` leaves the chosen split unchanged, existing `CuGreenContext`s and `CuStream`s
are reused in place (returning `false`), preserving captured CUDA Graphs with zero overhead.
When the optimal split changes (e.g. storm spin-up or precision-mode switch), `retune!`
rebuilds the disjoint green contexts cleanly and returns `true` so callers can recapture.
"""
mutable struct AutoTuneGreenContext
    const dev::CuDevice
    const total_sms::Int
    const granularity::Int
    active_split::Union{Nothing,Tuple{Int,Int}}
    gctx_compute::Union{Nothing,CuGreenContext}
    gctx_hbm::Union{Nothing,CuGreenContext}
    stream_compute::Union{Nothing,CuStream}
    stream_hbm::Union{Nothing,CuStream}
    hbm_min_frac::Float64
    hbm_compute_frac::Float64
    hbm_contention::Float64
    overhead_ms::Float64
    min_gain_frac::Float64
    const flags::Int
    const ctx_flags::CUgreenCtxCreate_flags
    last_t_compute_ms::Float64
    last_t_hbm_ms::Float64
    retune_count::Int

    function AutoTuneGreenContext(dev::CuDevice=device();
                                  t_compute_est::Union{Nothing,Real}=nothing,
                                  t_hbm_est::Union{Nothing,Real}=nothing,
                                  hbm_min_frac::Real=0.35,
                                  hbm_compute_frac::Real=0.25,
                                  hbm_contention::Real=1.03,
                                  overhead_ms::Real=0.105,
                                  min_gain_frac::Real=0.01,
                                  flags::Integer=0,
                                  ctx_flags::CUgreenCtxCreate_flags=GREEN_CTX_DEFAULT_STREAM)
        info = sm_partition_granularity(dev; flags)
        agctx = new(dev, info.sm_count, info.granularity,
                    nothing, nothing, nothing, nothing, nothing,
                    Float64(hbm_min_frac), Float64(hbm_compute_frac),
                    Float64(hbm_contention), Float64(overhead_ms),
                    Float64(min_gain_frac), Int(flags), ctx_flags,
                    NaN, NaN, 0)
        if t_compute_est !== nothing && t_hbm_est !== nothing
            retune!(agctx, t_compute_est, t_hbm_est)
        end
        return agctx
    end
end

active_split(agctx::AutoTuneGreenContext) = agctx.active_split
is_overlap_active(agctx::AutoTuneGreenContext) = agctx.active_split !== nothing

function _teardown_green_contexts!(agctx::AutoTuneGreenContext)
    if agctx.stream_compute !== nothing
        unsafe_destroy!(agctx.stream_compute)
        agctx.stream_compute = nothing
    end
    if agctx.stream_hbm !== nothing
        unsafe_destroy!(agctx.stream_hbm)
        agctx.stream_hbm = nothing
    end
    if agctx.gctx_compute !== nothing
        unsafe_destroy!(agctx.gctx_compute)
        agctx.gctx_compute = nothing
    end
    if agctx.gctx_hbm !== nothing
        unsafe_destroy!(agctx.gctx_hbm)
        agctx.gctx_hbm = nothing
    end
    agctx.active_split = nothing
    return nothing
end

unsafe_destroy!(agctx::AutoTuneGreenContext) = _teardown_green_contexts!(agctx)

"""
    retune!(agctx::AutoTuneGreenContext, t_compute_est::Real, t_hbm_est::Real) -> Bool

Re-evaluate the optimal aligned SM split for `(t_compute_est, t_hbm_est)` via
[`auto_sm_split`](@ref). Returns `true` if the active partition changed (signaling callers
to recapture any cached CUDA Graph) and `false` if the current partition (or serial
fallback) remains optimal with zero reallocation.
"""
function retune!(agctx::AutoTuneGreenContext, t_compute_est::Real, t_hbm_est::Real)
    agctx.last_t_compute_ms = Float64(t_compute_est)
    agctx.last_t_hbm_ms = Float64(t_hbm_est)
    target = auto_sm_split(agctx.total_sms, agctx.granularity, t_compute_est, t_hbm_est;
                           hbm_min_frac=agctx.hbm_min_frac,
                           hbm_compute_frac=agctx.hbm_compute_frac,
                           hbm_contention=agctx.hbm_contention,
                           overhead_est=agctx.overhead_ms,
                           min_gain_frac=agctx.min_gain_frac)
    target == agctx.active_split && return false

    _teardown_green_contexts!(agctx)
    if target !== nothing
        gc_c, gc_h = split_green_contexts(agctx.dev, target;
                                          flags=agctx.flags, ctx_flags=agctx.ctx_flags)
        s_c = nothing
        s_h = nothing
        try
            s_c = CuStream(gc_c)
            s_h = CuStream(gc_h)
            agctx.gctx_compute = gc_c
            agctx.gctx_hbm = gc_h
            agctx.stream_compute = s_c
            agctx.stream_hbm = s_h
            agctx.active_split = (sm_count(gc_c), sm_count(gc_h))
        catch
            s_c !== nothing && unsafe_destroy!(s_c)
            s_h !== nothing && unsafe_destroy!(s_h)
            unsafe_destroy!(gc_c)
            unsafe_destroy!(gc_h)
            rethrow()
        end
    end
    agctx.retune_count += 1
    return true
end

"""
    calibrate!(agctx::AutoTuneGreenContext, stream_parent::CuStream,
               fn_compute, fn_hbm; warmup=1, reps=3) -> Bool

Measure solo full-GPU execution times of `fn_compute()` and `fn_hbm()` on `stream_parent`
using `CuEvent` timing, then invoke [`retune!`](@ref) with the observed timings.
"""
function calibrate!(agctx::AutoTuneGreenContext, stream_parent::CuStream,
                    fn_compute::FC, fn_hbm::FH; warmup::Int=1, reps::Int=3) where {FC,FH}
    is_capturing(stream_parent) &&
        throw(CaptureError("cannot calibrate AutoTuneGreenContext during stream capture"))
    ev0 = CuEvent(); ev1 = CuEvent()
    stream!(stream_parent) do
        for _ in 1:warmup
            fn_compute(); fn_hbm()
        end
    end
    synchronize(stream_parent)

    t_c_sum = 0.0; t_h_sum = 0.0
    for _ in 1:reps
        record(ev0, stream_parent)
        stream!(stream_parent) do; fn_compute(); end
        record(ev1, stream_parent)
        synchronize(ev1)
        t_c_sum += elapsed(ev0, ev1) * 1e3

        record(ev0, stream_parent)
        stream!(stream_parent) do; fn_hbm(); end
        record(ev1, stream_parent)
        synchronize(ev1)
        t_h_sum += elapsed(ev0, ev1) * 1e3
    end
    return retune!(agctx, t_c_sum / reps, t_h_sum / reps)
end

"""
    green_ctx_fork_join!(agctx::AutoTuneGreenContext, stream_parent::CuStream,
                         fn_compute, fn_hbm; events=nothing)

Execute `fn_compute()` and `fn_hbm()` concurrently across `agctx`'s tuned disjoint
[`CuGreenContext`](@ref) streams when `is_overlap_active(agctx)` is `true`, or fall back
seamlessly to serial full-GPU execution on `stream_parent` (`1.00×` worst-case guarantee)
when `active_split(agctx) === nothing`.
"""
function green_ctx_fork_join!(agctx::AutoTuneGreenContext, stream_parent::CuStream,
                              fn_compute::FC, fn_hbm::FH;
                              events::Union{Nothing,Tuple{CuEvent,CuEvent,CuEvent}}=nothing) where {FC,FH}
    if agctx.active_split === nothing
        tls = task_local_state!()
        devidx = deviceid(tls.device) + 1
        scope = current_capture_scope()
        old_stream = tls.streams[devidx]
        old_scope_stream = scope === nothing ? nothing : scope.stream
        if scope !== nothing
            scope.stream = stream_parent
        end
        tls.streams[devidx] = stream_parent
        try
            ret_a = fn_compute()
            ret_b = fn_hbm()
            return (ret_a, ret_b)
        finally
            if scope !== nothing && old_scope_stream !== nothing
                scope.stream = old_scope_stream
            end
            tls.streams[devidx] = old_stream
        end
    end
    return green_ctx_fork_join!(stream_parent, agctx.stream_compute::CuStream,
                                agctx.stream_hbm::CuStream, fn_compute, fn_hbm; events)
end

function Base.show(io::IO, agctx::AutoTuneGreenContext)
    print(io, "AutoTuneGreenContext(", agctx.dev, ", ")
    if agctx.active_split === nothing
        print(io, "fallback=serial 1.00×")
    else
        print(io, "split=", agctx.active_split, "/", agctx.total_sms, " SMs")
    end
    print(io, ", gran=", agctx.granularity, ", retunes=", agctx.retune_count, ")")
end
