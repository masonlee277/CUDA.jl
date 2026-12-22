using Random

# run `f` in a task on thread `tid`
function on_thread(f, tid)
    task = Task(f)
    task.sticky = true
    ccall(:jl_set_task_tid, Cint, (Any, Cint), task, tid-1)
    schedule(task)
    return task
end

@testset "capture and launch" begin
    a = CUDA.zeros(Int, 4)
    a .+= 1     # compile outside of the capture
    @test !is_capturing()

    graph = capture() do
        @test is_capturing()
        a .+= 1
    end
    @test !is_capturing()
    @test Array(a) == fill(1, 4)    # capturing doesn't execute anything

    exec = instantiate(graph)
    launch(exec)
    @test Array(a) == fill(2, 4)
    exec()
    exec()
    @test Array(a) == fill(4, 4)

    @test sprint(show, MIME"text/plain"(), graph) == "CuGraph with 1 node: 1 kernel"
    @test occursin("digraph", sprint(show, MIME"text/vnd.graphviz"(), graph))

    # the first launch of a graph can be made faster by uploading it
    exec = instantiate(graph)
    upload(exec)
    exec()
    @test Array(a) == fill(5, 4)
end

@testset "empty graphs" begin
    @test length(CuGraph()) == 0
    @test isempty(CUDA.nodes(capture(() -> nothing)))
end

@testset "update" begin
    a = CUDA.zeros(Int, 4)
    b = CUDA.zeros(Int, 4)
    a .+= 1
    exec = instantiate(capture(() -> a .+= 1))

    @test update(exec, capture(() -> b .+= 2))
    exec()
    @test Array(a) == fill(1, 4)
    @test Array(b) == fill(2, 4)

    # a graph with different operations can't be used
    @test !update(exec, capture(() -> (b .+= 1; b .+= 1)); throw_error=false)
    @test_throws ErrorException update(exec, capture(() -> (b .+= 1; b .+= 1)))
end

@testset "memory is kept alive" begin
    x = CUDA.ones(Float32, 1024)
    y = CUDA.zeros(Float32, 1024)
    y .+= x
    exec = instantiate(capture(() -> y .+= x))

    # freeing the input, and allocating new memory that could reuse it, doesn't affect the
    # graph. the executable graph also doesn't need the graph to be kept around.
    CUDA.unsafe_free!(x)
    x = nothing
    GC.gc(true)
    z = CUDA.fill(42f0, 1024)
    exec()
    exec()
    @test Array(y) == fill(3f0, 1024)
    @test Array(z) == fill(42f0, 1024)

    # neither do views or wrapped arrays
    p = CUDA.ones(Float32, 2048)
    v = view(p, 1025:2048)
    w = unsafe_wrap(CuArray, fill(2f0, 1024))
    kernel(y, v, w) = (i = threadIdx().x; y[i] += v[i] + w[i]; nothing)
    @cuda threads=1024 kernel(y, v, w)
    exec = instantiate(capture(() -> @cuda threads=1024 kernel(y, v, w)))
    p = v = w = nothing
    GC.gc(true)
    CUDA.fill(0f0, 2048)
    exec()
    @test Array(y) == fill(9f0, 1024)
end

@testset "allocations" begin
    x = CUDA.ones(Float32, 1024)
    y = x .+ 1
    local z
    exec = instantiate(capture() do
        z = x .+ 1          # memory is allocated outside of the graph
        y .= 2 .* z
    end)
    @test size(z) == (1024,)

    # free the garbage of earlier tests first, as collecting it during the loop would lower
    # the memory usage
    CUDA.reclaim()
    used = CUDA.used_memory()
    allocation = z.data[]
    for i in 1:10
        x .= i
        exec()
        # the allocated memory is reused, and overwritten by every launch
        @test z.data[] === allocation
        @test Array(z) == fill(Float32(i + 1), 1024)
        @test Array(y) == fill(Float32(2(i + 1)), 1024)
    end
    # Physical pool accounting is unavailable with JULIA_CUDA_MEMORY_POOL=none.
    if used !== missing
        @test CUDA.used_memory() == used
    end

    # memory allocated during capture can be used right away
    local w
    graph = capture(() -> w = CUDA.zeros(Float32, 4))
    copyto!(w, Float32[1, 2, 3, 4])
    @test Array(w) == [1, 2, 3, 4]
end

@testset "garbage collection during capture" begin
    # garbage that was last used on various streams, using various kinds of memory
    function garbage(M, s)
        stream!(s) do
            fill!(CuArray{Float32,1,M}(undef, 1024), 1)
        end
        return
    end

    x = CUDA.zeros(Float32, 1)
    x .+= 1
    for M in (CUDA.DeviceMemory, CUDA.UnifiedMemory, CUDA.HostMemory),
        s in (stream(), CuStream())
        garbage(M, s)
        synchronize(s)
        graph = capture() do
            x .+= 1
            GC.gc(true)
            x .+= 1
        end
        exec = instantiate(graph)
        exec()
        @test Array(x) == [3f0]
        x .= 1
    end
end

@testset "unsupported operations" begin
    a = CUDA.zeros(Int, 4)
    a .+= 1

    # waiting for the GPU
    @test_throws CaptureError capture(() -> Array(a))
    @test_throws CaptureError capture(() -> synchronize())
    @test_throws CaptureError capture(() -> device_synchronize())
    @test_throws CaptureError capture(() -> copyto!(zeros(Int, 4), a))
    @test !is_capturing()

    # those failures can be ignored
    @test capture(() -> Array(a); throw_error=false) === nothing
    @test !is_capturing()
    event = CuEvent()
    @test capture(() -> (record(event); synchronize(event)); throw_error=false) === nothing
    @test !is_capturing()

    # copying unified or host memory, which the CPU would read before the graph executes
    for M in (CUDA.UnifiedMemory, CUDA.HostMemory)
        b = CuArray{Int,1,M}(undef, 4)
        @test_throws CaptureError capture(() -> Array(b))
        @test_throws CaptureError capture(() -> copyto!(zeros(Int, 4), b))
    end
    @test !is_capturing()

    # copying to host memory that the graph can't keep alive
    pinned = CUDA.pin(zeros(Int, 4))
    @test_throws CaptureError capture(() -> copyto!(pinned, a))

    # other errors are always reported
    @test_throws ArgumentError capture(() -> throw(ArgumentError("oops")); throw_error=false)
    @test !is_capturing()

    # arrays from an allocation cache would be reused when the cache's scope ends
    cache = GPUArrays.AllocCache()
    GPUArrays.@cached cache begin
        b = CUDA.zeros(Int, 4)
        @test_throws CaptureError capture(() -> b .+= 1)
        @test_throws CaptureError capture(() -> view(b, 1:2) .+= 1)
        @test_throws CaptureError capture(() -> reinterpret(UInt, b) .+= 1)
    end
    # including derived arrays that outlive the scope, whose memory the cache will hand out
    c = GPUArrays.@cached cache view(CUDA.zeros(Int, 4), 1:2)
    @test_throws CaptureError capture(() -> c .+= 1)
    GPUArrays.unsafe_free!(cache)
    graph = capture(() -> c .+= 1)
    @test graph isa CuGraph

    # the stream is still usable
    a .+= 1
    @test Array(a) == fill(2, 4)
end

@testset "copies from the CPU" begin
    a = CUDA.zeros(Float32, 4)
    h = Float32[1, 2, 3, 4]
    exec = instantiate(capture(() -> copyto!(a, h)))

    # data is copied when capturing
    h .= 0
    exec()
    @test Array(a) == [1, 2, 3, 4]

    # also from pinned memory
    h = CUDA.pin(Float32[5, 6, 7, 8])
    exec = instantiate(capture(() -> copyto!(a, h)))
    h .= 0
    exec()
    @test Array(a) == [5, 6, 7, 8]

    # to use host memory when launching a graph, use arrays backed by host memory
    h = CuArray{Float32,1,CUDA.HostMemory}([1, 2, 3, 4])
    exec = instantiate(capture(() -> copyto!(a, h)))
    h .= 9
    exec()
    @test Array(a) == fill(9, 4)
    exec = instantiate(capture(() -> copyto!(h, a .+ 1)))
    exec()
    synchronize()
    @test Array(h) == fill(10, 4)
end

@testset "multitasking" begin
    a = CUDA.zeros(Float32, 1024)
    b = CUDA.zeros(Float32, 1024)
    a .+= 1
    exec = instantiate(capture(() -> a .+= 1))

    # launching a graph synchronizes with other tasks like other operations do
    for i in 1:10
        @sync begin
            Threads.@spawn begin
                exec()
            end
        end
        b .+= a
    end
    @test Array(a) == fill(11f0, 1024)
    @test Array(b) == fill(sum(2:11), 1024)
end

@testset "unrelated tasks during capture" begin
    a = CUDA.zeros(Float32, 16)
    a .+= 1
    synchronize()

    # tasks that run on the capturing thread while the capturing task waits
    ops = [() -> CUDA.zeros(Float32, 1024),
           () -> synchronize(),
           () -> Array(CUDA.ones(Float32, 16)),
           () -> CUDA.unsafe_free!(CUDA.zeros(Float32, 1024))]
    for op in ops, yielder in (:sleep, :lock)
        a .= 1
        lk = ReentrantLock()
        started = Base.Event()
        other = @async begin
            lock(lk) do
                notify(started)
                yield()
                op()
            end
        end
        wait(started)
        graph = capture() do
            a .+= 1
            if yielder === :sleep
                sleep(0.01)
                wait(other)
            else
                # a contended lock, like the lock of memory that another task is using
                lock(() -> nothing, lk)
            end
            a .+= 1
        end
        @test (fetch(other); true)
        instantiate(graph)()
        @test Array(a) == fill(3f0, 16)
    end
end

@testset "capture streams" begin
    # operations are captured on a dedicated stream, which is the task's stream while
    # capturing, also when capturing fails
    s = stream()
    capturing_stream = Ref{CuStream}()
    capture(() -> capturing_stream[] = stream())
    @test capturing_stream[] != s
    @test stream() === s
    @test_throws ErrorException capture(() -> error("oops"))
    @test stream() === s
    @test !is_capturing(s)
    @test_throws CaptureError capture(() -> synchronize())
    @test stream() === s

    # concurrent captures use different streams
    streams = Channel{CuStream}(Inf)
    capture() do
        put!(streams, stream())
        wait(@async capture() do
            put!(streams, stream())
        end)
    end
    close(streams)
    @test allunique(collect(streams))
end

@testset "capturing on a specific stream" begin
    s = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    t = stream()
    a = CUDA.zeros(Float32, 4)
    a .+= 1
    graph = capture(; stream=s) do
        @test stream() === s
        @test is_capturing(s)
        a .+= 1
    end
    @test stream() === t
    @test !is_capturing(s)
    instantiate(graph)()
    @test Array(a) == fill(2f0, 4)

    if CUDA.driver_version() >= v"12.3"
        graph = CuGraph()
        capture!(graph; stream=s) do
            @test stream() === s
            a .+= 1
        end
        instantiate(graph)()
        @test Array(a) == fill(3f0, 4)
    end

    # the task's stream is restored when capturing fails
    @test_throws ErrorException capture(() -> error("oops"); stream=s)
    @test stream() === t
    @test !is_capturing(s)

    # only ordinary non-blocking streams can be used
    @test_throws ArgumentError capture(() -> nothing; stream=CuStream())
    @test_throws ArgumentError capture(() -> nothing; stream=CUDA.default_stream())
    @test_throws ArgumentError capture(() -> nothing; stream=t)

    # by one capture at a time
    @test_throws ArgumentError capture(; stream=s) do
        capture(() -> nothing; stream=s)
    end
    @test_throws ArgumentError capture() do
        capture(() -> nothing; stream=CuStream(; flags=CUDA.STREAM_NON_BLOCKING))
    end
    other = Ref{Any}()
    capture(; stream=s) do
        other[] = fetch(@async try
            capture(() -> nothing; stream=s)
        catch err
            err
        end)
    end
    @test other[] isa ArgumentError
    @test !is_capturing(s)

    # also not when it was used by an earlier capture
    local pooled
    capture(() -> (pooled = stream()))
    go = Base.Event()
    explicit = @async capture(() -> wait(go); stream=pooled)
    yield()
    capture() do
        @test stream() != pooled
    end
    notify(go)
    wait(explicit)
    graph = capture(() -> a .+= 1; stream=s)
    instantiate(graph)()
    @test Array(a) == fill(4f0, 4)

    # other tasks can use memory that was last used on the stream before capturing on it
    for (use, expected) in ((x -> Array(x), 1f0), (x -> Array(x .+ 1), 2f0))
        x = CUDA.zeros(Float32, 1 << 16)
        stream!(s) do
            x .+= 1
        end
        go = Base.Event()
        other = @async (wait(go); use(x))
        capture(; stream=s) do
            notify(go)
            wait(other)
        end
        @test fetch(other) == fill(expected, 1 << 16)

        # but the capture itself can't wait for it, as it may have captured uses of it
        @test_throws CaptureError capture(; stream=s) do
            x .+= 1
            Array(x)
        end
    end
end

@testset "using memory from a capturing task" begin
    # a task produces an array, and then captures unrelated work, while other tasks use the
    # array it produced
    a = CUDA.zeros(Float32, 16)
    a .+= 1
    uses = [x -> Array(x),
            x -> Array(x .+ 1),
            x -> CUDA.unsafe_free!(x)]
    # run the other task on the same thread, and on another one (if possible)
    spawners = Any[f -> @async f()]
    if Threads.nthreads() > 1
        push!(spawners, f -> on_thread(f, Threads.threadid() % Threads.nthreads() + 1))
    end
    for use in uses, spawn in spawners
        a .= 1
        x = CUDA.zeros(Float32, 1 << 16)
        x .+= 1
        go = Base.Event()
        other = spawn(() -> (wait(go); use(x)))
        graph = capture() do
            a .+= 1
            notify(go)
            wait(other)
            a .+= 1
        end
        result = fetch(other)
        result === nothing || @test all(>=(1f0), result)
        instantiate(graph)()
        @test Array(a) == fill(3f0, 16)
    end

    # memory allocated during capture can be used by other tasks, before and after
    # launching the graph
    local y
    graph = capture() do
        y = CUDA.ones(Float32, 16)
        y .+= 1
    end
    # (its contents are only initialized when the graph is launched)
    @test length(fetch(@async Array(y))) == 16
    instantiate(graph)()
    @test fetch(@async Array(y)) == fill(2f0, 16)
    @test Array(y) == fill(2f0, 16)
end

@testset "loading code during capture" begin
    # another task compiles and loads a kernel while a graph is being captured
    a = CUDA.zeros(Float32, 16)
    a .+= 1
    fresh_kernel(x) = (x[threadIdx().x] += 41; nothing)
    b = CUDA.ones(Float32, 16)
    go = Base.Event()
    other = @async begin
        wait(go)
        @cuda threads=16 fresh_kernel(b)
        Array(b)
    end
    graph = capture() do
        a .+= 1
        notify(go)
        wait(other)
        a .+= 1
    end
    @test fetch(other) == fill(42f0, 16)
    instantiate(graph)()
    @test Array(a) == fill(3f0, 16)

    # a task spawned while capturing can load code after the capture has ended
    ptx = ".version 6.0\n.target sm_50\n.address_size 64\n.visible .entry k() { ret; }\n"
    go = Base.Event()
    local loader
    capture() do
        loader = @async (wait(go); CuModule(ptx))
    end
    notify(go)
    @test fetch(loader) isa CuModule

    # a capture that starts while loading code waits for the GPU fails instead of waiting
    gate, gpu_gate = gate_memory(open=true)
    gate_ptr = reinterpret(Ptr{UInt32}, pointer(gpu_gate))
    # (compiled beforehand, as loading code waits for the GPU)
    @cuda gate_kernel(gate_ptr, gate_timeout())
    synchronize()
    # (the loader releases retired resources before waiting, and under compute-sanitizer,
    #  destroying a stream that earlier tests left behind waits for the gate kernel)
    GC.gc(true)
    CUDA.reclaim()
    GC.@preserve gpu_gate begin
        gate[1] = 0
        busy = CuStream()
        with_watchdog() do
            @cuda stream=busy gate_kernel(gate_ptr, gate_timeout())
            loader = @async CuModule(ptx)
            # (the task only yields once it waits for the GPU)
            yield()
            @test !istaskdone(loader)
            @test_throws ErrorException capture(() -> nothing)
            unsafe_store!(pointer(gate), UInt32(1), :release)
            @test fetch(loader) isa CuModule
        end
        synchronize(busy)
        @test gate[2] == 0
    end
end

@testset "tasks spawned during capture" begin
    a = CUDA.zeros(Float32, 16)
    b = CUDA.zeros(Float32, 16)
    c = CUDA.zeros(Float32, 16)
    a .+= 1; b .+= a; c .= a .+ b; c .*= 2

    # operations of tasks spawned during capture are captured too, ordered like the tasks
    local y
    graph = capture() do
        a .+= 1
        @sync begin
            Threads.@spawn b .+= a
            Threads.@spawn begin
                y = CUDA.zeros(Float32, 16)
                y .+= 41
            end
        end
        c .= a .+ b
    end
    a .= 0; b .= 0; c .= 0
    exec = instantiate(graph)
    exec()
    @test Array(a) == fill(1f0, 16)
    @test Array(b) == fill(1f0, 16)
    @test Array(c) == fill(2f0, 16)
    @test Array(y) == fill(41f0, 16)
    exec()
    @test Array(c) == fill(5f0, 16)

    # also when the tasks hand over arrays, and spawn tasks themselves
    channel = Channel{CuArray{Float32,1}}(1)
    graph = capture() do
        @sync begin
            Threads.@spawn begin
                x = CUDA.ones(Float32, 16)
                x .*= 2
                put!(channel, x)
            end
            Threads.@spawn begin
                x = take!(channel)
                @sync Threads.@spawn c .= x .+ 1
            end
        end
    end
    c .= 0
    instantiate(graph)()
    @test Array(c) == fill(3f0, 16)

    # also when the tasks contend for the same memory
    graph = capture() do
        @sync for i in 1:8
            Threads.@spawn a .+= 1
        end
    end
    a .= 0
    instantiate(graph)()
    @test Array(a) == fill(8f0, 16)

    # tasks that performed operations need to finish before the capture ends
    submitted = Base.Event()
    go = Base.Event()
    local child
    @test_throws CaptureError capture() do
        child = Threads.@spawn begin
            b .+= 1
            notify(submitted)
            wait(go)
            b .+= 1
        end
        wait(submitted)
    end
    @test !is_capturing()
    notify(go)
    err = try wait(child); nothing catch err; err end
    @test err isa TaskFailedException && err.task.exception isa CaptureError

    # tasks spawned during capture that perform operations after it ended fail, without
    # performing those operations
    b .= 0
    go = Base.Event()
    graph = capture() do
        child = Threads.@spawn (wait(go); b .+= 1)
    end
    notify(go)
    err = try wait(child); nothing catch err; err end
    @test err isa TaskFailedException && err.task.exception isa CaptureError
    @test Array(b) == fill(0f0, 16)

    # also when using pointers and an explicit stream
    h = zeros(Float32, 16)
    ready = Base.Event()
    go = Base.Event()
    graph = capture() do
        child = Threads.@spawn begin
            s = stream()
            dst, src = pointer(h), pointer(b)
            notify(ready)
            wait(go)
            GC.@preserve h b unsafe_copyto!(dst, src, 16; stream=s, async=true)
        end
        wait(ready)
    end
    b .= 1
    notify(go)
    err = try wait(child); nothing catch err; err end
    @test err isa TaskFailedException && err.task.exception isa CaptureError
    synchronize()
    @test h == zeros(Float32, 16)
    child = nothing

    # tasks spawned during capture can only use the capture's stream, not, e.g., the stream
    # of another capture
    capturing = Base.Event()
    done = Base.Event()
    local other_stream
    other = @async capture() do
        other_stream = stream()
        notify(capturing)
        wait(done)
    end
    wait(capturing)
    noop() = nothing
    err = try
        capture() do
            fetch(Threads.@spawn @cuda stream=other_stream noop())
        end
        nothing
    catch err
        err
    end
    @test err isa TaskFailedException && err.task.exception isa CaptureError
    notify(done)
    @test length(fetch(other)) == 0
end

@testset "@captured" begin
    a = CUDA.zeros(Int, 1)
    function iteration(a, val)
        # custom kernel to force compilation on the first iteration
        function kernel(a, val)
            a[] += val
            return
        end
        @cuda kernel(a, val)
        return
    end

    for i in 1:3
        @captured iteration(a, i)
    end
    @test Array(a) == [6]
end

@testset "graphs and executable graphs keep memory alive independently" begin
    x = CUDA.ones(Float32, 4)
    y = CUDA.zeros(Float32, 4)
    y .+= x
    memory = x.data[]
    graph = capture() do
        y .+= x
        CUDA.unsafe_free!(x)
        GC.gc(true)
    end
    first_exec, second_exec = instantiate(graph), instantiate(graph)
    leases = Base.@atomic memory.leases

    # memory stays leased when destroying a graph fails
    @test_throws ErrorException CUDACore.release_now(graph; destroy=_ -> error("injected graph destroy failure"))
    @test (Base.@atomic memory.leases) == leases
    finalize(graph)
    CUDA.reclaim()
    z = CUDA.fill(42f0, 4)
    first_exec(); second_exec()
    @test Array(y) == fill(3f0, 4)
    @test Array(z) == fill(42f0, 4)

    @test_throws ErrorException CUDACore.release_now(first_exec; destroy=_ -> error("injected exec destroy failure"))
    @test (Base.@atomic memory.leases) == leases - 1
    finalize(first_exec)
    CUDA.reclaim()
    z = CUDA.fill(42f0, 4)
    second_exec()
    @test Array(y) == fill(4f0, 4)
    @test Array(z) == fill(42f0, 4)
    finalize(second_exec)
    CUDA.reclaim()
end

# (not inlined, so that the object doesn't end up in a GC root of the caller)
@noinline isalive(weak::WeakRef) = weak.value !== nothing

@testset "graphs keep wrapped memory alive" begin
    # (in a function, so that no temporaries keep the wrapped array alive)
    function check(M)
        owner = fill(2f0, 1024)
        weak = WeakRef(owner)
        wrapped = unsafe_wrap(CuArray{Float32,1,M}, owner)
        out = CUDA.zeros(Float32, 1024)
        out .= wrapped
        graph = capture() do
            out .= wrapped
            CUDA.unsafe_free!(wrapped)
        end
        exec = instantiate(graph)
        owner = wrapped = nothing
        GC.gc(true)
        CUDA.reclaim()
        @test isalive(weak)
        finalize(graph)
        CUDA.reclaim()
        GC.gc(true)
        @test isalive(weak)
        out .= 0
        exec()
        @test Array(out) == fill(2f0, 1024)

        # the last lease ends with the executable graph
        finalize(exec)
        CUDA.reclaim()
        GC.gc(true)
        @test !isalive(weak)
    end
    check(CUDA.HostMemory)
    CUDACore.supports_hmm(device()) && check(CUDA.UnifiedMemory)
end

@testset "recycled stream capturing a new generation" begin
    s = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    old = CUDA.ones(Float32, 4)
    memory = old.data[]
    lock(memory.lock) do
        CUDACore.take_ownership!(memory; stream=s)
    end
    synchronize(s)
    owner = @async nothing
    wait(owner)
    pool = [CUDACore.PooledStream(s, WeakRef(owner))]
    lock(CUDACore.stream_pool_lock) do
        @test CUDACore.claim_stream!(pool, current_task()) === s
    end
    y = CUDA.zeros(Float32, 4)
    y .+= 1
    graph = capture(; stream=s) do
        @test CUDACore.pending_work(memory) === nothing
        lock(CUDACore.stream_disposal_lock) do
            handle, _ = CUDACore.release_stream(s, memory.stream_ctx, memory.generation)
            @test handle == CUDACore.disposal_stream(context())
        end
        CUDA.unsafe_free!(old)
        GC.gc(true)
        y .+= 1
    end
    @test length(graph) == 1
    instantiate(graph)()
    @test Array(y) == fill(2f0, 4)
end

@testset "captured allocation provenance" begin
    allocated = Ref{CuArray{Float32,1}}()
    graph = capture() do
        allocated[] = CuArray{Float32}(undef, 16)
    end
    @test allocated[].data[].owned_allocation
    CUDA.unsafe_free!(allocated[])
    finalize(graph)
    CUDA.reclaim()
end

@testset "allocations owned by graph nodes" begin
    if CUDACore.driver_version() >= v"11.4" && CUDACore.memory_pools_supported(device())
        # Model a library allocating directly through CUDA while being captured, even
        # when CUDA.jl's own allocator is disabled.
        CUDA.reclaim()
        function graph_used()
            bytes = Ref{UInt64}()
            CUDACore.cuDeviceGetGraphMemAttribute(device(),
                CUDACore.CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT, bytes)
            bytes[]
        end
        before = graph_used()
        ptr = Ref{CUDACore.CUdeviceptr}()
        graph = capture() do
            CUDACore.cuMemAllocAsync(ptr, 4096, stream())
            CUDACore.cuMemsetD8Async(ptr[], 0x2a, 4096, stream())
        end
        exec = instantiate(graph)
        output = Vector{UInt8}(undef, 4096)
        for _ in 1:2
            exec()
            GC.@preserve output unsafe_copyto!(pointer(output),
                reinterpret(CuPtr{UInt8}, ptr[]), length(output))
            @test all(==(0x2a), output)
        end
        finalize(exec)
        finalize(graph)
        CUDA.reclaim()
        @test graph_used() <= before
    end
end

if CUDA.driver_version() >= v"12.3"
@testset "capture!" begin
    x = CUDA.zeros(Float32, 4)
    y = CUDA.zeros(Float32, 4)
    z = CUDA.zeros(Float32, 4)
    x .+= 1; y .+= 1; z .= x .+ y
    # compute-sanitizer misreports accesses by graphs that were captured into several times
    # to memory whose allocation hasn't been synchronized yet (#3347)
    synchronize()

    graph = CuGraph()
    a = capture!(graph) do
        x .+= 1
    end
    b = capture!(graph) do
        y .+= 2
    end
    @test a isa Vector{CuGraphNode}
    c = capture!(graph; after=[a; b]) do
        z .= x .+ y
    end
    @test length(graph) == 3

    exec = instantiate(graph)
    exec()
    @test Array(z) == fill(5f0, 4)

    # a failure leaves the graph intact
    @test_throws ErrorException capture!(graph) do
        z .+= 1
        error("oops")
    end
    @test length(graph) >= 3
end

@testset "add_dependency!" begin
    a = CUDA.zeros(Float32, 4)
    b = CUDA.zeros(Float32, 4)
    a .+= 1; b .+= 2; b .= 2 .* a
    synchronize()

    # without the dependency, nothing orders the write of `a` and the read of it
    graph = CuGraph()
    (write_a,) = capture!(() -> (a .+= 1), graph)
    (read_a,) = capture!(() -> (b .= 2 .* a), graph)
    CUDACore.add_dependency!(graph, write_a => read_a)
    launch(instantiate(graph))
    @test Array(b) == fill(4f0, 4)

    @test_throws CuError CUDACore.add_dependency!(graph, write_a => read_a)    # it exists already
    @test_throws "same graph" CUDACore.add_dependency!(CuGraph(), write_a => read_a)
    @test_throws "port" CUDACore.add_dependency!(graph, write_a => read_a; port=:start)
    if CUDA.driver_version() >= v"12.3"
        (independent,) = capture!(() -> (b .+= 0), graph; after=[read_a])
        CUDACore.add_dependency!(graph, write_a => independent; port=:launch_order)
        launch(instantiate(graph))
        @test Array(b) == fill(6f0, 4)
    end
end

@testset "conditional nodes" begin
    function halve_until!(unfinished, x, counter, limit)
        x[1] /= 2
        counter[1] += 1
        set_condition!(unfinished, x[1] > limit)
        return
    end
    function choose!(is_odd, counter)
        set_condition!(is_odd, isodd(counter[1]))
        return
    end

    x = CuArray([100f0])
    counter = CUDA.zeros(Int, 1)
    odd = CUDA.zeros(Int, 1)

    graph = CuGraph()
    unfinished = CuGraphCondition(graph; default=true)
    is_odd = CuGraphCondition(graph)
    loop = capture_while!(graph, unfinished) do body
        halved = capture!(body) do
            @cuda halve_until!(unfinished, x, counter, 1f0)
            @cuda choose!(is_odd, counter)
        end
        capture_if!(body, is_odd; after=halved) do branch
            capture!(branch) do
                odd .+= 1
            end
        end
    end
    capture!(graph; after=loop) do
        x .*= 10
    end

    exec = instantiate(graph)
    exec()
    @test Array(x) == [100f0 / 2^7 * 10]
    @test Array(counter) == [7]
    @test Array(odd) == [4]

    # conditions are reset by every launch
    exec()
    @test Array(x) == [100f0 / 2^7 * 10 / 2^3 * 10]
    @test Array(counter) == [10]

    other = CuGraph()
    @test_throws ArgumentError capture_if!(identity, other, unfinished)
end

@testset "updates by the device" begin
    function scale!(x, factor, runs)
        x[1] *= factor
        runs[1] += 1
        return
    end
    # the next run of `scale!` uses the number of earlier ones plus 2, until `x` exceeds `limit`
    function next_factor!(unfinished, node, offset, x, runs, limit)
        set_argument!(node, offset, Float32(runs[1] + 2))
        set_condition!(unfinished, x[1] < limit)
        return
    end

    x = CuArray([1f0])
    runs = CUDA.zeros(Int, 1)
    scaling = capture(() -> @cuda scale!(x, 2f0, runs))
    kernel = only(CUDACore.nodes(scaling))
    params = Ref{CUDACore.CUDA_KERNEL_NODE_PARAMS}()
    CUDACore.cuGraphKernelNodeGetParams_v2(kernel, params)
    # the parameters are the state of the kernel, `x`, `factor` and `runs`
    offset, bytes = Ref{Csize_t}(), Ref{Csize_t}()
    CUDACore.cuFuncGetParamInfo(params[].func, 2, offset, bytes)
    @test bytes[] == sizeof(Float32)

    graph = CuGraph()
    unfinished = CuGraphCondition(graph; default=true)
    capture_while!(graph, unfinished) do body
        scaled, copies = CUDACore.copy_operations!(body, scaling)
        @test length(scaled) == 1
        node = CUDACore.device_node(copies[kernel])
        capture!(body; after=scaled) do
            @cuda next_factor!(unfinished, node, offset[], x, runs, 1000f0)
        end
    end
    exec = instantiate(graph)
    upload(exec)
    exec()
    # 2 * 3 * 4 * 5 * 6 * 7 is the first product that exceeds 1000
    @test Array(x) == [5040f0]
    @test Array(runs) == [6]
end

@testset "update!" begin
    a = CUDA.zeros(Int, 4)
    b = CUDA.zeros(Int, 4)
    kernel(a, val) = (a[threadIdx().x] += val; nothing)
    @cuda threads=4 kernel(a, 1)

    graph = CuGraph()
    node = only(capture!(graph) do
        @cuda threads=4 kernel(a, 1)
    end)
    exec = instantiate(graph)
    exec()
    @test Array(a) == fill(2, 4)

    # nodes keep their graph alive
    graph = nothing
    GC.gc(true)

    update!(exec, node) do
        @cuda threads=4 kernel(b, 2)
    end
    exec()
    exec()
    @test Array(a) == fill(2, 4)
    @test Array(b) == fill(4, 4)

    # only a single operation of the same kind can be used
    @test_throws ArgumentError update!(exec, node) do
        a .= 0
        a .= 1
    end

    # of the graph the executable graph was instantiated from
    other_node = only(capture!(CuGraph()) do
        @cuda threads=4 kernel(a, 1)
    end)
    @test_throws ArgumentError update!(exec, other_node) do
        @cuda threads=4 kernel(b, 2)
    end
end

@testset "memory accesses" begin
    a = CUDA.zeros(Int, 4)
    b = CUDA.zeros(Int, 4)
    c = CUDA.zeros(Int32, 4)    # (filling larger elements takes a kernel)
    range(x) = (UInt(pointer(x)), UInt(pointer(x)) + sizeof(x))
    copy_kernel(a, b) = (i = threadIdx().x; @inbounds a[i] = b[i]; nothing)
    # a load from an address that is stored in memory can't be attributed to an argument
    indirect_kernel(a, ptrs) = (@inbounds a[1] = unsafe_load(ptrs[1]); nothing)
    ptrs = CuArray([reinterpret(CUDACore.LLVMPtr{Int,CUDACore.AS.Global}, pointer(b))])
    # reductions in assembly can be attributed, unless they order other accesses
    function reduction_kernel(a, ::Val{ordered}) where {ordered}
        if ordered
            CUDACore.@asmcall("membar.gl; red.global.add.u64 [\$0], \$1;", "l,l", true, Cvoid,
                               Tuple{CUDACore.LLVMPtr{Int,CUDACore.AS.Global},Int},
                               pointer(a), 1)
        else
            CUDACore.@asmcall("red.global.add.u64 [\$0], \$1;", "l,l", true, Cvoid,
                               Tuple{CUDACore.LLVMPtr{Int,CUDACore.AS.Global},Int},
                               pointer(a), 1)
        end
        return
    end

    graph = capture() do
        @cuda threads=4 copy_kernel(a, b)
        @cuda indirect_kernel(a, ptrs)
        @cuda reduction_kernel(a, Val(false))
        @cuda reduction_kernel(a, Val(true))
        copyto!(b, a)
        fill!(c, 0)
    end
    kernel, indirect, reduction, ordered_reduction, copy, set = CUDACore.memory_accesses.(CUDACore.nodes(graph))
    @test kernel.reads == [range(b)] && kernel.writes == [range(a)]
    @test isempty(kernel.overwrites) && kernel.blocks == 1
    @test indirect === nothing
    @test reduction.reads == reduction.writes == [range(a)]
    @test ordered_reduction === nothing
    @test copy.reads == [range(a)] && copy.writes == copy.overwrites == [range(b)]
    @test isempty(set.reads) && set.writes == set.overwrites == [range(c)]

    # copies of a kernel use the same memory, until the GPU can change their arguments
    if CUDA.driver_version() >= v"12.4"
        source = capture(() -> (@cuda threads=4 copy_kernel(a, b)))
        body = Ref{CuGraphNode}()
        graph = CuGraph()
        capture_if!(graph, CuGraphCondition(graph)) do branch
            _, copies = CUDACore.copy_operations!(branch, source)
            body[] = only(values(copies))
        end
        conditional = only(CUDACore.nodes(graph))
        @test CUDACore.memory_accesses(conditional) === nothing
        @test CUDACore.memory_accesses(body[]).writes == [range(a)]
        CUDACore.device_node(body[])
        @test CUDACore.memory_accesses(body[]) === nothing
    end
end

@testset "rewriting dependencies" begin
    a = CUDA.zeros(Int, 4)
    b = CUDA.zeros(Int, 4)
    kernel(a) = (a[threadIdx().x] += 1; nothing)
    graph = capture() do
        @cuda threads=4 kernel(a)
        @cuda threads=4 kernel(b)
    end
    first_node = first(CUDACore.nodes(graph))
    redirect!(exec) = update!(() -> (@cuda threads=4 kernel(b)), exec, first_node)

    calls = Ref(0)
    CUDACore.GRAPH_REWRITE_HOOK[] = (f, graph) -> (calls[] += 1; f(true))
    exec = try
        exec = instantiate(graph)
        @test update(exec, graph)
        @test calls[] == 2
        # operations may now only use the memory that their dependencies were computed for
        @test_throws ArgumentError redirect!(exec)
        update!(() -> (@cuda threads=4 kernel(a)), exec, first_node)

        instantiate(graph; optimize_dag=false)
    finally
        CUDACore.GRAPH_REWRITE_HOOK[] = nothing
    end
    @test calls[] == 2
    redirect!(exec)
    exec()
    @test Array(a) == fill(0, 4)
    @test Array(b) == fill(2, 4)
end
end

@testset "recorded launches" begin
    a = CUDA.zeros(Int, 4)
    b = CUDA.zeros(Int, 4)
    add_kernel(a, n) = (@inbounds a[threadIdx().x] += n; nothing)
    operations() = (@cuda threads=4 add_kernel(a, 2); copyto!(b, a))
    @test all(isnothing, CUDACore.captured_launch.(CUDACore.nodes(capture(operations))))

    CUDACore.RECORD_LAUNCHES[] = true
    try
        graph = capture(operations)
        launch, other = CUDACore.captured_launch.(CUDACore.nodes(graph))
        @test other === nothing
        @test launch.kernel.f === add_kernel && launch.arguments === (cudaconvert(a), 2)
        @test launch.options.threads == 4 && isempty(launch.known_values)

        # copies of the operation were launched in the same way
        copied = CuGraph()
        CUDACore.copy_operations!(copied, graph)
        @test CUDACore.captured_launch(first(CUDACore.nodes(copied))) === launch

        graph = capture() do
            CUDACore.storing_known_values((a,)) do
                @cuda threads=4 add_kernel(b, 0)
                CUDACore.storing_known_values(() -> (@cuda threads=4 add_kernel(b, 0)), (view(b, 1:2),))
            end
            @cuda threads=4 add_kernel(b, 0)
        end
        ranges = [CUDACore.captured_launch(node).known_values for node in CUDACore.nodes(graph)]
        in_a = CUDACore.alias_extent(cudaconvert(a))
        start = first(CUDACore.alias_extent(cudaconvert(b)))
        @test ranges == [[in_a], [in_a, (start, start + 16)], []]
        @test CUDACore.storing_known_values(() -> 3, (a,)) == 3    # not capturing
    finally
        CUDACore.RECORD_LAUNCHES[] = false
    end
end

@testset "replacing a graph" begin
    a = CUDA.zeros(Int, 4)
    add_kernel(a, n) = (@inbounds a[threadIdx().x] += n; nothing)
    one_by_one = capture() do
        @cuda threads=4 add_kernel(a, 1)
        @cuda threads=4 add_kernel(a, 2)
    end
    at_once = capture(() -> (@cuda threads=4 add_kernel(a, 3)))
    replaced = Ref(0)
    CUDACore.GRAPH_REWRITE_HOOK[] = (f, graph) -> (replaced[] += 1; f(true, at_once))
    try
        exec = instantiate(one_by_one)
        exec()
        @test Array(a) == fill(3, 4)
        @test update(exec, one_by_one)
        @test replaced[] == 2
        exec()
        @test Array(a) == fill(6, 4)

        # its nodes are not those of the graph that was instantiated
        node = first(CUDACore.nodes(one_by_one))
        @test_throws ArgumentError update!(() -> (@cuda threads=4 add_kernel(a, 1)), exec, node)
        @test length(CUDACore.nodes(one_by_one)) == 2
    finally
        CUDACore.GRAPH_REWRITE_HOOK[] = nothing
    end
end

if CUDA.driver_version() >= v"12.4"
@testset "a loop that starts with a kernel" begin
    function halve(condition, x, count, limit)
        x[] /= 2
        count[] += 1
        set_condition!(condition, x[] > limit)
        return
    end
    start(condition, x, limit) = (set_condition!(condition, x[] > limit); return)

    x = CuArray([100f0])
    count = CuArray([0])

    graph = CuGraph()
    condition = CuGraphCondition(graph)
    first_node = capture!(graph) do
        count .= 0
        @cuda start(condition, x, 1f0)
    end
    loop = capture_while!(graph, condition; after=first_node) do body
        capture!(body) do
            @cuda halve(condition, x, count, 1f0)
        end
    end
    capture!(graph; after=loop) do
        x .+= 1
    end

    exec = instantiate(graph)
    exec()
    @test Array(x) == [100f0 / 2^7 + 1]
    @test Array(count) == [7]

    # the loop is not entered if the condition does not hold
    copyto!(x, [0.5f0])
    exec()
    @test Array(x) == [1.5f0]
    @test Array(count) == [0]
end
end

@testset "wrapped graphs" begin
    handle = Ref{CUDACore.CUgraph}()

    # a graph that CUDA.jl doesn't own can be launched, but not captured into
    CUDACore.cuGraphCreate(handle, 0)
    let graph = unsafe_wrap(CuGraph, handle[]; ctx=context())
        @test length(graph) == 0
        @test_throws ArgumentError capture!(() -> nothing, graph)
        instantiate(graph)()
        synchronize()
    end
    GC.gc(true)
    CUDA.reclaim()
    count = Ref{Csize_t}()
    CUDACore.cuGraphGetNodes(handle[], C_NULL, count)
    @test count[] == 0
    CUDACore.cuGraphDestroy(handle[])

    # ownership can be handed to CUDA.jl, after which operations can be captured into it
    if CUDA.driver_version() >= v"12.3"
        a = CUDA.zeros(Int, 1)
        a .+= 1
        synchronize()
        CUDACore.cuGraphCreate(handle, 0)
        graph = unsafe_wrap(CuGraph, handle[]; ctx=context(), own=true)
        capture!(graph) do
            a .+= 1
        end
        instantiate(graph)()
        @test Array(a) == [2]
    end

    CUDACore.cuGraphCreate(handle, 0)
    @test (@test_deprecated CuGraph(handle[])) isa CuGraph
end

@testset "streams that CUDA.jl doesn't own" begin
    handle = Ref{CUDACore.CUstream}()
    CUDACore.cuStreamCreate(handle, CUDA.STREAM_NON_BLOCKING)
    s = unsafe_wrap(CuStream, handle[])

    @test_throws ArgumentError capture(() -> nothing; stream=s)

    # graphs can be launched on it, as long as they don't use CUDA.jl memory
    exec = instantiate(capture(() -> nothing))
    exec(s)
    synchronize(s)
    a = CUDA.zeros(Int, 1)
    exec = instantiate(capture(() -> (a .+= 1)))
    @test_throws ArgumentError exec(s)
    if CUDACore.driver_version() >= v"11.4" && CUDACore.memory_pools_supported(device())
        ptr = Ref{CUDACore.CUdeviceptr}()
        exec = instantiate(capture(() -> CUDACore.cuMemAllocAsync(ptr, 4096, stream())))
        @test_throws ArgumentError exec(s)
    end
    synchronize()

    CUDACore.cuStreamDestroy_v2(handle[])
end

@testset "scratch memory of reductions" begin
    a = CuArray(rand(Int32(0):Int32(9), 100_000))
    r = CUDA.zeros(Int, 1)
    sum!(r, a)
    # kept for the next reduction on the same stream
    @test CUDA.@allocated(sum!(r, a)) == 0
    @test GPUArrays.scratch_queue(CUDABackend()) === stream()

    # not used by a graph, which can run while the task's next reductions do
    graph = capture() do
        @test GPUArrays.scratch_queue(CUDABackend()) === nothing
        sum!(r, a)
    end
    # and not shared with another graph, which can run at the same time
    other = capture(() -> sum!(r, a))
    @test issubset(filter(in(other.memory), collect(graph.memory)), (a.data[], r.data[]))

    exec = instantiate(graph)
    a .= 1
    launch(exec)
    @test Array(r) == [100_000]
    @test sum(a) == 100_000
end
