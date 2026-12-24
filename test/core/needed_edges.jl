using CUDA
using CUDA: capture, capture!, instantiate, launch, CuGraph
using CUDACore: Adapt, CUDACore, CapturedLaunch, GraphOperation, HOST, MemoryUse, Places, alias_extent, alias_pointer_offset, edges_of,
                graph_operations, in_order, needed_edges, nodes, place_of, used_memory

## what a kernel reads and writes

const ONE_ARRAY = sizeof(CuDeviceVector{Float32,1})

# the accesses of a kernel, which gets its arguments as the parameters 1, 2, ... (0 is the state)
function accesses(f, args...)
    found = CUDA.@cuda(launch=false, f(args...)).accesses
    return found isa String ? found : [(a.parameter, a.offset, a.read ? a.written ? "both" : "read" : "written") for a in found]
end

@testset "accesses of a kernel" begin
    a, b, c = CUDA.zeros(Float32, 64), CUDA.zeros(Float32, 64), CUDA.zeros(Float32, 64)
    index() = threadIdx().x

    copy_it(a, b) = (@inbounds a[index()] = b[index()]; return)
    @test accesses(copy_it, a, b) == [(1, 0, "written"), (2, 0, "read")]
    add_one(a) = (@inbounds a[index()] += 1; return)
    @test accesses(add_one, a) == [(1, 0, "both")]
    nothing_with(a) = return
    @test accesses(nothing_with, a) == []

    # arrays inside of arguments
    in_tuple(t) = (@inbounds t[1][index()] = t[2][index()]; return)
    @test accesses(in_tuple, (a, b, c)) == [(1, 0, "written"), (1, ONE_ARRAY, "read")]
    in_closure = let a = a, b = b
        () -> (@inbounds a[threadIdx().x] = b[threadIdx().x]; return)
    end
    @test sort(last.(accesses(in_closure))) == ["read", "written"]
    picked_by_number(t, n) = (@inbounds t[n][index()] = 1; return)
    @test accesses(picked_by_number, (a, b), 2) isa String ||
          accesses(picked_by_number, (a, b), 2) == [(1, 0, "written"), (1, ONE_ARRAY, "written")]

    # one of two arrays, and one after the other
    one_of_two(a, b) = (d = isodd(index()) ? a : b; @inbounds d[index()] = 1; return)
    @test accesses(one_of_two, a, b) == [(1, 0, "written"), (2, 0, "written")]
    function take_turns(a, b, n)
        for k in 1:n
            @inbounds a[k] = b[k]
            a, b = b, a
        end
        return
    end
    @test accesses(take_turns, a, b, 10) == [(1, 0, "both"), (2, 0, "both")]

    count_up(n, a) = (@inbounds CUDA.@atomic n[1] += Int32(1); @inbounds a[index()] = 1; return)
    @test accesses(count_up, CUDA.zeros(Int32, 1), a) == [(1, 0, "both"), (2, 0, "written")]
    from_cache(a, b) = (@inbounds a[index()] = CUDA.Const(b)[index()]; return)
    @test accesses(from_cache, a, b) == [(1, 0, "written"), (2, 0, "read")]

    # loads and stores with a hint for the cache are assembly
    function with_hints(a, b, c)
        i = threadIdx().x
        x = CUDA.unsafe_cached_load_evict_last(pointer(b), i, Val(4)) + CUDA.unsafe_load_evict_first(pointer(b), i + 1, Val(4))
        z = CUDA.unsafe_cached_load(reinterpret(Core.LLVMPtr{ComplexF32,1}, pointer(c)), i, Val(8))
        CUDA.unsafe_store_evict_first!(pointer(a), x + real(z), i, Val(4))
        return
    end
    @test accesses(with_hints, a, b, c) == [(1, 0, "written"), (2, 0, "read"), (3, 0, "read")]

    # memory that belongs to the launch
    function through_shared_memory(a)
        s = CuStaticSharedArray(Float32, 32)
        @inbounds s[index()] = index()
        CUDA.sync_threads()
        @inbounds a[index()] = s[33 - index()]
        return
    end
    @test accesses(through_shared_memory, a) == [(1, 0, "written")]
end

# a number that the optimizer knows nothing about
@inline hidden(x) = Base.llvmcall(("""define i64 @entry(i64 %x) #0 {
    %y = call i64 asm "mov.b64 \$0, \$1;", "=l,l"(i64 %x)
    ret i64 %y
    }
    attributes #0 = { alwaysinline }""", "entry"), Int64, Tuple{Int64}, x)

@testset "accesses that can't be known" begin
    a, b = CUDA.zeros(Float32, 64), CUDA.zeros(Float32, 64)

    # the way from one array to another one. An optimizer may see through it, but it is never an access to `a` alone
    function by_distance(a, b)
        distance = reinterpret(Int, pointer(b)) - reinterpret(Int, pointer(a))
        unsafe_store!(pointer(a) + hidden(distance), 1f0)
        return
    end
    @test accesses(by_distance, a, b) isa String

    through_an_array(addresses) = (unsafe_store!(reinterpret(Core.LLVMPtr{Float32,1}, @inbounds addresses[1]), 1f0); return)
    @test accesses(through_an_array, CuArray([UInt(pointer(a))])) isa String
    address_as_number(x) = (unsafe_store!(reinterpret(Core.LLVMPtr{Float32,1}, x), 1f0); return)
    @test accesses(address_as_number, UInt(pointer(a))) isa String
    printing(a) = (@inbounds a[1] = 1; CUDA.@cuprintln("here"); return)
    @test accesses(printing, a) isa String
    # (a variable that nobody reads would disappear)
    function to_a_global(a)
        before = Base.llvmcall(("""@seen_by_all = internal addrspace(1) global i32 0
            define i32 @entry(i32 %x) #0 {
            %old = load i32, i32 addrspace(1)* @seen_by_all
            store i32 %x, i32 addrspace(1)* @seen_by_all
            ret i32 %old
            }
            attributes #0 = { alwaysinline }""", "entry"), Int32, Tuple{Int32}, Int32(1))
        @inbounds a[1] = before
        return
    end
    @test accesses(to_a_global, a) isa String
end

@testset "arguments without data, and exceptions" begin
    a, b = CUDA.zeros(Float32, 64), CUDA.zeros(Float32, 64)
    # (such an argument isn't passed, so the last one is the second parameter)
    with_nothing_between(a, ::Val, ::Nothing, b) = (@inbounds b[threadIdx().x] = a[threadIdx().x]; return)
    @test accesses(with_nothing_between, a, Val(3), nothing, b) == [(1, 0, "read"), (2, 0, "written")]
    # what is written to report an exception is left out, but no array is
    checked(a, b) = (b[threadIdx().x] = a[threadIdx().x]; return)
    @test accesses(checked, a, b) == [(1, 0, "read"), (2, 0, "written")]
    # an array that is read by another kind of pointer
    by_constant_pointer(a, b) = (p = reinterpret(Core.LLVMPtr{Float32,4}, UInt(pointer(a))); @inbounds b[1] = unsafe_load(p); return)
    @test accesses(by_constant_pointer, a, b) == [(1, 0, "read"), (2, 0, "written")]
    from_a_number(a, b) = (p = reinterpret(Core.LLVMPtr{Float32,4}, reinterpret(UInt, a[1]) + UInt(threadIdx().x)); @inbounds b[1] = unsafe_load(p); return)
    @test accesses(from_a_number, CUDA.zeros(Float64, 64), b) isa String
end

## which operations wait

double(a) = (@inbounds a[threadIdx().x] *= 2f0; return)
from_to(a, b) = (@inbounds b[threadIdx().x] = a[threadIdx().x]; return)
sum_of(a, b, c) = (@inbounds c[threadIdx().x] = a[threadIdx().x] + b[threadIdx().x]; return)
says_so(a) = (CUDA.@cuprintln("here"); return)

# the edges of a graph as pairs of the numbers of its operations, and what is known about it
function edges_needed(f; run=true)
    graph = capture(f; needed_edges=true)
    from, to, _ = edges_of(graph)
    all = nodes(graph)
    # (the driver lists the nodes in the order in which they were captured)
    number = Dict(node.handle => n for (n, node) in enumerate(all))
    edges = sort!([number[i] => number[j] for (i, j) in zip(from, to)])
    @test length(edges) == graph.report.edges && length(all) == graph.report.operations
    run && launch(instantiate(graph))
    return edges, graph
end

@testset "needed edges" begin
    a, b, c, d = (CUDA.ones(Float32, 64) for _ in 1:4)
    start(f, args...) = CUDA.@cuda threads=32 f(args...)
    needed(f) = first(edges_needed(f))
    foreach(((f, args),) -> start(f, args...), ((double, (a,)), (from_to, (a, b)), (sum_of, (a, b, c)), (says_so, (a,))))

    @test needed(() -> (start(double, a); start(double, b))) == []
    @test needed(() -> (start(from_to, a, b); start(from_to, a, c))) == []             # both read
    @test needed(() -> (start(double, a); start(from_to, a, b))) == [1 => 2]           # read after write
    @test needed(() -> (start(from_to, a, b); start(double, a))) == [1 => 2]           # write after read
    @test needed(() -> (start(from_to, a, c); start(from_to, b, c))) == [1 => 2]       # write after write
    @test needed(() -> (start(double, a); start(double, b); start(sum_of, a, b, c))) == [1 => 3, 2 => 3]
    @test needed(() -> (start(double, a); start(double, a); start(double, a))) == [1 => 2, 2 => 3]
    @test needed(() -> (start(double, a); start(double, b); start(double, a); start(double, b))) == [1 => 3, 2 => 4]

    # parts of one allocation
    @test needed(() -> (start(double, view(a, 1:32)); start(double, view(a, 33:64)))) == [1 => 2]
    inside = unsafe_wrap(CuArray, pointer(a, 33), 32)
    @test needed(() -> (start(double, inside); start(double, a); start(double, b))) == [1 => 2]

    # fills and copies
    @test needed(() -> (fill!(a, 0f0); start(double, b); start(double, a))) == [1 => 3]
    @test needed(() -> (copyto!(b, a); start(double, c); start(double, a); start(double, b))) == [1 => 3, 1 => 4]

    # whoever isn't known waits, and lets wait
    edges, graph = edges_needed(() -> (start(double, a); start(says_so, b); start(double, c)))
    @test edges == [1 => 2, 2 => 3] && length(graph.report.unknown) == 1
    by_pointer(p) = (unsafe_store!(p, 1f0, threadIdx().x); return)
    nowhere = CuPtr{Float32}(UInt(pointer(a)) + 2^45)           # (so a GPU mustn't run it)
    edges, graph = edges_needed(() -> (start(double, a); CUDA.@cuda(threads=32, by_pointer(nowhere)); start(double, c)); run=false)
    @test edges == [1 => 2, 2 => 3] && length(graph.report.unknown) == 1

    # an array without elements: nobody knows what a kernel means that uses it anyway
    empty, other = CuArray{Float32}(undef, 0), CUDA.ones(Float32, 64)
    edges, graph = edges_needed(() -> (start(double, a); start(from_to, empty, other); start(double, c)); run=false)
    @test edges == [1 => 2, 2 => 3] && length(graph.report.unknown) == 1

    # nobody else gets it
    @test length(edges_of(capture(() -> (start(double, a); start(double, b))))[1]) == 1
    @test needed(() -> nothing) == []
    @test needed(() -> start(double, a)) == []
end

@testset "a missing write is noticed" begin
    # the test for read after write, with a kernel whose write somebody forgot
    writer, reader = GraphOperation("writer", BitSet(1), BitSet(2), nothing), GraphOperation("reader", BitSet(2), BitSet(3), nothing)
    @test needed_edges([writer, reader]) == [(1, 2)]
    @test needed_edges([GraphOperation("writer", BitSet(1), BitSet(), nothing), reader]) == []
    @test needed_edges([GraphOperation("writer", BitSet(), BitSet(), "unknown"), reader]) == [(1, 2)]
end

@testset "places" begin
    use(start, stop, on_host=false) = MemoryUse(UInt(start), UInt(stop), on_host, true, false)
    uses = [use(100, 200), use(300, 400), use(150, 160), use(390, 500), use(500, 600, true), use(700, 800), use(790, 900, true), use(20, 100)]
    places = Places(uses)
    number(n) = place_of(places, uses[n])
    # overlapping pieces are one place, and neighbors aren't
    @test number(1) == number(3) && number(2) == number(4) && allunique([number(1), number(2), number(5), number(8)])
    # so is all memory of the host, and what overlaps with it
    @test number(5) == number(6) == number(7) == HOST
end

@testset "copies of a part" begin
    # the address that the driver is given isn't where a copy begins
    a, b = CUDA.zeros(UInt8, 0x1000), CUDA.zeros(UInt8, 0x1000)
    c = CUDA.zeros(UInt8, 0x1000)
    distance = Int(UInt(pointer(c))) - Int(UInt(pointer(a)))
    known = (; srcMemoryType=CUDACore.CU_MEMORYTYPE_DEVICE, dstMemoryType=CUDACore.CU_MEMORYTYPE_DEVICE, WidthInBytes=16, Height=1, Depth=1,
               srcDevice=pointer(a), dstDevice=pointer(b), srcPitch=64, dstPitch=64, srcHeight=4, dstHeight=4)
    function ends(; options...)
        all = merge(known, options)
        fields = [(value = get(all, name, 0); T <: Integer ? T(value) : T <: Enum ? value : value isa Integer ? T(UInt(value)) : reinterpret(T, value))
                  for (name, T) in zip(fieldnames(CUDACore.CUDA_MEMCPY3D), fieldtypes(CUDACore.CUDA_MEMCPY3D))]
        uses = used_memory(CUDACore.CUDA_MEMCPY3D(fields...))
        return uses isa String ? uses : map(uses) do use
            use.on_host ? "host" : only(name for (name, x) in (("a", a), ("b", b), ("c", c)) if use.start <= UInt(pointer(x)) < use.stop)
        end
    end
    @test ends() == ["a", "b"]
    distance > 0 && @test ends(srcXInBytes=distance) == ["c", "b"]
    # over the end of an allocation, by the rows and layers of the part
    @test ends(srcXInBytes=0x10000000) isa String
    @test ends(Height=2, srcY=2^22) isa String && ends(Depth=2^20) isa String
    @test ends(srcMemoryType=CUDACore.CU_MEMORYTYPE_HOST) == ["host", "b"]
end

## where arrays are

# an array whose pointer is that of an element that it doesn't have, like a field on some levels of a grid
struct Shifted
    a::CuVector{Float32}
    by::Int
end
struct ShiftedArray <: AbstractVector{Float32}
    pointer::Core.LLVMPtr{Float32,1}
    by::Int
end
Adapt.adapt_structure(to::CUDACore.KernelAdaptor, s::Shifted) =
    (p = Adapt.adapt(to, s.a); CUDACore.HostAliasedArg(ShiftedArray(pointer(p) - 4 * s.by, s.by), CUDACore.AliasExtent(alias_extent(p)...)))
Base.size(::ShiftedArray) = (64,)
CUDACore.alias_pointer_offset(::Type{ShiftedArray}) = 0
CUDACore.alias_extent(::ShiftedArray) = nothing
Base.pointer(s::ShiftedArray) = s.pointer
double_shifted(s) = (p = s.pointer + 4 * (s.by + threadIdx().x - 1); unsafe_store!(p, 2f0 * unsafe_load(p)); return)

@testset "an array whose pointer lies in another one" begin
    # two arrays, and the pointer of the first one is moved into the second one
    a, b = CUDA.ones(Float32, 64), CUDA.ones(Float32, 64)
    distance = (Int(UInt(pointer(b))) - Int(UInt(pointer(a)))) ÷ 4
    shifted = Shifted(a, -distance)
    start(f, x) = CUDA.@cuda threads=32 f(x)
    start(double, a); start(double_shifted, shifted)
    needed(f) = first(edges_needed(f))
    @test needed(() -> (start(double_shifted, shifted); start(double, a))) == [1 => 2]
    @test needed(() -> (start(double_shifted, shifted); start(double, b))) == []
    # planted fault: who looks for the pointer finds `b`
    launched = CapturedLaunch(CUDA.@cuda(launch=false, double_shifted(shifted)), (CUDA.cudaconvert(shifted),))
    use = only(launched.uses)
    @test use.start <= UInt(pointer(a)) < use.stop && !(use.start <= UInt(CUDACore.device_value(CUDA.cudaconvert(shifted)).pointer) < use.stop)
    # an array that doesn't know its size
    unsized = ShiftedArray(CUDA.cudaconvert(a).ptr, 0)
    @test needed(() -> (start(double_shifted, unsized); start(double, b))) == [1 => 2]
end

@testset "memory that is used again during a capture" begin
    # A kernel gets a view of the first half of an array and touches the second one. Then the array is gone, and two smaller
    # ones are there. (By hand, as nobody can tell the allocator where to put them)
    n(x) = UInt(x)
    whole, first_half, second_half = MemoryUse(n(1000), n(3000), false, false, true), MemoryUse(n(1000), n(2000), false, true, true), MemoryUse(n(2000), n(3000), false, true, true)
    places = Places([whole, first_half, second_half])
    @test allequal(place_of(places, use) for use in (whole, first_half, second_half))
    # the launch notes the allocation, and not the view
    a = CUDA.ones(Float32, 64)
    kernel = CUDA.@cuda launch=false double(view(a, 1:32))
    use = only(CapturedLaunch(kernel, (CUDA.cudaconvert(view(a, 1:32)),)).uses)
    @test use.stop - use.start >= sizeof(a)
end

@testset "arrays that the graph doesn't keep" begin
    # (whoever converts the arguments himself has to keep their arrays alive)
    a, b, c = (CUDA.ones(Float32, 64) for _ in 1:3)
    start(f, args...) = CUDA.@cuda threads=32 f(map(CUDA.cudaconvert, args)...)
    start(from_to, a, b)
    edges, graph = edges_needed(() -> (start(from_to, a, b); start(double, c); start(double, b)))
    @test edges == [1 => 3] && isempty(graph.report.unknown)
end

@testset "memory of the host" begin
    pinned, a, b = CuArray{Float32,1,CUDA.HostMemory}(undef, 64), CUDA.ones(Float32, 64), CUDA.ones(Float32, 64)
    start(f, args...) = CUDA.@cuda threads=32 f(args...)
    start(double, pinned)
    needed(f) = first(edges_needed(f))
    # the kernel writes it, and a copy reads it by another name
    @test needed(() -> (start(double, pinned); copyto!(a, pinned); start(double, b))) == [1 => 2]
end

@testset "launches that don't belong to the graph" begin
    a, b, c, d = (CUDA.ones(Float32, 64) for _ in 1:4)
    kernel = CUDA.@cuda launch=false from_to(a, b)
    record() = (kernel(a, b; threads=32); kernel(c, d; threads=32))
    graph = capture(record)
    chain = in_order(nodes(graph), edges_of(graph)...)
    launches = Any[CapturedLaunch(kernel, map(CUDA.cudaconvert, args)) for args in ((a, b), (c, d))]
    known = graph_operations(chain, launches)
    if known === nothing          # (the kernel may be specialized on arrays that don't overlap)
        @test_broken known !== nothing
    else
        @test needed_edges(known) == []
        # two tasks that launch the same kernel may turn the list around, but not unnoticed
        @test graph_operations(chain, reverse(launches)) === nothing
        @test graph_operations(chain, launches[1:1]) === nothing
        @test graph_operations(chain, launches[[1, 2, 2]]) === nothing
    end
end

@testset "graphs without some edges stay as they are" begin
    a, b, c = (CUDA.ones(Float32, 64) for _ in 1:3)
    start(f, args...) = CUDA.@cuda threads=32 f(args...)
    apart, chained = map(second -> capture(() -> (start(double, a); start(double, second)); needed_edges=true), (b, a))
    @test apart.edges == [] && chained.edges == [(1, 2)]
    exec = instantiate(apart)
    @test CUDA.update(exec, capture(() -> (start(double, c); start(double, b)); needed_edges=true))
    @test !CUDA.update(exec, chained; throw_error=false)
    @test_throws ArgumentError CUDA.update!(() -> start(double, c), exec, first(nodes(apart)))
    @test_throws ArgumentError capture!(() -> start(double, c), apart)
end

# On a GPU: whatever is launched, the arrays hold the same as after one launch after the other. The order matters
# to these kernels, and they take long enough to overlap.
@testset "the same numbers" begin
    slowly(a, b, x) = (i = (blockIdx().x - 1) * 256 + threadIdx().x; @inbounds s = b[i]; for _ in 1:300; s = s * 0.999f0 + x; end; @inbounds a[i] = a[i] * 0.5f0 + s; return)
    arrays = [CuArray(rand(Float32, 2^20)) for _ in 1:6]
    start = map(copy, arrays)
    for seed in 1:12
        list = [((n * seed) % 6 + 1, (n^2 + seed) % 6 + 1, Float32(n)) for n in 1:30]
        run() = foreach(((i, j, x),) -> CUDA.@cuda(threads=256, blocks=4096, slowly(arrays[i], arrays[j], x)), list)
        run()
        graph = capture(run; needed_edges=true)
        @test isempty(graph.report.unknown)
        foreach(copyto!, arrays, start)
        run()
        right = map(Array, arrays)
        foreach(copyto!, arrays, start)
        launch(instantiate(graph))
        @test map(Array, arrays) == right
    end
end

@testset "the size of a launch" begin
    # A small kernel sets how many blocks a launch has (see `launch_for_entries`). It touches no memory of that launch, so only the
    # size, written down as memory of its own, says that the launch has to wait for it
    entries, list, visited = CuArray(Int32[3]), CUDA.zeros(Int32, 64), CUDA.zeros(Float32, 64)
    range(a; read=false, written=false) = (; start=UInt(pointer(a)), stop=UInt(pointer(a)) + UInt(sizeof(a)), read, written)
    launched(uses...) = CapturedLaunch(C_NULL, [], used_memory([uses...]))
    # the launch at `node`, and behind it the kernel that sets its size: that's how they are launched
    function pair(node; visits=launched(range(list; read=true), range(visited; written=true)))
        launches = Any[visits, CapturedLaunch(C_NULL, [], "it calls the driver's library")]
        CUDACore.write_down_size!(launches, CUDACore.CUgraphNode(UInt(node)), entries)
        return launches
    end
    function edges(launches)
        places = Places(Iterators.flatten(l.uses for l in launches if l.uses isa Vector))
        return needed_edges([GraphOperation(places, "", l.uses) for l in launches])
    end

    small, visits = launches = pair(0x1230)
    @test any(use -> use.read && use.stop - use.start == 1, visits.uses)
    @test edges(launches) == [(1, 2)]
    # planted: the size gone from one of both. Then nothing would keep the launch from starting too early
    without_size(l) = CapturedLaunch(l.handle, l.numbers, filter(use -> use.start != 0x1230, l.uses))
    @test isempty(edges([without_size(small), visits]))
    @test isempty(edges([small, without_size(visits)]))

    # the small kernel waits for whoever writes the length, and whoever writes it next waits for the small kernel
    fills = launched(range(entries; written=true))
    @test edges([fills, launches..., fills]) == [(1, 2), (2, 3), (2, 4)]
    # two launches have two sizes. (Here, they visit different lists)
    other = launched(range(CUDA.zeros(Float32, 64); written=true))
    @test edges([launches; pair(0x4560; visits=other)]) == [(1, 2), (3, 4)]
    # what isn't known of the launch stays unknown
    @test last(pair(0x1230; visits=CapturedLaunch(C_NULL, [], "for some reason"))).uses == "for some reason"
end
