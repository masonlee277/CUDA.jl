using CUDA
using CUDA: capture, instantiate, launch
using CUDACore: CUDACore, edges_of, in_order, launch_for_entries, nodes

# A list in `list`, with its length in `entries`, and a kernel whose blocks visit `per_block` entries each. Both are for
# lists of up to `most` entries
const per_block, most = 4, 50

function visit!(visited, blocks, list, entries, per_block)
    first = per_block * (blockIdx().x - 1)
    @inbounds blocks[blockIdx().x] = Int32(1)
    for n in first+1:min(first + per_block, entries[1])
        @inbounds visited[list[n]] += Int32(1)
    end
    return
end

function new_list!(list, entries, source, wanted)      # one thread: the first `wanted[1]` places of `source`
    for n in 1:@inbounds(wanted[1]); @inbounds list[n] = source[n]; end
    @inbounds entries[1] = wanted[1]
    return
end

# the kernels of a step: a list is made, visited, and what was visited is copied
struct Step <: Function
    wanted; list; entries; visited; blocks; copied
    source
end
Step(source) = Step(CuArray(Int32[0]), CUDA.zeros(Int32, most), CuArray(Int32[0]), CUDA.zeros(Int32, most), CUDA.zeros(Int32, cld(most, per_block)),
                    CUDA.zeros(Int32, most), CuArray(Int32.(source)))
copy_all!(a, b) = (i = threadIdx().x; @inbounds a[i] = b[i]; return)
function (s::Step)(; visited_by_block = per_block)
    @cuda threads=1 new_list!(s.list, s.entries, s.source, s.wanted)
    launch_for_entries(s.entries, visited_by_block) do
        @cuda threads=1 blocks=cld(most, per_block) visit!(s.visited, s.blocks, s.list, s.entries, per_block)
    end
    @cuda threads=most copy_all!(s.copied, s.visited)
end

# which entries are visited and how many blocks start, for a list of this length
function replay!(run, s::Step, length)
    copyto!(s.wanted, Int32[length]); foreach(a -> fill!(a, Int32(0)), (s.visited, s.blocks))
    run()
    return Array(s.copied), Int(sum(Array(s.blocks)))
end
right(s::Step, length) = (a = zeros(Int32, most); a[Array(s.source)[1:length]] .= 1; a)
const LENGTHS = (7, 50, 0, 21, 4, 5, 50, 1)      # shorter and longer ones, none, and full and not full last blocks

@testset "a launch with as many blocks as a list needs" begin
    s = Step(most:-1:1)
    # outside of a capture all blocks start
    @test replay!(s, s, 7) == (right(s, 7), cld(most, per_block))

    @testset "needed edges only: $needed_edges" for needed_edges in (false, true)
        graph = capture(s; needed_edges)
        chain = needed_edges ? nothing : in_order(nodes(graph), edges_of(graph)...)
        needed_edges || @test length(chain) == 4      # the list, its length, the visit, the copy
        needed_edges && @test graph.edges == [(1, 2), (2, 3), (3, 4)] && isempty(graph.report.unknown)
        exec = instantiate(graph)
        for length in LENGTHS
            visited, blocks = replay!(() -> launch(exec), s, length)
            @test visited == right(s, length)
            @test blocks == max(1, cld(length, per_block))
        end
    end

    # Nobody but the executable graph holds on to the graph, whose node the small kernel changes
    exec = instantiate(capture(s))
    launch(exec)
    for _ in 1:2
        GC.gc(true); CUDA.reclaim()
    end
    others = [CUDA.fill(Int32(n), 1000n) for n in 1:20]
    @test exec.graph.value !== nothing
    for length in LENGTHS
        @test replay!(() -> launch(exec), s, length) == (right(s, length), max(1, cld(length, per_block)))
    end
    @test all(all(==(n), Array(a)) for (n, a) in enumerate(others))

    # The fault: a block too few. With five entries for a block that visits four, 21 entries get five blocks, not six
    short = instantiate(capture(() -> s(; visited_by_block = per_block + 1)))
    visited, blocks = replay!(() -> launch(short), s, 21)
    @test blocks == 5 && visited != right(s, 21)
end

@testset "graphs with such launches" begin
    a, b = Step(1:most), Step(most:-1:1)
    foreach(s -> s(), (a, b))
    first_graph, second_graph = instantiate(capture(a)), instantiate(capture(b))
    for (n, m) in ((3, 40), (50, 0), (0, 50), (17, 17))      # two in turns don't change each other's size
        copyto!(b.wanted, Int32[m])
        @test replay!(() -> launch(first_graph), a, n) == (right(a, n), max(1, cld(n, per_block)))
        @test replay!(() -> launch(second_graph), b, m) == (right(b, m), max(1, cld(m, per_block)))
    end

    # they aren't updated, and don't update others
    plain = instantiate(capture(() -> @cuda threads=most copy_all!(a.copied, a.visited)))
    @test !CUDA.update(first_graph, capture(b); throw_error=false)
    @test !CUDA.update(plain, capture(b); throw_error=false)
    @test_throws ErrorException CUDA.update(first_graph, capture(b))
    @test replay!(() -> launch(first_graph), a, 9) == (right(a, 9), 3)

    # two kernels have two sizes, and a launch in front of all others has nothing to wait for
    @test_throws ArgumentError capture() do
        launch_for_entries(() -> (a(); b()), a.entries, 1)
    end
    # only one number is set, so the blocks have one dimension
    @test_throws ArgumentError capture() do
        launch_for_entries(() -> (@cuda threads=1 blocks=(2, 3) visit!(a.visited, a.blocks, a.list, a.entries, per_block)), a.entries, per_block)
    end
    alone = capture() do
        launch_for_entries(() -> (@cuda threads=1 blocks=cld(most, per_block) visit!(a.visited, a.blocks, a.list, a.entries, per_block)), a.entries, per_block)
    end
    @test length(in_order(nodes(alone), edges_of(alone)...)) == 2
end
