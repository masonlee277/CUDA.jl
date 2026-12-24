using CUDA, GPUCompiler
using CUDACore: CUDACore, CuDim3, GOES_UP_COLUMNS, GroupOrder, HostKernel, IN_ORDER, LEVELS_OF_A_BLOCK, OPEN_PAGES, REUSED_L2, band_rows,
                in_bands, in_columns, levels_of_a_block, order_blocks, pages_of_a_level, spills_little, with_next_limit

# where a block computes, as a kernel gets it from a compiler pass
@inline function place_of_block(order::GroupOrder, y::UInt32, z::UInt32)
    level = ((UInt64(y) * order.reciprocal) >> 32) % UInt32
    return y + (z - level) * order.rows, level + z * order.layers
end

# the places in the order in which the blocks start, without those that return at once
function places((_, Y, Z), order)
    started = [place_of_block(order, UInt32(y), UInt32(z)) for y in 0:Y-1, z in 0:Z-1]
    return [Int.(place) for place in vec(started) if place[1] < order.groups]
end

@testset "bands of blocks" begin
    in_order = [(y, z) for z in 0:10 for y in 0:96]
    @test places((1, 97, 11), IN_ORDER) == in_order

    for rows in (2, 3, 32, 33, 49, 96)
        grid, order = in_bands(CuDim3(4, 97, 11), rows)
        @test grid == (4, 11rows, cld(97, rows))
        # all levels of a band, one after the other, and then the next band
        @test places(grid, order) == sort(in_order; by=((y, z),) -> (y ÷ rows, z, y))
    end
    grid, order = in_bands(CuDim3(1, 65535, 32), 2047)
    @test sort(places(grid, order)) == [(y, z) for y in 0:65534 for z in 0:31]
end

@testset "when to launch in bands" begin
    blocks, threads = CuDim3(24, 96, 100), CuDim3(32, 8, 1)
    row = 72 * 768 * 8                      # bytes, with 18 levels of Float32 in use
    @test band_rows(72, blocks, threads, 40row) == 32       # three of the same height, not 40, 40 and 16
    @test band_rows(72, blocks, threads, 95row) == 48
    @test band_rows(72, blocks, threads, 2row) == 2
    @test band_rows(72, CuDim3(24, 97, 100), threads, 96row) == 49
    # all levels fit, or not even two rows
    @test band_rows(72, blocks, threads, 96row) === nothing
    @test band_rows(72, blocks, threads, 2row - 1) === nothing
    @test band_rows(72, blocks, threads, 0) === nothing
    # one level, several levels in a block, and columns
    @test band_rows(72, CuDim3(24, 96, 1), threads, 40row) === nothing
    @test band_rows(72, blocks, CuDim3(32, 4, 2), 40row) === nothing
    @test band_rows(72, CuDim3(24), CuDim3(256), 40row) === nothing
    # the hardware counts to 65535
    @test band_rows(72, CuDim3(1, 60000, 2000), threads, 10^12) == 32

    in_order = (24, 96, 100), IN_ORDER
    launch = (; blocks=(24, 96, 100), threads=(32, 8, 1))
    try
        REUSED_L2[] = 40row
        @test order_blocks(UInt32(72), launch) == in_bands(blocks, 32)
        @test order_blocks(UInt32(0), launch) == in_order
        # the numbers of blocks have to be multiples of those of a cluster
        @test order_blocks(UInt32(72), (; launch..., clustersize=(1, 4, 1))) == in_order
        @test order_blocks(UInt32(72), (; launch..., cooperative=true)) == in_order
        @test order_blocks(UInt32(72), (; launch..., blocks=(0, 96, 100))) == ((0, 96, 100), IN_ORDER)      # (the launch says what is wrong)
        @test order_blocks(UInt32(72), (; threads=32)) == ((1, 1, 1), IN_ORDER)
        REUSED_L2[] = 0
        @test order_blocks(UInt32(72), launch) == in_order
    finally
        REUSED_L2[] = nothing
    end
end

# the levels that a block computes, as a kernel gets them from a compiler pass
levels_of(order::GroupOrder, z) = (first = z * order.layers; first:first+min(order.layers, order.groups - first)-1)

@testset "blocks that go up the columns" begin
    for (Z, levels) in ((100, 100), (100, 25), (100, 30), (1, 1), (7, 8), (100, 1))
        grid, order = in_columns(CuDim3(24, 96, Z), levels)
        @test grid[1:2] == (24, 96)
        @test reduce(vcat, levels_of(order, UInt32(z)) for z in 0:grid[3]-1) == 0:Z-1
    end
    # the proof is only for as many levels as a launch can have groups. (The launch says what is wrong)
    @test order_blocks(CUDACore.GOES_UP_COLUMNS, CuDim3(2, 2, 65536), CuDim3(32, 8, 1)) == ((2, 2, 65536), IN_ORDER)
    # a kernel that nobody asks for more keeps to one level
    @test levels_of(IN_ORDER, UInt32(17)) == 17:17

    # an H100 with 132 multiprocessors holds 8,448 warps
    threads = CuDim3(32, 8, 1)
    @test levels_of_a_block(CuDim3(24, 96, 100), threads, 132) == 25    # 27 leave eight rounds, and the highest block had 19
    @test levels_of_a_block(CuDim3(12, 48, 200), threads, 132) == 16    # three rounds
    @test levels_of_a_block(CuDim3(8, 32, 100), threads, 132) == 12     # two rounds
    @test levels_of_a_block(CuDim3(4, 16, 100), threads, 132) == 3
    @test levels_of_a_block(CuDim3(2, 2, 100), threads, 132) == 1
    @test levels_of_a_block(CuDim3(24, 96, 4), threads, 132) == 4
    # 16 arrays of 32-bit numbers in memory of which only so many pages may be in use
    limited(blocks, pages; bytes=64) = levels_of_a_block(blocks, threads, 132; bytes_of_cell=bytes, pages)
    @test limited(CuDim3(24, 96, 100), 512) == 25
    @test limited(CuDim3(24, 96, 100), 256) == 13
    @test limited(CuDim3(24, 96, 100), 10) == 1
    @test limited(CuDim3(24, 96, 100), 10; bytes=0) == 25       # nobody knows how many arrays there are
    # the blocks at work reach a page and a quarter on a large level, and four small levels share one page
    @test pages_of_a_level(CuDim3(24, 960, 100), threads, 132, 4) ≈ 1 + 22 * 24 * 32 * 8 * 4 / 2^21
    @test pages_of_a_level(CuDim3(12, 48, 200), threads, 132, 4) ≈ 48 * 12 * 32 * 8 * 4 / 2^21

    try
        launch = (; blocks=(24, 96, 100), threads=(32, 8, 1))
        LEVELS_OF_A_BLOCK[] = 50
        @test order_blocks(GOES_UP_COLUMNS | 0x40, launch) == in_columns(CuDim3(24, 96, 100), 50)
        LEVELS_OF_A_BLOCK[] = 1
        @test first(order_blocks(GOES_UP_COLUMNS, launch)) == (24, 96, 100)
        # a launch without any block stays as it is, whoever chooses the levels
        for blocks in ((0, 96, 100), (24, 0, 100), (24, 96, 0)), levels in (nothing, 7), pages in (nothing, 512), in_use in (GOES_UP_COLUMNS | 0x40, 0x00000040)
            LEVELS_OF_A_BLOCK[], OPEN_PAGES[] = levels, pages
            @test order_blocks(in_use, (; blocks, threads=(32, 8, 1))) == (blocks, IN_ORDER)
        end
    finally
        LEVELS_OF_A_BLOCK[] = OPEN_PAGES[] = nothing
    end
end

@testset "launches in bands" begin
    function visit(visits)
        order = CUDACore.kernel_state().group_order
        y, z = place_of_block(order, (blockIdx().y - 1) % UInt32, (blockIdx().z - 1) % UInt32)
        y < order.groups || return
        @inbounds visits[threadIdx().x + (blockIdx().x - 1) * blockDim().x, y + 1, z + 1] += Int32(1)
        return
    end
    visits = CUDA.zeros(Int32, 64, 97, 11)
    kernel = @cuda launch=false visit(visits)
    # as if a compiler pass had found that a level is needed again
    set_levels(k::HostKernel{F,TT}, bytes) where {F,TT} =
        HostKernel{F,TT}(ntuple(i -> getfield(k, i), fieldcount(typeof(k)) - 1)..., bytes)
    kernel = set_levels(kernel, 8)
    launch() = kernel(visits; threads=32, blocks=(2, 97, 11))
    try
        for (count, rows) in enumerate((97, 2, 33, 50, 96))
            REUSED_L2[] = 8 * 64 * rows
            launch()
            @test all(==(count), Array(visits))
        end
        # a graph keeps the order that was chosen when it was captured
        REUSED_L2[] = 8 * 64 * 33
        fill!(visits, 0)
        graph = CUDACore.instantiate(CUDACore.capture(launch))
        REUSED_L2[] = 0
        CUDACore.launch(graph)
        @test all(==(1), Array(visits))
    finally
        REUSED_L2[] = nothing
    end
end

# A compiler pass can only ask for a limit of registers. `ptxas` says what it costs
@testset "limits of registers that a pass asks for" begin
    job_with(; options...) = GPUCompiler.CompilerJob(CUDACore.methodinstance(typeof(identity), Tuple{Nothing}),
                                                     CUDACore._compiler_config(nothing; arch=CUDACore.SMVersion("90"), options...))
    code = ".visible .entry f(\n\t.param .u64 a\n)\n.maxnreg 64\n{\n\tret;\n}"
    log(bytes) = "ptxas info    : Function properties for f\n    $bytes bytes stack frame, $bytes bytes spill stores, $bytes bytes spill loads\n"
    # machine code of a kernel with a loop: instructions that move numbers to and from the stack in the loop and behind it, and others
    line(n, text) = "        /*$(string(n; base=16, pad=4))*/                   $text ;\n"
    function machine_code(others; in_loop=0, behind=0, section="\t.section\t.text.f,\"ax\",@progbits\n")
        moves(n) = [isodd(k) ? "@P0 STL.64 [R1+0x8], R4" : "LDL R7, [R1]" for k in 1:n]
        texts = [moves(in_loop); "@!P0 BRA `(.L_x_0)"; moves(behind); "BRA `(.L_x_1)"; ".L_x_1:"; fill("FADD R4, R4, R7", others - 2)]
        return section * ".L_x_0:\n" * join(startswith(t, ".L") ? t * "\n" : line(16n, t) for (n, t) in enumerate(texts))
    end
    @test spills_little(machine_code(9900; behind=100)) && !spills_little(machine_code(9899; behind=100))
    @test !spills_little(machine_code(9900; in_loop=1))
    # another function, or another kernel
    @test !spills_little(machine_code(9900; behind=1) * machine_code(10))

    small() = machine_code(500; behind=10)
    next(job, code, bytes; of=small) = with_next_limit(job, code, log(bytes), of)
    @test next(job_with(), code, 0) === nothing
    @test next(job_with(), code, 24; of=() -> error("24 bytes are little in any kernel")) === nothing
    # the next limit, and none after the last
    limited(n) = replace(code, ".maxnreg 64" => ".maxnreg $n")
    @test [next(job_with(), limited(n), 28) for n in (48, 64, 80, 88, 96)] == [limited(n) for n in (80, 80, 96, 96, 128)]
    @test next(job_with(), limited(128), 28) == replace(code, ".maxnreg 64" => "")
    @test next(job_with(), code, 188; of=() -> machine_code(9900; behind=94)) === nothing
    @test next(job_with(), code, 188; of=() -> nothing) == limited(80)      # (no disassembler)
    # not one that the launch asked for, and nothing to take back without one
    @test next(job_with(maxregs=64), code, 28) === nothing
    @test next(job_with(), replace(code, ".maxnreg 64" => ""), 28) === nothing

    # what `ptxas` and `nvdisasm` make of a kernel that loads 60 values before a memory barrier and uses them
    # behind it, so with few registers they go to the stack. It does that in a loop or not
    function spilling(loop::Bool, others::Int)
        loads = join("ld.global.f32 %f$n, [%rd1+$(4n)];\n" for n in 1:60)
        sums = join("add.f32 %f0, %f0, %f$n;\nmul.f32 %f0, %f0, %f0;\n" for n in 1:60)
        rest = join("mul.f32 %f0, %f0, %f0;\nadd.f32 %f0, %f0, 0f3F800000;\n" for _ in 1:others)
        return """.version 8.0\n.target sm_90\n.address_size 64\n.visible .entry f(.param .u64 a)\n.maxnreg 32\n{
            .reg .f32 %f<61>;\n.reg .b64 %rd<2>;\n.reg .b32 %r<2>;\n.reg .pred %p;
            ld.param.u64 %rd1, [a];\nmov.u32 %r1, 0;\nmov.f32 %f0, 0f00000000;\nagain:
            $loads membar.gl;\n$sums st.global.f32 [%rd1], %f0;\nadd.u32 %r1, %r1, 1;\nsetp.lt.u32 %p, %r1, 100;
            $(loop ? "@%p bra again;" : "")\n$rest st.global.f32 [%rd1+4], %f0;\nret;\n}"""
    end
    if CUDACore.has_disassembler()
        for (loop, others, little) in ((false, 14000, true), (false, 6000, false), (true, 14000, false))
            file, _ = CUDACore.run_ptxas(job_with(maxregs=32), spilling(loop, others), String[])
            machine = CUDACore.disassembled(file)
            @test occursin("STL", machine) && spills_little(machine) == little
            rm(file)
        end
    end
end
