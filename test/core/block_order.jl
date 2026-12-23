using CUDA
using CUDACore: CUDACore, CuDim3, GroupOrder, HostKernel, IN_ORDER, REUSED_L2, band_rows, in_bands, order_blocks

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
        @test order_blocks(UInt32(72), (; threads=32)) == ((1, 1, 1), IN_ORDER)
        REUSED_L2[] = 0
        @test order_blocks(UInt32(72), launch) == in_order
    finally
        REUSED_L2[] = nothing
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
