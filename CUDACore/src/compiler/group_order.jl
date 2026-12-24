# the order in which the blocks of a launch compute the places of its grid
#
# A GPU starts blocks in the order x, y, z (as observed; NVIDIA doesn't promise it, so nothing but
# time may depend on it). A kernel that computes a level from those above and below then needs each
# level again some levels later. If the L2 cache can't hold that many levels, they are read again from
# memory. So such a kernel is launched in bands: some rows of blocks with all their levels, then the
# next rows. That doesn't change what a place computes, only when.
#
# A compiler pass finds these kernels, and makes them look up their place in the `GroupOrder` of
# their launch. It leaves the number of bytes that have to stay in the cache with the module.

# the size of the L2 cache by compute capability, in MiB: no API tells it
const L2_SIZES = Dict(v"7.5" => 4, v"8.0" => 40, v"9.0" => 50, v"10.0" => 126)

# The part of it that the levels in use may take. Measured on an H100: what all SMs read again and again
# stays up to half of the cache, because each half of the chip keeps a copy, and stencils with 23 MB of
# levels in use read each of them once, those with 38 MB most of them again. The rest is for what is
# written, and for levels that are on their way.
const REUSED_PART_OF_L2 = 0.4

"""
    CUDACore.REUSED_L2[] = bytes

How much of the L2 cache the levels that a kernel needs again may take, before it is launched in bands
of rows. The bands are as large as fits. `0` launches all kernels in order, and `nothing`, the default,
takes what is known about the device. This is read at each launch, and no kernel is compiled again.
"""
const REUSED_L2 = Ref{Union{Nothing,Int}}(nothing)

@noinline function reused_l2()
    bytes = REUSED_L2[]
    bytes === nothing || return bytes
    size = get(L2_SIZES, capability(device()), 0)
    return floor(Int, REUSED_PART_OF_L2 * size * 2^20)
end

# the most blocks along y and z
const MAX_BLOCKS = 65535

"""
    band_rows(levels_in_use, blocks::CuDim3, threads::CuDim3, cache)

The number of rows of blocks in a band, so that `cache` bytes hold the `levels_in_use` (in bytes per
column of threads) of a band. `nothing` if the whole grid fits, or not even two rows.
"""
function band_rows(levels_in_use, blocks::CuDim3, threads::CuDim3, cache)
    # (blocks with several levels have more in use, and nobody has looked at them)
    (blocks.x > 0 && threads.z == 1 && blocks.z > 1) || return nothing
    bytes_of_row = Int(levels_in_use) * blocks.x * threads.x * threads.y
    rows = min(cache ÷ bytes_of_row, MAX_BLOCKS ÷ blocks.z)
    2 <= rows < blocks.y || return nothing
    # bands of the same height, so that the last one lacks less than a row for each of the others
    return cld(Int(blocks.y), cld(Int(blocks.y), rows))
end

# The grid that launches `blocks` in bands of so many rows, and the order that gives each place to one
# of its blocks
in_bands(blocks::CuDim3, rows::Int) =
    ((Int(blocks.x), rows * Int(blocks.z), cld(Int(blocks.y), rows)),
     GroupOrder(cld(Int64(1) << 32, rows), rows, 0, blocks.y))

# What the pass leaves with a kernel whose blocks can compute several levels, one after the other: this bit, and how many
# bytes a cell has on one level in all arrays that the kernel reaches. A block keeps what its next level needs again, so
# the more levels it has, the less is computed twice.
const GOES_UP_COLUMNS = 0x80000000

"""
    CUDACore.LEVELS_OF_A_BLOCK[] = levels

How many levels a block computes in kernels that can go up the columns. `1` launches them level by level, and `nothing`,
the default, takes many, but as few as leave enough blocks for the device. This is read at each launch, and no kernel is
compiled again.
"""
const LEVELS_OF_A_BLOCK = Ref{Union{Nothing,Int}}(nothing)

"""
    CUDACore.OPEN_PAGES[] = pages

How many pages of 2 MiB a launch may work on at the same time. `nothing`, the default, is right for ordinary memory.
Memory that the hardware compresses is several times slower where a launch works on too many of its pages. On an H100,
512 pages were as fast as ever: random lines, and a kernel with 17 arrays in blocks of 24 levels. With 1000 pages both
took much longer. So who puts arrays into such memory sets this. It is read at each launch.
"""
const OPEN_PAGES = Ref{Union{Nothing,Int}}(nothing)

"""
    pages_of_a_level(blocks::CuDim3, threads::CuDim3, multiprocessors, bytes_of_cell)

How many pages the blocks at work have open on a level, if a cell has `bytes_of_cell` on it, 4 in each array.
"""
function pages_of_a_level(blocks::CuDim3, threads::CuDim3, multiprocessors, bytes_of_cell)
    # as many warps as fit with 64 registers. A GPU starts blocks row by row, so they stand in a few rows
    at_work = 32 * multiprocessors ÷ cld(Int(threads.x) * threads.y * threads.z, 32)
    rows = min(cld(at_work, Int(blocks.x)), Int(blocks.y))
    pages_of_row = 4 * Int(blocks.x) * threads.x * threads.y / 2^21
    # (they begin somewhere on a page. Small levels share one)
    return bytes_of_cell / 4 * min(1 + rows * pages_of_row, blocks.y * pages_of_row)
end

"""
    levels_of_a_block(blocks::CuDim3, threads::CuDim3, multiprocessors; bytes_of_cell=0, pages=nothing)

How many levels a block goes up. The first level of each block costs most, because it computes what the others take from
below, but that is little from 16 levels on. And a device whose blocks end one after the other stands partly idle in its
last round. So a block has more than 16 levels only if that leaves eight rounds of all the 64 warps that a multiprocessor
holds, and always so few that two rounds are left.

On an H100 with 100 levels of 768x768 cells, blocks of 25 and 50 levels took 97 % of the time of whole columns, those of
10 levels 99 %, of 4 levels 106 %, and level by level 138 %.

With a limit of `pages`, no more levels than keep the launch on so many, as each block is at a level of its own.
"""
function levels_of_a_block(blocks::CuDim3, threads::CuDim3, multiprocessors; bytes_of_cell=0, pages=nothing)
    levels = Int(blocks.z)
    warps = levels * Int(blocks.x) * blocks.y * cld(Int(threads.x) * threads.y * threads.z, 32)
    round = 64 * multiprocessors
    most = min(levels, warps ÷ 2round, max(16, warps ÷ 8round))
    if pages !== nothing && bytes_of_cell > 0
        most = min(most, floor(Int, pages / pages_of_a_level(blocks, threads, multiprocessors, bytes_of_cell)))
    end
    # blocks of the same height, so that the highest ones don't set out for a few levels
    return cld(levels, cld(levels, max(most, 1)))
end

function in_columns(blocks::CuDim3, levels::Int)
    levels = clamp(levels, 1, Int(blocks.z))
    return (Int(blocks.x), Int(blocks.y), cld(Int(blocks.z), levels)), GroupOrder(0, 0, levels, blocks.z)
end

@inline function order_blocks(levels_in_use::UInt32, kwargs::NamedTuple)
    blocks = CuDim3(get(kwargs, :blocks, 1))
    # (a cooperative launch only has as many blocks as can run at once, and bands can have more)
    if levels_in_use != 0 && CuDim3(get(kwargs, :clustersize, 1)) == CuDim3(1) && !get(kwargs, :cooperative, false)
        return order_blocks(levels_in_use, blocks, CuDim3(get(kwargs, :threads, 1)))
    end
    return (Int(blocks.x), Int(blocks.y), Int(blocks.z)), IN_ORDER
end

@noinline function order_blocks(levels_in_use::UInt32, blocks::CuDim3, threads::CuDim3)
    # (nothing to share out)
    if blocks.x == 0 || blocks.y == 0 || blocks.z == 0
        return (Int(blocks.x), Int(blocks.y), Int(blocks.z)), IN_ORDER
    end
    if levels_in_use & GOES_UP_COLUMNS != 0
        # (the compiler has proved that a level finds its values below for as many levels as a launch can have groups. A launch with more
        # of them fails, as it does with one level for each group)
        blocks.z <= MAX_BLOCKS || return (Int(blocks.x), Int(blocks.y), Int(blocks.z)), IN_ORDER
        levels = @something LEVELS_OF_A_BLOCK[] levels_of_a_block(
            blocks, threads, attribute(device(), DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
            bytes_of_cell=levels_in_use & ~GOES_UP_COLUMNS, pages=OPEN_PAGES[])
        return in_columns(blocks, levels)
    end
    rows = band_rows(levels_in_use, blocks, threads, reused_l2())
    rows === nothing && return (Int(blocks.x), Int(blocks.y), Int(blocks.z)), IN_ORDER
    return in_bands(blocks, rows)
end

# what the compiler pass has left in the module
function levels_in_use(mod::LLVM.Module)
    haskey(mod.metadata, "launch.levels_in_use") || return UInt32(0)
    node = only(mod.metadata["launch.levels_in_use"].operands)
    return convert(UInt32, LLVM.Value(only(node.operands)))
end
