## register limits that make a kernel spill too much
#
# With fewer registers per thread, more warps run at a time. What doesn't fit in registers spills to
# local memory, which is fast only as long as it stays in the L1 cache. That depends on all warps
# together, so the compiler policy can't know it when it chooses a limit. If the spills of a kernel
# take too much of the cache, it is assembled again with more registers.

# Bytes of the L1 cache that each warp needs for what it loads from elsewhere. Spills can take the
# rest, up to half of the cache. `RAISE_REGISTER_LIMIT` says where these numbers are from.
const LOADED_BY_WARP = 2048

# bytes of L1 cache in a streaming multiprocessor, where shared memory leaves it the most room
function l1_cache_size(sm::SMVersion)
    v = base_version(sm)
    kib = v < v"7.0"           ? 24 :
          v < v"7.5"           ? 128 :
          v < v"8.0"           ? 64 :
          v < v"8.6"           ? 192 :
          v"9.0" <= v < v"12.0" ? 256 : 128
    return 1024 * kib
end

# Each of the four parts of a multiprocessor has 512 registers for each of the 32 threads of a warp,
# gives them to a warp in eights, and holds at most 16 warps.
const REGISTERS_PER_PART = 512
const MAX_REGISTERS = 253
warps_per_part(registers) = min(fld(REGISTERS_PER_PART, 8 * cld(registers, 8)), 16)
max_registers(warps_per_part) = min(8 * fld(REGISTERS_PER_PART, 8 * warps_per_part), MAX_REGISTERS)
const MIN_WARPS_PER_PART = warps_per_part(MAX_REGISTERS)

# the bytes that a thread can spill, if as many warps run as fit with `registers` each
function spill_budget(sm::SMVersion, registers)
    warps = 4 * warps_per_part(registers)
    cache = l1_cache_size(sm)
    return max(min(cache / 2, cache - warps * LOADED_BY_WARP), 0) / (32 * warps)
end

# A higher register limit for a kernel that was assembled with `limit`, or `nothing` if its spills fit
# in the cache. `log` is what `ptxas --verbose` reported about it.
function raised_register_limit(sm::SMVersion, limit::Int, asm::AbstractString, log::AbstractString)
    stack = match(r"(\d+) bytes cumulative stack size", log)
    registers = match(r"Used (\d+) registers", log)
    (stack === nothing || registers === nothing) && return nothing
    # (arrays of the kernel itself are on the stack, too)
    arrays = sum(m -> parse(Int, m[1]), eachmatch(r"__local_depot\d+\[(\d+)\]", asm); init=0)
    spilled = parse(Int, stack[1]) - arrays
    spilled > spill_budget(sm, parse(Int, registers[1])) || return nothing

    # Each step makes room for one warp less in each part. Skip those that can't be enough, because
    # assembling takes time: another register saves four to six bytes, and hardly more than eight.
    for warps in warps_per_part(limit)-1:-1:MIN_WARPS_PER_PART
        higher = max_registers(warps)
        higher > limit && spilled - 8 * (higher - limit) <= spill_budget(sm, higher) &&
            return higher
    end
    return limit < MAX_REGISTERS ? MAX_REGISTERS : nothing
end

with_register_limit(asm::AbstractString, limit::Int) = replace(asm, r"\.maxnreg \d+" => ".maxnreg $limit")
