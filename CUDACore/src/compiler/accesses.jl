# which arguments a kernel accesses
#
# The final IR of a kernel tells which of the device arrays in its arguments it reads, and which
# it writes. Together with the memory those arrays cover at launch, that is all the memory the
# kernel uses. Captured graphs record this, so that operations which don't depend on each other
# can run in another order, or at the same time (see `GRAPH_REWRITE_HOOK`).
#
# A missed access would make that a race, so this only reports kernels of which every access has
# been attributed to an argument. It relies on accesses through an array staying within its
# bounds, like `alias_key` does.

struct AccessAnalysis
    origins::GPUCompiler.ArgumentOrigins
    # the array that is stored at an offset into an LLVM parameter
    arrays::Dict{Tuple{Int,Int},Int}
    # LLVM parameters that point to the contents of an argument, rather than being one
    by_reference::Set{Int}
    # the LLVM parameter with the kernel state, which isn't an argument in the source
    state::Int
    accesses::ArgumentAccesses
end

"""
    argument_accesses(job, mod::LLVM.Module) -> Union{Nothing,ArgumentAccesses}

Determine which arguments the kernel in `mod` accesses, given the IR that is passed to the
back-end. Returns `nothing` when the kernel may also access other memory.
"""
function argument_accesses(@nospecialize(job::AnyCUDAJob), mod::LLVM.Module)
    kernels = filter(f -> f.callconv == LLVM.CallConv.PTXKernel, collect(mod.functions))
    length(kernels) == 1 || return nothing
    entry = only(kernels)

    args = GPUCompiler.classify_arguments(job, entry.function_type; post_optimization=true)
    params = Dict{LLVM.Argument,Int}()
    by_reference = Set{Int}()
    state = 0
    for arg in args
        arg.idx === nothing && continue
        arg.cc == GPUCompiler.KERNEL_STATE && (state = arg.idx)
        params[entry.parameters[arg.idx]] = arg.idx
        arg.cc in (GPUCompiler.BITS_REF, GPUCompiler.KERNEL_STATE) && push!(by_reference, arg.idx)
    end
    arrays = Dict{Tuple{Int,Int},Int}()
    leaves = Base.invoke_in_world(job.world, _alias_leaves, job.source.specTypes)
    for (j, (position, offset, _)) in enumerate(leaves)
        idx = args[position + 1].idx
        idx === nothing || (arrays[(idx, offset)] = j)
    end

    origins = GPUCompiler.ArgumentOrigins(mod.datalayout, params, Dict{LLVM.Value,Any}())
    n = length(leaves)
    analysis = AccessAnalysis(origins, arrays, by_reference, state,
                              ArgumentAccesses(falses(n), falses(n)))
    return attribute_accesses!(analysis, entry) ? analysis.accesses : nothing
end

# attribute all accesses by a function, returning whether that was possible. `visited` contains the
# functions that were analyzed before, and whether that was for a call that always `aborts`.
function attribute_accesses!(analysis::AccessAnalysis, f::LLVM.Function,
                             visited=Set{Tuple{LLVM.Function,Bool}}(), aborts::Bool=false)
    (f, aborts) in visited && return true
    push!(visited, (f, aborts))
    aborting = aborting_blocks(f)
    for bb in f.blocks, inst in bb.instructions
        # synchronizing with other threads can order accesses that aren't the kernel's own.
        # reporting an exception does so too, but then there are no results to protect.
        aborts_here = aborts || bb in aborting
        aborts_here || !may_synchronize(inst) || return false
        attributed = if inst isa LLVM.LoadInst
            attribute!(analysis, inst.operands[1]; reads=true)
        elseif inst isa LLVM.StoreInst
            attribute!(analysis, inst.operands[2]; writes=true)
        elseif inst isa LLVM.AtomicRMWInst || inst isa LLVM.AtomicCmpXchgInst
            attribute!(analysis, inst.operands[1]; reads=true, writes=true)
        elseif inst isa LLVM.CallBase
            attribute_call!(analysis, inst, visited, aborts_here)
        else
            true
        end
        attributed || return false
    end
    return true
end

may_synchronize(inst::LLVM.Instruction) =
    GPUCompiler.orders_memory(inst) ||
    inst isa LLVM.StoreInst && (inst.volatile || LLVM.isatomic(inst))

# the blocks from which a thread never returns, as happens after an exception
function aborting_blocks(f::LLVM.Function)
    aborting = Set{LLVM.BasicBlock}()
    changed = true
    while changed
        changed = false
        for bb in f.blocks
            bb in aborting && continue
            term = LLVM.terminator(bb)
            successors = term isa LLVM.UnreachableInst ? [] : collect(bb.successors)
            if term isa LLVM.UnreachableInst || (!isempty(successors) && all(in(aborting), successors))
                push!(aborting, bb)
                changed = true
            end
        end
    end
    return aborting
end

function attribute!(analysis::AccessAnalysis, ptr::LLVM.Value; reads::Bool=false,
                    writes::Bool=false)
    is_private_memory(ptr) && return true
    origin = GPUCompiler.pointer_origin(analysis.origins, ptr)
    if origin isa Tuple
        # the kernel state only points to memory that is used for reporting exceptions
        origin[1] == analysis.state && return true
        j = get(analysis.arrays, origin, nothing)
        j === nothing && return false
        reads && (analysis.accesses.reads[j] = true)
        writes && (analysis.accesses.writes[j] = true)
        return true
    end
    # arguments themselves are immutable
    location = GPUCompiler.address_origin(analysis.origins, ptr)
    return !writes && location !== nothing && location[1] in analysis.by_reference
end

# whether a pointer refers to memory that only this launch uses, or that never changes
function is_private_memory(ptr::LLVM.Value)
    ptr.value_type isa LLVM.PointerType || return false
    as = LLVM.addrspace(ptr.value_type)
    if as == AS.Shared || as == AS.Local || as == 101 #= parameters =#
        return true
    elseif as == AS.Constant
        # the host can write to constant memory that isn't initialized by the module
        base = ptr
        while base isa LLVM.GetElementPtrInst || base isa LLVM.ConstantExpr ||
              base isa LLVM.AddrSpaceCastInst || base isa LLVM.BitCastInst
            base = base.operands[1]
        end
        return base isa LLVM.GlobalVariable && LLVM.isconstant(base) &&
               !isdeclaration(base) && !base.externally_initialized
    end
    return GPUCompiler.is_non_argument_storage(ptr)
end

function attribute_call!(analysis::AccessAnalysis, call::LLVM.CallBase, visited, aborts::Bool)
    callee = call.called_operand
    callee isa LLVM.InlineAsm && return attribute_assembly!(analysis, call, callee)
    callee isa LLVM.Function || return false

    name = callee.name
    args = LLVM.arguments(call)
    if startswith(name, "llvm.memcpy") || startswith(name, "llvm.memmove")
        return attribute!(analysis, args[1]; writes=true) &&
               attribute!(analysis, args[2]; reads=true)
    elseif startswith(name, "llvm.memset")
        return attribute!(analysis, args[1]; writes=true)
    elseif startswith(name, r"llvm\.nvvm\.(tex|tld4|suld|sust)\.")
        return false
    elseif startswith(name, "llvm.nvvm.barrier") || startswith(name, "llvm.lifetime.") ||
           name in GPUCompiler.NON_ARGUMENT_WRITING_CALLS
        return true
    elseif !isdeclaration(callee)
        bound = (callee, true) in visited || (callee, false) in visited
        return bind_parameters!(analysis, args, callee, bound) &&
               attribute_accesses!(analysis, callee, visited, aborts)
    end
    effects = LLVM.effective_memory_effects(call) & GPUCompiler._argument_memory_mask()
    return effects.access == :none
end

# let the parameters of a function stand for the parameters of the kernel, or the pointers derived
# from them, that a call passes. returns whether that agrees with calls that are already `bound`.
function bind_parameters!(analysis::AccessAnalysis, args, callee::LLVM.Function, bound::Bool)
    (; params, cache) = analysis.origins
    for (param, arg) in zip(callee.parameters, args)
        if haskey(params, arg)
            bound && get(params, param, nothing) != params[arg] && return false
            params[param] = params[arg]
        elseif param.value_type isa LLVM.PointerType
            origin = GPUCompiler.pointer_origin(analysis.origins, arg)
            bound && (haskey(params, param) || get(cache, param, nothing) != origin) && return false
            cache[param] = origin
        elseif haskey(params, param)
            return false
        end
    end
    return true
end

# PTX instructions put the address of a memory operand in brackets
function attribute_assembly!(analysis::AccessAnalysis, call::LLVM.CallBase, asm::LLVM.InlineAsm)
    # (LLVM only has an API for this since version 18)
    text = match(r"^[^\"]* asm [^\"]*\"([^\"]*)\", \"([^\"]*)\"", string(asm))
    text === nothing && return false
    code, constraints = text
    occursin(r"call|fence|membar", code) && return false
    occursin('[', code) || return true

    # (an instruction that orders other accesses has that in front of the address space)
    instruction = match(r"^(ld|st|red)\.global[^;\[]*\[\$(\d+)[^;\[]*;$", code)
    instruction === nothing && return false
    # operands are numbered starting with the outputs
    address = parse(Int, instruction[2]) - count('=', constraints) + 1
    kind = instruction[1]
    args = LLVM.arguments(call)
    return address in eachindex(args) &&
           attribute!(analysis, args[address]; reads = kind != "st", writes = kind != "ld")
end

# the results are passed on to `emit_ptx` as metadata of the module, with a character for each
# array: the sum of 1 if it is read, and 2 if it is written
const ACCESSES_METADATA = "cuda.argument_accesses"

function store_accesses!(mod::LLVM.Module, accesses::ArgumentAccesses)
    code = String(UInt8('0') .+ accesses.reads .+ 0x02 .* accesses.writes)
    push!(get!(mod.metadata, ACCESSES_METADATA).operands, MDNode([MDString(code)]))
    return
end

function stored_accesses(mod::LLVM.Module)
    haskey(mod.metadata, ACCESSES_METADATA) || return nothing
    code = codeunits(convert(String, only(only(mod.metadata[ACCESSES_METADATA].operands).operands)))
    return ArgumentAccesses((code .& 0x01) .!= 0, (code .& 0x02) .!= 0)
end


## at launch

"""
    MemoryAccesses

The memory that a captured operation may read and write, as ranges `(start, stop)` of addresses
that don't include `stop`. The operation is certain to replace all contents of the memory in
`overwrites`. For kernels, `blocks` is the number of blocks, and `stream` the captured stream.
"""
struct MemoryAccesses
    reads::Vector{NTuple{2,UInt}}
    writes::Vector{NTuple{2,UInt}}
    overwrites::Vector{NTuple{2,UInt}}
    blocks::Int
    stream::Union{Nothing,CuStream}
end

# whether an operation with accesses `new` only uses memory that one with accesses `old` uses
function covers(old::MemoryAccesses, new::MemoryAccesses)
    within(ranges, outer) = all(((start, stop),) -> start >= stop ||
                                any(((a, b),) -> a <= start && stop <= b, outer), ranges)
    return within(new.reads, [old.reads; old.writes]) && within(new.writes, old.writes)
end

# the memory that launching a kernel with the given (converted) arguments uses, or `nothing` if
# that isn't known. `copies` is the memory that arguments were passed through, if any.
function memory_accesses(kernel, arguments::Tuple, copies, blocks::CuDim, stream::CuStream)
    accesses = kernel.fun.accesses
    accesses isa ArgumentAccesses || return nothing
    kernel.param_spill === nothing || copies isa NTuple{2,UInt} || return nothing
    starts, stops = UInt[], UInt[]
    _push_alias_extents!(starts, stops, kernel.f, typemax(Int))
    _push_field_alias_extents!(starts, stops, arguments, typemax(Int))
    length(starts) == length(accesses.reads) || return nothing
    extents = collect(zip(starts, stops))
    reads = extents[accesses.reads]
    kernel.param_spill === nothing || push!(reads, copies)
    dim = CuDim3(blocks)
    return MemoryAccesses(reads, extents[accesses.writes], NTuple{2,UInt}[],
                          Int(dim.x) * Int(dim.y) * Int(dim.z), stream)
end
