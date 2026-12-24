# which arrays of its arguments a kernel reads, and which it writes
#
# A captured graph can run two launches at the same time if neither touches what the other one writes, see
# `needed_edges!`.

"""
    ArgumentAccess(parameter, offset, read, written)

A kernel may read or write memory through the pointer that is `offset` bytes into one of its parameters,
which are counted from 0 as in `cuLaunchKernel`.
"""
struct ArgumentAccess
    parameter::Int32
    offset::Int32
    read::Bool
    written::Bool
end

# or the reason why they aren't known
const ArgumentAccesses = Union{String,Vector{ArgumentAccess}}

"""
    argument_accesses(job::CompilerJob, entry::LLVM.Function)

The memory that a kernel reads and writes, by the pointers in its arguments: a vector of `ArgumentAccess`,
or a string that says why it isn't known. This takes the code as it is handed to the back-end.

What a kernel writes to report an exception isn't in it. It isn't part of an array, and only the host reads
it.
"""
function argument_accesses(@nospecialize(job::CompilerJob), entry::LLVM.Function)
    pointers = GPUCompiler.ArgumentPointers(job, entry; post_optimization=true)
    # (it is the first parameter)
    exception_record = GPUCompiler.kernel_state_type(job) === KernelState ? (1, Int(fieldoffset(KernelState, 1))) : nothing
    found = Dict{Tuple{Int,Int},Tuple{Bool,Bool}}()
    for f in pointers.functions, bb in f.blocks, inst in bb.instructions
        accesses = GPUCompiler.memory_accesses(inst)
        accesses isa String && return first(accesses, 300)
        for (address, read, written) in accesses
            # (shared memory, constants, the stack, and parameters)
            address.value_type isa LLVM.PointerType && address.value_type.addrspace in (3, 4, 5, 101) && continue
            if GPUCompiler.parameter_address(pointers, address) !== nothing
                written || continue
                return "a store to a parameter"
            end
            origins = GPUCompiler.pointers_of(pointers, address)
            origins === nothing && return first("an address that can't be traced: $(lstrip(string(inst)))", 300)
            isempty(origins) && return first("an address that is made of numbers: $(lstrip(string(inst)))", 300)
            for origin in origins
                (origin == exception_record || first(origin) == 0) && continue            # memory of its own
                found[origin] = (read, written) .| get(found, origin, (false, false))
            end
        end
    end
    return sort!([ArgumentAccess(parameter - 1, offset, access...) for ((parameter, offset), access) in found];
                 by=a -> (a.parameter, a.offset))
end

const ACCESS_FORMS = Ref{Any}(nothing)      # COUNT ONLY, NOT TO BE COMMITTED
