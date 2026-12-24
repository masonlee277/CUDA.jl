# leaving out the edges of a captured graph that no memory needs
#
# In a graph that was captured from one stream each operation waits for the one before it. Two launches that have
# nothing to do with each other can run at the same time: `b` only has to wait for an earlier `a` if `b` reads or
# writes memory that `a` writes, or writes memory that `a` reads. What a kernel does to its arrays is known from its
# code (see `argument_accesses`). Which memory they have is written down when it is launched, because a pointer in the
# arguments of a kernel doesn't tell: the first element of an array with other indices can lie anywhere.
#
# Whatever isn't known waits for all others, and all others wait for it.

# the bytes `[start, stop)` that an operation touches
const ByteRange = @NamedTuple{start::UInt, stop::UInt, read::Bool, written::Bool}

# the allocation that they are part of, and whether the host can use it, too
struct MemoryUse
    start::UInt
    stop::UInt
    on_host::Bool
    read::Bool
    written::Bool
end

# a kernel that was launched during a capture
struct CapturedLaunch
    handle::CUfunction
    # the numbers in its parameters, by parameter and offset, to find it in the graph (the first parameter is its state,
    # which is another one for every launch, and padding isn't in it)
    numbers::Vector{Tuple{Int,Int,Vector{UInt8}}}
    # the memory that it reads or writes, or why that isn't known
    uses::Union{String,Vector{MemoryUse}}
end

# write down a launch, as part of its submission (so that the launches are in the order of the graph)
@noinline function record_launch!(scope::Union{Nothing,CaptureScope}, @nospecialize(kernel::HostKernel),
                                  @nospecialize(arguments::Tuple))
    scope === nothing || scope.launches === nothing || push!(scope.launches, CapturedLaunch(kernel, arguments))
    return
end

# (Not compiled for each kernel. A model has a hundred of them, with arguments that take seconds to compile for)
Base.@nospecializeinfer function CapturedLaunch(@nospecialize(kernel::HostKernel), @nospecialize(arguments::Tuple))
    F, TT = typeof(kernel).parameters
    numbers, arrays = Tuple{Int,Int,Vector{UInt8}}[], Dict{Tuple{Int,Int},Union{Nothing,Tuple{UInt,UInt}}}()
    same_types, parameter = true, 0
    for (n, T) in enumerate(device_type(Tuple{F,TT.parameters...}).parameters)
        (isghosttype(T) || Core.Compiler.isconstType(T)) && continue
        parameter += 1
        x = n == 1 ? getfield(kernel, :f) : getfield(arguments, n - 1)
        same_types &= device_type(typeof(x)) === T
        same_types && write_down!(numbers, arrays, x, T, parameter, 0)
    end
    uses = if !same_types
        "an argument is converted for the launch"
    elseif kernel.param_spill !== nothing
        "some of its arguments are in memory"
    else
        used_memory(accessed_ranges(kernel.accesses, arrays))
    end
    return CapturedLaunch(kernel.fun.handle, numbers, uses)
end

# The numbers in a converted argument, and the memory of its arrays by the place of their pointers (`nothing` if it
# isn't known). `D` is the type that the kernel gets.
Base.@nospecializeinfer function write_down!(numbers, arrays, @nospecialize(x), @nospecialize(D::Type), parameter::Int, offset::Int)
    T = typeof(x)
    at = alias_pointer_offset(T)
    if at !== nothing && !haskey(arrays, (parameter, offset + Int(at)))
        arrays[parameter, offset+Int(at)] = alias_extent(x)
    end
    if x isa HostAliasedArg
        write_down!(numbers, arrays, getfield(x, :dev), D, parameter, offset)
    elseif fieldcount(T) > 0
        for i in 1:fieldcount(T)
            field = getfield(x, i)
            F = fieldtype(D, i)
            write_down!(numbers, arrays, field, F isa DataType ? F : typeof(field), parameter, offset + Int(fieldoffset(D, i)))
        end
    elseif isbitstype(T) && sizeof(T) > 0
        bytes = Vector{UInt8}(undef, sizeof(T))
        GC.@preserve x bytes unsafe_copyto!(pointer(bytes), ccall(:jl_value_ptr, Ptr{UInt8}, (Any,), x), sizeof(T))
        push!(numbers, (parameter, offset, bytes))
    end
    return
end

function accessed_ranges(accesses::ArgumentAccesses, arrays)
    accesses isa String && return accesses
    ranges = ByteRange[]
    for (; parameter, offset, read, written) in accesses
        place = (Int(parameter), Int(offset))
        haskey(arrays, place) || return "parameter $parameter has a pointer at byte $offset that isn't an array"
        range = arrays[place]
        range === nothing && return "parameter $parameter has an array at byte $offset that doesn't know its size"
        start, stop = range
        # (whoever uses an array without elements may mean what lies there)
        start < stop || return "parameter $parameter has an array at byte $offset that is empty, and its code uses it"
        push!(ranges, (; start, stop, read, written))
    end
    return ranges
end


## places

const NOT_IN_ONE_PLACE = "it uses memory that isn't part of one allocation"

# The allocations of what an operation touches. A launch asks for them while its arrays are alive: a kernel may leave its
# view of an array, but not the allocation behind it, and later that memory may be several smaller ones. The first byte of
# the array is asked for, as the pointer in the arguments can lie in the memory of another one.
used_memory(unknown::String) = unknown
function used_memory(ranges::Vector{ByteRange})
    uses = MemoryUse[]
    for range in ranges
        use = MemoryUse(range)
        use === nothing && return NOT_IN_ONE_PLACE
        push!(uses, use)
    end
    return uses
end

function MemoryUse((; start, stop, read, written)::ByteRange)
    base, bytes, type, managed = Ref{CUdeviceptr}(), Ref{Csize_t}(), Ref{CUmemorytype}(), Ref{Cint}(0)
    address = reinterpret(CUdeviceptr, start)
    unchecked_cuMemGetAddressRange_v2(base, bytes, address) == SUCCESS || return nothing
    first, last = UInt(base[]), UInt(base[]) + UInt(bytes[])
    first <= start < stop <= last || return nothing
    unchecked_cuPointerGetAttribute(type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, address) == SUCCESS || return nothing
    unchecked_cuPointerGetAttribute(managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, address) == SUCCESS || return nothing
    return MemoryUse(first, last, type[] != CU_MEMORYTYPE_DEVICE || managed[] != 0, read, written)
end

# All memory that the operations of a graph use. Pieces that overlap are one place, so two operations that touch the same
# byte always meet in the same place, whatever has happened to that memory during the capture. All
# memory that the host can use is one place as well: it may have another address there.
struct Places
    starts::Vector{UInt}
    stops::Vector{UInt}
    numbers::Vector{Int}
end
const HOST = 0

function Places(uses)
    places = Places(UInt[], UInt[], Int[])
    for use in sort!(collect(MemoryUse, uses); by=use -> use.start)
        if !isempty(places.stops) && use.start < places.stops[end]
            places.stops[end] = max(use.stop, places.stops[end])
            use.on_host && (places.numbers[end] = HOST)
        else
            push!(places.starts, use.start)
            push!(places.stops, use.stop)
            push!(places.numbers, use.on_host ? HOST : length(places.starts))
        end
    end
    return places
end

# (every use was given to `Places`, so it has one)
place_of(places::Places, use::MemoryUse) = places.numbers[searchsortedlast(places.starts, use.start)]


## operations

# The memory that a fill or a copy uses, or why it isn't known. These touch exactly the bytes that they name, so it is
# enough to ask when the capture has ended.
function used_memory(fill::CUDA_MEMSET_NODE_PARAMS)
    bytes = fill.width * fill.elementSize + (max(fill.height, 1) - 1) * fill.pitch
    return used_memory([ByteRange((UInt(fill.dst), UInt(fill.dst) + UInt(bytes), false, true))])
end

function used_memory(copy::CUDA_MEMCPY3D)
    from = end_of_copy(copy, copy.srcMemoryType, copy.srcDevice, copy.srcXInBytes, copy.srcY, copy.srcZ, copy.srcPitch, copy.srcHeight, true)
    to = end_of_copy(copy, copy.dstMemoryType, copy.dstDevice, copy.dstXInBytes, copy.dstY, copy.dstZ, copy.dstPitch, copy.dstHeight, false)
    return from === nothing || to === nothing ? NOT_IN_ONE_PLACE : [from, to]
end

# where a copy reads or writes
function end_of_copy(copy, type, address, x, y, z, pitch, height, read)
    # (one address is as good as another, as all memory of the host is one place)
    type == CU_MEMORYTYPE_HOST && return MemoryUse(typemax(UInt) - 1, typemax(UInt), true, read, !read)
    type in (CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_UNIFIED) || return nothing
    # (the address isn't the first byte of a part. A copy of one row doesn't need a pitch)
    start = UInt(address) + x + pitch * (y + height * z)
    stop = start + copy.WidthInBytes + pitch * (max(copy.Height, 1) - 1 + height * (max(copy.Depth, 1) - 1))
    return MemoryUse(ByteRange((UInt(start), UInt(stop), read, !read)))
end

# An operation of a graph, and the places that it reads and writes. `unknown` says why they aren't known.
struct GraphOperation
    name::String
    reads::BitSet
    writes::BitSet
    unknown::Union{Nothing,String}
end
GraphOperation(name, unknown::String) = GraphOperation(name, BitSet(), BitSet(), unknown)

function GraphOperation(places::Places, name::String, uses::Vector{MemoryUse})
    reads, writes = BitSet(), BitSet()
    for use in uses
        use.read && push!(reads, place_of(places, use))
        use.written && push!(writes, place_of(places, use))
    end
    return GraphOperation(name, reads, writes, nothing)
end
GraphOperation(::Places, name::String, unknown::String) = GraphOperation(name, unknown)

have_to_wait(a::GraphOperation, b::GraphOperation) =
    a.unknown !== nothing || b.unknown !== nothing || !isdisjoint(a.writes, b.writes) ||
    !isdisjoint(a.writes, b.reads) || !isdisjoint(a.reads, b.writes)

# The pairs `(i, j)` where operation `j` has to wait for `i`, without those that follow from others. The same
# operations always give the same list in the same order: the driver only updates graphs that were made alike.
function needed_edges(operations::Vector{GraphOperation})
    before, edges = [BitSet() for _ in operations], Tuple{Int,Int}[]
    for j in eachindex(operations), i in j-1:-1:1
        i in before[j] && continue
        have_to_wait(operations[i], operations[j]) || continue
        push!(edges, (i, j))
        push!(before[j], i)
        union!(before[j], before[i])
    end
    return edges
end


## graphs

# Leave out the edges of a graph that was just captured with these launches. If it isn't a chain, or if the launches
# aren't those of the graph (e.g., because somebody called the driver), all edges stay.
function leave_out_edges!(graph::CuGraph, launches::Vector{Any})
    driver_version() >= v"12.3" || return graph
    @lock graph.lock context!(graph.ctx) do
        today = edges_of(graph)
        chain = in_order(nodes(graph), today...)
        operations = chain === nothing ? nothing : graph_operations(chain, launches)
        if operations === nothing
            graph.report = (; operations=length(graph), edges=length(first(today)), unknown=["the graph" => "it can't be compared with what was launched"])
            return graph
        end
        edges = needed_edges(operations)
        needed = Set(edges)
        # (first the new ones, so that no operation is ever without an edge that it needs)
        change_edges!(cuGraphAddDependencies_v2, graph, chain, filter(((i, j),) -> j != i + 1, edges))
        change_edges!(cuGraphRemoveDependencies_v2, graph, chain, [(i, i + 1) for i in 1:length(chain)-1 if !((i, i + 1) in needed)])
        graph.edges = edges
        graph.report = (; operations=length(chain), edges=length(edges),
                          unknown=[o.name => o.unknown for o in operations if o.unknown !== nothing])
        return graph
    end
end

function graph_operations(chain, launches)
    names, uses, launched = String[], Union{String,Vector{MemoryUse}}[], 0
    for node in chain
        type = nodetype(node)
        if type == CU_GRAPH_NODE_TYPE_KERNEL
            params = Ref{CUDA_KERNEL_NODE_PARAMS}()
            cuGraphKernelNodeGetParams_v2(node, params)
            launched += 1
            launched <= length(launches) && is_launch(params[], launches[launched]) || return nothing
            name = Ref{Cstring}()
            cuFuncGetName(name, params[].func)
            push!(names, unsafe_string(name[]))
            push!(uses, launches[launched].uses)
        elseif type == CU_GRAPH_NODE_TYPE_MEMSET
            params = Ref{CUDA_MEMSET_NODE_PARAMS}()
            cuGraphMemsetNodeGetParams(node, params)
            push!(names, "fill")
            push!(uses, used_memory(params[]))
        elseif type == CU_GRAPH_NODE_TYPE_MEMCPY
            params = Ref{CUDA_MEMCPY3D}()
            cuGraphMemcpyNodeGetParams(node, params)
            push!(names, "copy")
            push!(uses, used_memory(params[]))
        else
            push!(names, string(type))
            push!(uses, "it is neither a kernel nor a copy nor a fill")
        end
    end
    launched == length(launches) || return nothing
    places = Places(Iterators.flatten(use for use in uses if use isa Vector))
    return GraphOperation[GraphOperation(places, name, use) for (name, use) in zip(names, uses)]
end

# is it the same function with the same arguments? (two launches that agree in both do the same to memory)
function is_launch(node::CUDA_KERNEL_NODE_PARAMS, launch::CapturedLaunch)
    node.func == launch.handle || return false
    parameters = convert(Ptr{Ptr{UInt8}}, node.kernelParams)
    return all(launch.numbers) do (parameter, offset, bytes)
        there = unsafe_load(parameters, parameter + 1) + offset
        all(i -> unsafe_load(there, i) == bytes[i], eachindex(bytes))
    end
end

function edges_of(graph::CuGraph)
    count = Ref{Csize_t}(0)
    cuGraphGetEdges_v2(graph, C_NULL, C_NULL, C_NULL, count)
    from, to = Vector{CUgraphNode}(undef, count[]), Vector{CUgraphNode}(undef, count[])
    data = Vector{CUgraphEdgeData}(undef, count[])
    count[] > 0 && cuGraphGetEdges_v2(graph, from, to, data, count)
    return from, to, data
end

# the nodes of a chain from its first to its last one, or `nothing` if it is another graph
function in_order(nodes, from, to, data)
    isempty(nodes) && return nodes
    length(from) == length(nodes) - 1 && all(==(edge_data(:completion)), data) || return nothing
    next = Dict(zip(from, to))
    length(next) == length(from) && allunique(to) || return nothing
    by_handle = Dict(node.handle => node for node in nodes)
    handle = only(setdiff(keys(by_handle), to))
    chain = [by_handle[handle]]
    while haskey(next, handle)
        handle = next[handle]
        push!(chain, by_handle[handle])
    end
    return length(chain) == length(nodes) ? chain : nothing
end

function change_edges!(change, graph::CuGraph, chain, edges)
    isempty(edges) && return
    from, to = [chain[i].handle for (i, _) in edges], [chain[j].handle for (_, j) in edges]
    change(graph, from, to, [edge_data(:completion) for _ in from], length(from))
    return
end
