# launches in a graph that start only as many blocks as a list needs
#
# The number of blocks is part of a captured launch, but how long a list is, is only known when the graph runs. So a small
# kernel in front of the launch reads the length and sets the number of blocks.

# (At least one block, as a launch without blocks isn't valid, and never more than were captured: NVIDIA doesn't say
# whether a launch may grow. If the size can't be set, the launch would keep the one of an earlier list, so stop.)
function set_blocks!(node::CUgraphDeviceNode, entries, per_block, most)
    blocks = clamp(cld(Int64(@inbounds entries[1]), per_block), 1, most)
    cudaGraphKernelNodeSetGridDim(node, dim3(blocks % UInt32, UInt32(1), UInt32(1))) == cudaSuccess ||
        ccall("llvm.trap", llvmcall, Cvoid, ())
    return
end

"""
    CUDACore.launch_for_entries(f, entries::CuArray{<:Integer}, per_block)

Call `f`, which launches one kernel that visits a list, with enough blocks for the longest possible one. If that launch is
captured, only as many of its blocks start as the list needs when the graph is launched: `entries[1]` is its length,
`per_block` entries are visited by each block, and at least one block starts. The kernel still has to compare with the
length, as the last block isn't full.

Outside of a capture, and with a driver before CUDA 12.4, all blocks start. A graph with such a launch can only be
instantiated once, and not be used to [`update`](@ref) another one or be updated.
"""
function launch_for_entries(f, entries::CuArray{<:Integer}, per_block::Integer)
    driver_version() >= v"12.4" || return f()
    # (compiled before a capture begins, as a graph is usually captured after its work was done once)
    set_size = @cuda launch=false set_blocks!(CUgraphDeviceNode(C_NULL), entries, Int64(per_block), Int64(1))
    scope = current_capture_scope()
    scope === nothing && return f()
    return capture_submission() do
        before = capture_frontier(scope.stream)
        result = f()
        behind = capture_frontier(scope.stream)
        behind == before && return result           # nothing was launched, or the capture has failed
        node = only(behind)
        Set(dependencies_of(node)) == Set(before) || throw(ArgumentError("`f` has to launch one kernel"))
        changeable = changeable_node(node)
        changeable === nothing || launch_in_front!(scope, before, node, entries) do most
            set_size(changeable, entries, Int64(per_block), most; threads=1)
        end
        return result
    end
end

function dependencies_of(node::CUgraphNode)
    count = Ref{Csize_t}(0)
    cuGraphNodeGetDependencies_v2(node, C_NULL, C_NULL, count)
    nodes, edges = Vector{CUgraphNode}(undef, count[]), Vector{CUgraphEdgeData}(undef, count[])
    count[] > 0 && cuGraphNodeGetDependencies_v2(node, nodes, edges, count)
    return nodes
end

# what a kernel has to know to change the launch, or `nothing` if the driver can't do that
function changeable_node(node::CUgraphNode)
    value = Ref(CUkernelNodeAttrValue(ntuple(_ -> 0x00, sizeof(CUkernelNodeAttrValue))))
    GC.@preserve value begin
        updatable = Base.unsafe_convert(Ptr{CUkernelNodeAttrValue}, value).deviceUpdatableKernelNode
        updatable.deviceUpdatable = 1
        res = unchecked_cuGraphKernelNodeSetAttribute(node, CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, value)
        res == ERROR_NOT_SUPPORTED && return nothing
        res == SUCCESS || throw_api_error(res)
        cuGraphKernelNodeGetAttribute(node, CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, value)
        return unsafe_load(updatable.devNode)
    end
end

# Launch the small kernel, which needs to know `node`, but has to run before it. So move it: `before`, small, `node`
function launch_in_front!(launch, scope::CaptureScope, before::Vector{CUgraphNode}, node::CUgraphNode, entries)
    stream, graph, params = scope.stream, Ref{CUgraph}(), Ref{CUDA_KERNEL_NODE_PARAMS}()
    cuStreamGetCaptureInfo_v3(stream, Ref{CUstreamCaptureStatus}(), C_NULL, graph, C_NULL, C_NULL, Ref{Csize_t}())
    cuGraphKernelNodeGetParams_v2(node, params)
    # (only their number is set, so a second dimension would be lost)
    params[].gridDimY == params[].gridDimZ == 1 || throw(ArgumentError("`f` has to launch its blocks in one dimension"))
    edges(n) = Base.fill(edge_data(:completion), n)
    continue_behind(nodes) = cuStreamUpdateCaptureDependencies_v2(stream, nodes, edges(length(nodes)), length(nodes),
                                                                  CU_STREAM_SET_CAPTURE_DEPENDENCIES)
    continue_behind(before)
    launch(Int64(params[].gridDimX))
    small = capture_frontier(stream)
    cuGraphAddDependencies_v2(graph[], small, [node], edges(1), 1)
    isempty(before) || cuGraphRemoveDependencies_v2(graph[], before, Base.fill(node, length(before)), edges(length(before)), length(before))
    continue_behind([node])
    scope.sets_sizes = true
    scope.launches === nothing || write_down_size!(scope.launches, node, entries)
    return
end

# For `leave_out_edges!`, the size of a launch is memory of its own, which the small kernel writes and the launch reads.
# Nothing else has the address of the node. (What the small kernel does isn't known from its code: it calls the driver's library.)
function write_down_size!(launches::Vector{Any}, node::CUgraphNode, entries)
    sized, small = launches[end-1:end]
    size(; read) = MemoryUse(UInt(node), UInt(node) + 1, false, read, !read)
    sized.uses isa Vector && push!(sized.uses, size(read=true))
    start = UInt(pointer(entries))
    uses = used_memory([ByteRange((start, start + UInt(sizeof(eltype(entries))), true, false))])
    uses isa Vector && push!(uses, size(read=false))
    launches[end-1:end] = [CapturedLaunch(small.handle, small.numbers, uses), sized]
    return
end
