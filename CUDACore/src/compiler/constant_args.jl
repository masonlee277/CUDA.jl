# Compiling kernels for the values of their constant arguments
#
# Structures of numbers, such as the parameters of a model, rarely change between launches. A kernel
# is compiled for their values, which are part of what identifies the compiled kernel, so that a
# launch with other values compiles another one. Structures with values that do change would compile
# a kernel each time. They stop doing so after `MAX_CONSTANT_VARIANTS` values.

"""
    CUDACore.is_constant_struct(::Type{T}) -> Bool

Whether kernels should be compiled for the value of arguments of type `T`. By default, these are
structures of at most 512 bytes that hold plain numbers, but not numbers by themselves, or tuples
of them, as these are more likely to change. Define `CUDACore.is_time_varying(::Type{T}) = true` for
other structures that change between launches.
"""
Base.@assume_effects :foldable function is_constant_struct(::Type{T}) where {T}
    isbitstype(T) && 0 < sizeof(T) <= 512 && !is_time_varying(T) || return false
    T <: Union{Tuple, NamedTuple} && return all(is_constant_struct, fieldtypes(T))
    return !(T <: Union{Number, AbstractArray, Ptr, LLVMPtr}) && fieldcount(T) > 0 && !holds_pointer(T)
end

is_time_varying(::Type) = false

Base.@assume_effects :foldable holds_pointer(::Type{T}) where {T} =
    T <: Union{Ptr, LLVMPtr, AbstractArray} || any(holds_pointer, fieldtypes(T))

# the values of some arguments of a kernel, and their positions in its signature
struct ConstantArguments{P, V<:Tuple}
    values::V
end

@inline function ConstantArguments(arguments::Tuple, first_position::Val)
    positions, values = constant_positions(arguments, first_position)
    return isempty(values) ? nothing : ConstantArguments{positions, typeof(values)}(values)
end
@inline constant_positions(::Tuple{}, ::Val) = ((), ())
@inline function constant_positions(arguments::Tuple, ::Val{i}) where {i}
    positions, values = constant_positions(Base.tail(arguments), Val(i + 1))
    x = first(arguments)
    return is_constant_struct(typeof(x)) ? ((i, positions...), (x, values...)) : (positions, values)
end

GPUCompiler.constant_arguments(@nospecialize(job::CompilerJob{PTXCompilerTarget, CUDACompilerParams})) =
    constant_pairs(job.config.params.constants)
constant_pairs(::Nothing) = ()
constant_pairs(constants::ConstantArguments{P}) where {P} = map(Pair{Int, Any}, P, constants.values)

const CONSTANT_ARGUMENTS = Ref(true)
const MAX_CONSTANT_VARIANTS = 4
const CONSTANT_VARIANTS = Dict{Tuple{Type, Type}, Vector{Any}}()
const CONSTANT_VARIANTS_LOCK = ReentrantLock()

# The arguments to compile a kernel for, or nothing if it has none, or if they keep changing.
# Leave out the context of the launch, which comes first: it can be replaced after compiling.
@inline function constant_arguments(::F, @nospecialize(tt::Type), arguments::Tuple) where {F}
    CONSTANT_ARGUMENTS[] || return nothing
    constants = ConstantArguments(arguments, Val(3))
    constants === nothing && return nothing
    return is_known_variant(F, tt, constants) ? constants : nothing
end

function is_known_variant(@nospecialize(f::Type), @nospecialize(tt::Type), constants)
    @lock CONSTANT_VARIANTS_LOCK begin
        variants = get!(Vector{Any}, CONSTANT_VARIANTS, (f, tt))
        for variant in variants
            variant === constants && return true
        end
        length(variants) < MAX_CONSTANT_VARIANTS || return false
        push!(variants, constants)
        return true
    end
end
