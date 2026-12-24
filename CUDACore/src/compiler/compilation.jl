## gpucompiler interface implementation

abstract type AbstractCUDACompilerParams <: AbstractCompilerParams end

# extra flags for `ptxas`, as a tuple: GPUCompiler compares parameters with `===`, and the
# kernel cache keeps the flags it was looked up with, which must not change afterwards
ptxas_flags_tuple(flags::Tuple{Vararg{String}}) = flags
ptxas_flags_tuple(flags::Cmd) = Tuple(flags.exec)::Tuple{Vararg{String}}
ptxas_flags_tuple(flags::AbstractVector{<:AbstractString}) =
    Tuple(String.(flags))::Tuple{Vararg{String}}
ptxas_flags_tuple(flags) =
    throw(ArgumentError("`ptxas_flags` must be a `Cmd` or a vector of strings; got $(repr(flags))"))

# the default, parsed like a shell command line (as Julia does with `JULIA_EDITOR`). read at
# load time, so that changing it also recompiles the kernels that package images hold.
const default_ptxas_flags = let str = Preferences.@load_preference("ptxas_flags", "")
    str isa String ||
        error("invalid ptxas_flags preference $(repr(str)): expected a string of flags")
    Tuple(Base.shell_split(str))::Tuple{Vararg{String}}
end

const ALIAS_PARTITION_WORDS = 32

# equivalence-class partition for >16 (up to 8*ALIAS_PARTITION_WORDS = 256) array leaves,
# storing each leaf's 1-based class id in one byte (8 leaves per UInt64 word)
struct AliasPartition
    words::NTuple{ALIAS_PARTITION_WORDS,UInt64}
end

const AliasKey = Union{UInt64,AliasPartition}

@inline normalize_alias_key(key::AliasKey) = key
@inline normalize_alias_key(key::Integer) = UInt64(key)

# Normalize `clustersize` to `nothing` (no cluster / trivial 1x1x1) or a positive 3-tuple of Ints.
function normalize_clustersize(clustersize)
    clustersize === nothing && return nothing
    if clustersize isa Bool || (clustersize isa Tuple && any(x -> x isa Bool, clustersize))
        throw(ArgumentError("`clustersize` must be `nothing`, a positive integer, or a 1-to-3 tuple of positive integers, got $(repr(clustersize))"))
    end
    dim = try
        CuDim3(clustersize)
    catch
        throw(ArgumentError("`clustersize` must be `nothing`, a positive integer, or a 1-to-3 tuple of positive integers, got $(repr(clustersize))"))
    end
    (dim.x > 0 && dim.y > 0 && dim.z > 0) ||
        throw(ArgumentError("`clustersize` dimensions must be positive, got $(repr(clustersize))"))
    (dim.x == 1 && dim.y == 1 && dim.z == 1) && return nothing
    return (Int(dim.x), Int(dim.y), Int(dim.z))
end

"""
    ArgumentBounds(reach, small_integers, numbers=0)

What a kernel is compiled to assume about its arguments:

- every access to a device array is less than `2^reach - 2^24` bytes away from the pointer that
  the array holds, unless `reach` is 0 (see `GPUCompiler.kernel_argument_reach`);
- with `small_integers`, every `Int64` is between `-2^30` and `2^30`
  (see `GPUCompiler.kernel_argument_small_integers`);
- the numbers that never change have the values that this hash of them stands for, unless it is 0 (see [`constant_numbers`](@ref)).
"""
struct ArgumentBounds
    reach::UInt8
    small_integers::Bool
    numbers::UInt64
end
ArgumentBounds(reach, small_integers) = ArgumentBounds(reach, small_integers, 0)
ArgumentBounds() = ArgumentBounds(0x00, false)

Base.@kwdef struct CUDACompilerParams <: AbstractCUDACompilerParams
    sm::SMVersion
    ptx::VersionNumber
    rdc::Bool = false
    ptxas_flags::Tuple{Vararg{String}} = default_ptxas_flags
    # the aliasing pattern of the kernel's array arguments, see `alias_key`
    alias_key::AliasKey = UInt64(0)
    # whether to mark loads from arrays the kernel doesn't write to as invariant
    alias_invariant::Bool = false
    # bitmask of alias classes certified >= 32B base+pitch aligned for write-only streaming stores
    # (`typemax(UInt64)` = all write-only classes certified; `0` = disabled)
    alias_streaming_mask::UInt64 = 0
    # whether to emit `ld.global[.nc].L2::256B` on unit-stride read-only loads (`sm_90+`)
    alias_l2_256b::Bool = false
    # the magnitude of the integers and array offsets in the arguments
    argument_bounds::ArgumentBounds = ArgumentBounds()
end

function Base.hash(params::CUDACompilerParams, h::UInt)
    h = hash(params.sm, h)
    h = hash(params.ptx, h)
    h = hash(params.rdc, h)
    h = hash(params.ptxas_flags, h)
    h = hash(params.alias_key, h)
    h = hash(params.alias_invariant, h)
    h = hash(params.alias_streaming_mask, h)
    h = hash(params.alias_l2_256b, h)
    h = hash(params.argument_bounds.reach, h)
    h = hash(params.argument_bounds.small_integers, h)
    h = hash(params.argument_bounds.numbers, h)

    return h
end

# a hash of the list of optimizations to leave out, for `compiler_config`
const SWITCHES = Ref(zero(UInt))

# Looking at the environment takes 0.2 µs, too long for every launch, so do so once, when CUDA.jl
# starts. A program that changes the list later has to call this.
function read_switches!()
    SWITCHES[] = hash(GPUCompiler.default_disabled())
    ARGUMENT_BOUNDS[] = GPUCompiler.is_enabled("F56")
    argument_numbers[] = GPUCompiler.is_enabled("F181") && "F181" in GPUCompiler.listed_names("AEOLUS_INFRA_ENABLE")
    return
end

# Configurable defaults & optional per-kernel compiler policy hook
const DEFAULT_FTZ             = Ref{Union{Nothing,Bool}}(nothing)
const DEFAULT_PREC_DIV        = Ref{Union{Nothing,Int}}(nothing)
const DEFAULT_PREC_SQRT       = Ref{Union{Nothing,Bool}}(nothing)
const DEFAULT_LSR             = Ref{Bool}(true)
const DEFAULT_SHARED_RECIP    = Ref{Symbol}(:none)
const DEFAULT_INLINE_HELPERS  = Ref{Bool}(true)
const DEFAULT_TARGET_AWARE_TM = Ref{Bool}(true)
const DEFAULT_LLVMGPU_MID_O3  = Ref{Bool}(true)

"""
    CUDACore.KERNEL_POLICY_HOOK

Optional per-kernel compiler policy callback `(source::Core.MethodInstance, kw::NamedTuple) -> NamedTuple`
invoked before constructing `CUDACompilerConfig` in `cufunction_link`, `compile_call_ptx`, and
`compile_ka_ptx`. Defaults to `nothing` (no policy override). Downstream packages may install a
policy callback here to select per-kernel compiler options (e.g. `codegen`, `lsr`, `maxregs`,
`prec_div`, `ftz`, `shared_recip`) without coupling model-specific names into `CUDA.jl`.
"""
const KERNEL_POLICY_HOOK      = Ref{Any}(nothing)

# the keywords to compile a kernel with, from those of the caller
function apply_policy(source::Core.MethodInstance, kw::NamedTuple)
    policy = KERNEL_POLICY_HOOK[]
    return policy === nothing ? kw : policy(source, kw)
end

"""
    CUDACore.name_accuracy!(name::Symbol, math::GPUCompiler.MathOptions; kernel=(;), without_shared_memory=(;))

What the accuracy `name` is, which calculations in kernels can ask for with `GPUCompiler.with_accuracy`. A kernel for which the caller
says nothing about its accuracy is compiled for the least accurate one of its calculations, with the options in `kernel`, and also those
in `without_shared_memory` if it uses none. Its other calculations keep their own accuracy, and what is in none of them is exact.
"""
function name_accuracy!(name::Symbol, math::GPUCompiler.MathOptions; kernel::NamedTuple=(;), without_shared_memory::NamedTuple=(;))
    known = get(ACCURACIES, name, nothing)
    new = (; math, kernel, without_shared_memory)
    known === nothing || known == new || isempty(ACCURACIES_NEEDED) ||
        throw(ArgumentError("the accuracy `$name` can't change after a kernel was compiled that has it"))
    ACCURACIES[name] = new
    return
end
@public name_accuracy!
const ACCURACIES = Dict{Symbol,@NamedTuple{math::GPUCompiler.MathOptions, kernel::NamedTuple, without_shared_memory::NamedTuple}}()
const ACCURACIES_NEEDED = Dict{Core.MethodInstance,GPUCompiler.AccuraciesNeeded}()      # what is known about kernels, from compiling them once

# `f(kw)` with the options for the calculations in a kernel that name their accuracy, of which the first try tells
function with_accuracies(f, source::Core.MethodInstance, kw::NamedTuple)
    # the caller says how accurate the kernel is
    any(option -> get(kw, option, nothing) !== nothing, (:prec_div, :math_diet, :shared_recip, :accuracies)) && return f(merge((; accuracies=()), kw))
    needed = @lock ACCURACIES_LOCK get(ACCURACIES_NEEDED, source, nothing)
    for options in (needed === nothing ? (kw,) : (options_for(source, needed, kw), kw))
        try
            return f(options)
        catch err
            err isa GPUCompiler.AccuraciesNeeded || rethrow()
            needed = err        # (or a method that the kernel calls has changed, and names other ones now)
        end
    end
    @lock ACCURACIES_LOCK ACCURACIES_NEEDED[source] = needed
    return f(options_for(source, needed, kw))
end

function options_for(source::Core.MethodInstance, needed::GPUCompiler.AccuraciesNeeded, kw::NamedTuple)
    for name in needed.names
        haskey(ACCURACIES, name) || error("$source has a calculation with the accuracy `$name`, and nobody has said what that is, see `CUDACore.name_accuracy!`")
    end
    least = ACCURACIES[argmax(name -> GPUCompiler.accuracy_loss(ACCURACIES[name].math), needed.names)]
    (; prec_div, math_diet, shared_recip) = least.math
    options = merge((; prec_div, math_diet, shared_recip, accuracies=Tuple(name => ACCURACIES[name].math for name in needed.names)),
                    least.kernel, needed.shared_memory ? (;) : least.without_shared_memory)
    return merge(options, NamedTuple(k => v for (k, v) in pairs(kw) if v !== nothing))
end
const ACCURACIES_LOCK = ReentrantLock()

"""
    CUDACore.KERNEL_CACHE

Optional cache of compiled kernels that outlives the session, or `nothing` (the default). It is
used when a kernel is in neither Julia's code cache nor a package image, and never while
precompiling. A cache is a named tuple of functions, called with `cufunction_lock` held unless
noted otherwise:

- `lookup(job) -> Union{Nothing,CUDACompilerResults,GPUCompiler.AccuraciesNeeded}`: the results of
  an earlier compilation of `job`, which then skips code generation. Return the same object for later
  lookups, as it also holds the kernel handles of this session. If the compilation ended with
  `AccuraciesNeeded`, return that.
- `store(job, results)`: keep the results of a compilation, or the `AccuraciesNeeded` that it ended
  with. The job may be looked up again.
- `assemble(f, job, asm, needs_cudadevrt) -> Vector{UInt8}`: the image for the PTX code `asm`,
  calling `f()` to run `ptxas` and `nvlink`. Called without the lock.
- `ask(job, image, question)`, optional: what `ask_device(image, question)` returns, now or earlier. Called without the lock.
"""
const KERNEL_CACHE = Ref{Any}(nothing)

active_kernel_cache() =
    ccall(:jl_generating_output, Cint, ()) == 1 ? nothing : KERNEL_CACHE[]

const CUDACompilerConfig = CompilerConfig{PTXCompilerTarget, CUDACompilerParams}
const AnyCUDAJob = CompilerJob{PTXCompilerTarget, <:AbstractCUDACompilerParams}
# jobs of kernels, and not e.g. of callbacks for libraries, which have fewer parameters
const CUDAKernelJob = CompilerJob{PTXCompilerTarget, CUDACompilerParams}

# run the compiler in the world at the end of `__init__`, where the code precompiled for it
# is still valid after packages loaded later invalidate methods it uses. only for our own
# parameters: other packages subtype `AbstractCUDACompilerParams` and add compiler methods
# for their parameters after we initialized (e.g. cuFFT's callbacks).
GPUCompiler.compiler_world(@nospecialize(job::CompilerJob{PTXCompilerTarget,CUDACompilerParams})) =
    initialization_world

# for `CUDA.return_type`, which is defined after the compiler world
device_return_type(@nospecialize(job::CompilerJob), @nospecialize(sig)) =
    Core.Compiler._return_type(GPUCompiler.get_interpreter(job), sig)

# CUDA 10.2 is the oldest supported toolkit, and Maxwell is the oldest supported GPU.
const minreq = (; ptx=v"6.5", sm=sm"50")

GPUCompiler.runtime_module(@nospecialize(job::AnyCUDAJob)) = CUDACore
# throws report the id of their site, which the host looks up (see `check_exceptions`)
GPUCompiler.uses_exception_sites(@nospecialize(job::AnyCUDAJob)) = true
# keep host references symbolic and emit them as patchable globals; `link_kernel`
# patches every site after loading the module
GPUCompiler.relocation_lowering(@nospecialize(job::AnyCUDAJob)) = :patch

# filter out functions from libdevice and cudadevrt
GPUCompiler.isintrinsic(@nospecialize(job::AnyCUDAJob), fn::String) =
    invoke(GPUCompiler.isintrinsic,
           Tuple{CompilerJob{PTXCompilerTarget}, typeof(fn)},
           job, fn) ||
    fn == "__nvvm_reflect" || startswith(fn, "cuda")

# link libdevice
function GPUCompiler.link_libraries!(@nospecialize(job::AnyCUDAJob), mod::LLVM.Module)
    lib = parse(LLVM.Module, MemoryBufferFile(CUDA_Compiler.libdevice); lazy=true)

    # override libdevice's triple and datalayout to avoid warnings
    lib.triple = mod.triple
    lib.datalayout = mod.datalayout

    # the linker will only materialize libdevice symbols referenced by `mod`
    link!(mod, lib; only_needed=true)  # destroys lib

    push!(get!(mod.metadata, "nvvm-reflect-ftz").operands,
          MDNode([ConstantInt(Int32(1))]))

    return
end

GPUCompiler.method_table(@nospecialize(job::AnyCUDAJob)) = method_table

# GPUToolbox's overrides of Base methods that throw with messages built at run time, which
# report their exceptions through our `device_throw`, and of the `Rational` comparisons that
# compute with `Int128` (whose division NVPTX lacks, #2681)
GPUCompiler.method_tables(@nospecialize(job::AnyCUDAJob)) =
    (optional_method_tables(job.config.target)..., method_table,
     GPUToolbox.Overlays.throw_overrides, GPUToolbox.Overlays.int128_overrides)

# overrides that a target can turn off
function optional_method_tables(target::PTXCompilerTarget)
    tables = Core.MethodTable[]
    GPUCompiler.is_enabled(target, "F18") && push!(tables, branchless_math)
    # (its sums compute rounding errors, which `fastmath` would remove)
    GPUCompiler.is_enabled(target, "F72") && !target.fastmath && push!(tables, ordinary_powers)
    return tables
end

GPUCompiler.kernel_state_type(job::AnyCUDAJob) = KernelState

function GPUCompiler.finish_module!(@nospecialize(job::AnyCUDAJob),
                                    mod::LLVM.Module, entry::LLVM.Function)
    entry = invoke(GPUCompiler.finish_module!,
                   Tuple{CompilerJob{PTXCompilerTarget}, LLVM.Module, LLVM.Function},
                   job, mod, entry)

    # Make the compilation target available to device code. GPUCompiler used to provide
    # these globals, but target-specific properties are owned by the back-end now.
    feature_set = job.config.target.feature_set === :arch    ? ArchFeatures :
                  job.config.target.feature_set === :family  ? FamilyFeatures :
                                                               BaselineFeatures
    for (name, value) in ["sm_major"    => job.config.target.cap.major,
                          "sm_minor"    => job.config.target.cap.minor,
                          "sm_features" => UInt32(feature_set),
                          "ptx_major"   => job.config.target.ptx.major,
                          "ptx_minor"   => job.config.target.ptx.minor]
        gv = get(mod.globals, name, nothing)
        if gv !== nothing
            gv.initializer = ConstantInt(LLVM.Int32Type(), value)
            gv.linkage = LLVM.Linkage.Private
        end
    end

    # if this kernel uses our RNG, we should prime the shared state.
    # XXX: these transformations should really happen at the Julia IR level...
    if haskey(mod.globals, "global_random_keys")
        f = initialize_rng_state
        ft = typeof(f)
        tt = Tuple{}

        # don't recurse into `initialize_rng_state()` itself
        if job.source.specTypes.parameters[1] == ft
            return entry
        end

        # create a deferred compilation job for `initialize_rng_state()`. it is an overlay,
        # so look it up in the job's method tables.
        src = GPUCompiler.generic_methodinstance(
            ft, tt, job.world; method_table_view=GPUCompiler.method_table_view(job))
        cfg = CompilerConfig(job.config; kernel=false, name=nothing)
        rng_job = CompilerJob(src, cfg, job.world)

        # call `initialize_rng_state()` in a new entry block. it returns nothing: inferring
        # its return type natively would leave host code for it in sysimages.
        top_bb = first(entry.blocks)
        bb = BasicBlock(LLVM.before(top_bb), "initialize_rng")
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(bb))
            # give the instructions we generate a line-zero location in the kernel
            subprogram = entry.subprogram
            if subprogram !== nothing
                builder.debug_location = DILocation(0, 0, subprogram)
            end

            llvm_ft = LLVM.FunctionType(LLVM.VoidType())
            fptr = GPUCompiler.deferred_codegen!(builder, rng_job)
            fptr = pointercast!(builder, fptr, LLVM.PointerType(llvm_ft))
            call!(builder, llvm_ft, fptr)
            br!(builder, top_bb)
        end
    end
    return entry
end

# stamp `.version` with the ISA we want `ptxas` to validate against
# and `.target` with the arch that `--gpu-name` will use
function rewrite_ptx_header(asm, ptx::VersionNumber, sm::SMVersion)
    return replace(asm,
        r"(\.version .+)"     => ".version $(ptx.major).$(ptx.minor)",
        r"\.target sm_\d+\w*" => ".target $(cpu_name(sm))")
end

function GPUCompiler.mcgen(@nospecialize(job::AnyCUDAJob), mod::LLVM.Module, format)
    asm = invoke(GPUCompiler.mcgen,
                 Tuple{CompilerJob{PTXCompilerTarget}, LLVM.Module, typeof(format)},
                 job, mod, format)
    # object code is LTO-IR from libNVVM, for linking with nvJitLink
    format == LLVM.CodeGenFileType.Object && return asm

    # remove extraneous debug info on lower debug levels
    if job.config.debug_level < 2
        # LLVM sets `.target debug` as soon as the debug emission kind isn't NoDebug. this
        # is unwanted, as the flag makes `ptxas` behave as if `--device-debug` were set.
        # ideally, we'd need something like LocTrackingOnly/EmitDebugInfo from D4234, but
        # that got removed in favor of NoDebug in D18808, seemingly breaking the use case of
        # only emitting `.loc` instructions...
        #
        # according to NVIDIA, "it is fine for PTX producers to produce debug info but not
        # set `.target debug` and if `--device-debug` isn't passed, ptxas will compile in
        # release mode".
        asm = replace(asm, r"(\.target .+), debug" => s"\1")
    end

    # The rewrite stamps `.target`/`.version` with the *requested* (cuda-side) values.
    # When the GPUCompiler-side target matches, LLVM already emits the right header
    # (including the `a`/`f` suffix, via the CPU name); we only rewrite when they differ,
    # e.g. when we had to clamp the target down for LLVM compatibility.
    sm_param = job.config.params.sm
    ptx_param = job.config.params.ptx
    needs_rewrite = job.config.target.backend !== :nvvm && (
                    job.config.target.ptx != ptx_param ||
                    job.config.target.cap != base_version(sm_param) ||
                    job.config.target.feature_set !== sm_param.feature_set)
    if needs_rewrite
        asm = rewrite_ptx_header(asm, ptx_param, sm_param)
    end

    return asm
end


## compiler implementation (cache, configure, compile, and link)

# GPUCompiler 2.0 caching: back-ends attach a mutable results struct to each cached
# `CodeInstance` (on Julia 1.11+ this is Julia's integrated code cache, which also persists
# artifacts through package precompilation; on 1.10 it's a session-local store). Compilation
# artifacts are kept separate from `CuFunction` handles, which are context-specific and must
# not be serialized into a package image. GPUCompiler only persists the artifacts when the
# generated code is relocatable.
mutable struct CUDACompilerResults
    # compilation artifacts
    image::Union{Nothing,Vector{UInt8}}
    entry::Union{Nothing,String}
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    # which arguments the kernel takes as a pointer to a copy in device memory
    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}
    # what a launch needs to know to order the blocks, see `order_blocks`
    levels_in_use::UInt32
    # what `needed_edges!` needs to know to leave out edges of a graph
    accesses::ArgumentAccesses

    # session-local kernel handles and their state, linear-scanned by context; usually holds
    # a single entry
    kernels::Vector{Tuple{CuContext,CuFunction,KernelState}}

    CUDACompilerResults() = new(nothing, nothing, GPUCompiler.Relocations(),
                                GPUCompiler.ExceptionSite[], nothing, 0, "it hasn't been compiled",
                                Tuple{CuContext,CuFunction,KernelState}[])
end

# cache of compiler configurations, per device (but additionally configurable via kwargs)
const _compiler_configs = Dict{UInt, CUDACompilerConfig}()
const compiler_config_lock = ReentrantLock()
function compiler_config(dev; kwargs...)
    # (as a `NamedTuple`: hashing the `Pairs` boxes each value, on every launch)
    h = hash(dev, hash(values(kwargs)))
    h = hash(SWITCHES[], h)
    h = hash(GPUCompiler.enabled_passes[], h)
    Base.@lock compiler_config_lock begin
        get!(_compiler_configs, h) do
            _compiler_config(dev; kwargs...)
        end
    end
end

function default_ptx_versions(llvm_support, ptxas_support)
    requested_ptx = minreq.ptx
    llvm_ptxs = filter(>=(requested_ptx), llvm_support.ptx)
    ptxas_ptxs = filter(>=(requested_ptx), ptxas_support.ptx)
    isempty(llvm_ptxs) &&
        error("CUDA.jl requires PTX $requested_ptx, which is not supported by LLVM $(nvptx_llvm_version)")
    isempty(ptxas_ptxs) &&
        error("CUDA.jl requires PTX $requested_ptx, which is not supported by ptxas $(compiler_version())")

    # LLVM must emit an ISA both tools support. Keep ptxas's newest ISA separately for
    # CUDA-side target selection and PTX header rewriting.
    common_ptxs = intersect(llvm_ptxs, ptxas_ptxs)
    isempty(common_ptxs) &&
        error("CUDA.jl requires a PTX ISA supported by both LLVM $(nvptx_llvm_version) " *
              "and ptxas $(compiler_version())")

    return maximum(common_ptxs), maximum(ptxas_ptxs)
end

# Prefer a target whose cubin can execute on the device. If the toolchain cannot produce
# one, retain the best PTX-compatible target for PTX-level reflection; execution rejects it.
function select_ptxas_sm(ptx_sms, dev_cap)
    supported = filter(sm -> base_version(sm) >= base_version(minreq.sm), ptx_sms)
    candidates = filter(sm -> cubin_compatible(sm, dev_cap), supported)
    if isempty(candidates)
        candidates = filter(sm -> ptx_compatible(sm, dev_cap), supported)
    end
    isempty(candidates) && return nothing

    fs_rank(fs::Symbol) = fs === :arch ? 2 : fs === :family ? 1 : 0
    sm_key(sm::SMVersion) = (base_version(sm), fs_rank(sm.feature_set))
    return argmax(sm_key, candidates)
end

function select_llvm_sm(llvm_sms, ptxas_sm)
    ptxas_sm in llvm_sms && return ptxas_sm

    # Arch/family features do not carry across versions. Use the newest baseline
    # LLVM supports at or below the target that ptxas will assemble for.
    candidates = filter(llvm_sms) do sm
        sm.feature_set === :baseline &&
            base_version(minreq.sm) <= base_version(sm) <= base_version(ptxas_sm)
    end
    isempty(candidates) && return nothing
    return argmax(base_version, candidates)
end

# the code generator turning LLVM IR into PTX: LLVM's NVPTX back-end, NVIDIA's libNVVM, or LLVMGPU
const default_codegen = let str = Preferences.@load_preference("codegen", "nvptx")
    str in ("nvptx", "nvvm", "llvmgpu") || error("unknown codegen preference: $str")
    Symbol(str)
end

@noinline function _compiler_config(dev; kernel=true, name=nothing, always_inline=false,
                                         debug_level=Base.JLOptions().debug_level,
                                         arch=nothing, cap=nothing, ptx=nothing,
                                         codegen=default_codegen, rdc=false,
                                         ptxas_flags=default_ptxas_flags,
                                         alias_key::Union{Integer,AliasPartition}=UInt64(0),
                                         alias_invariant::Bool=false,
                                         alias_streaming_mask::Integer=UInt64(0),
                                         alias_l2_256b::Bool=false,
                                         argument_bounds::ArgumentBounds=ArgumentBounds(),
                                         clustersize=nothing,
                                         fastmath::Union{Nothing,Bool}=nothing,
                                         ftz::Union{Nothing,Bool}=DEFAULT_FTZ[],
                                         prec_div::Union{Nothing,Int}=DEFAULT_PREC_DIV[],
                                         prec_sqrt::Union{Nothing,Bool}=DEFAULT_PREC_SQRT[],
                                         lsr::Bool=DEFAULT_LSR[],
                                         shared_recip::Symbol=DEFAULT_SHARED_RECIP[],
                                         inline_helpers::Bool=DEFAULT_INLINE_HELPERS[],
                                         target_aware_tm::Bool=DEFAULT_TARGET_AWARE_TM[],
                                         llvmgpu_mid_o3::Bool=DEFAULT_LLVMGPU_MID_O3[],
                                         passes::String=GPUCompiler.enabled_passes[],
                                         kernel_param_budget=nothing, kwargs...)
    codegen in (:nvptx, :nvvm, :llvmgpu) ||
        throw(ArgumentError("`codegen` must be one of :nvptx, :nvvm, :llvmgpu; got $(repr(codegen))"))

    # `cap=` is the deprecated old name for `arch=` (matches nvcc/ptxas `-arch`).
    if cap !== nothing
        arch === nothing ||
            throw(ArgumentError("pass either `arch=` or the deprecated `cap=`, not both"))
        Base.depwarn("the `cap=` kwarg is deprecated; use `arch=` (matching nvcc/ptxas `-arch`) instead.",
                     :cufunction)
        arch = cap
    end
    # `SMVersion` is the universal normalizer: identity for an SMVersion, baseline-promotes
    # a VersionNumber, parses a string. Anything else falls out as a MethodError naturally.
    arch === nothing || (arch = SMVersion(arch))

    # inspect the toolchain. libNVVM comes from the same toolkit as ptxas, so supports the
    # same targets, and always emits the newest PTX ISA.
    ptxas_support = ptxas_compat()
    llvm_support = codegen === :nvvm ? nothing : llvm_compat()

    # determine the PTX ISA to use.
    if codegen === :nvvm
        ptx === nothing ||
            throw(ArgumentError("`ptx` cannot be combined with `codegen=:nvvm`, which always targets the newest PTX ISA"))
        llvm_ptx = ptxas_ptx = maximum(ptxas_support.ptx)
    elseif ptx !== nothing
        # explicit request: take it exactly, validating against the toolchain
        ptx >= minreq.ptx ||
            error("CUDA.jl requires PTX ISA $(minreq.ptx) or higher")
        ptx in llvm_support.ptx ||
            error("Requested PTX ISA $ptx is not supported by LLVM $(nvptx_llvm_version)")
        ptx in ptxas_support.ptx ||
            error("Requested PTX ISA $ptx is not supported by ptxas $(compiler_version())")
        llvm_ptx = ptxas_ptx = ptx
    else
        # default: pick the newest supported PTX ISA at or above our minimum
        llvm_ptx, ptxas_ptx = default_ptx_versions(llvm_support, ptxas_support)
    end

    # when selecting compute capabilities, we prefer the most recent one, as
    # well as prefer to use architecture-accelerated features when available.
    # determine the compute capability to use.
    ## ptxas
    ptx_sms = ptx_sm_support(ptxas_ptx)
    if arch !== nothing
        # explicit request: take it as-is, validating against the PTX ISA
        base_version(arch) >= base_version(minreq.sm) ||
            error("CUDA.jl requires compute capability $(cpu_name(minreq.sm)) or higher")
        arch in ptx_sms ||
            error("$(cpu_name(arch)) is not supported by PTX ISA $(ptxas_ptx)")
        ptxas_sm = arch
    else
        ptxas_sm = select_ptxas_sm(ptx_sms, capability(dev))
        ptxas_sm === nothing &&
            error("Compute capability $(capability(dev)) is not supported by ptxas " *
                  "$(compiler_version()) at PTX ISA $(ptxas_ptx)")
    end
    ## LLVM
    llvm_sm = codegen === :nvvm ? ptxas_sm : select_llvm_sm(llvm_support.sm, ptxas_sm)
    llvm_sm === nothing &&
        error("Compute capability $(cpu_name(ptxas_sm)) is not supported by LLVM $(nvptx_llvm_version)")

    # system-scope atomics are part of the ISA from sm_60 on (which GPUCompiler checks), but
    # Windows doesn't support them on Pascal GPUs (#3187), nor do Tegra GPUs before sm_72
    sm = base_version(ptxas_sm)
    system_atomics = !(Sys.iswindows() && sm < v"7.0") && !(is_tegra() && sm < v"7.2")

    resolved_fastmath = fastmath === nothing ? (Base.JLOptions().fast_math == 1) : fastmath
    resolved_ftz = ftz === nothing ? resolved_fastmath : ftz
    resolved_prec_div = prec_div === nothing ? (resolved_fastmath ? 0 : 2) : prec_div
    resolved_prec_sqrt = prec_sqrt === nothing ? !resolved_fastmath : prec_sqrt
    norm_clustersize = normalize_clustersize(clustersize)

    # create GPUCompiler objects (conditionally pass decoupled FP32 / middle-end /
    # sm_90+ `.reqnctapercluster` fields when supported by the loaded GPUCompiler's PTXCompilerTarget)
    target_kw = (; cap=base_version(llvm_sm), ptx=llvm_ptx,
                   feature_set=llvm_sm.feature_set, backend=codegen,
                   fastmath=resolved_fastmath,
                   system_atomics, debuginfo=true)
    hasfield(PTXCompilerTarget, :ftz)             && (target_kw = merge(target_kw, (; ftz=resolved_ftz)))
    hasfield(PTXCompilerTarget, :prec_div)        && (target_kw = merge(target_kw, (; prec_div=resolved_prec_div)))
    hasfield(PTXCompilerTarget, :prec_sqrt)       && (target_kw = merge(target_kw, (; prec_sqrt=resolved_prec_sqrt)))
    hasfield(PTXCompilerTarget, :lsr)             && (target_kw = merge(target_kw, (; lsr)))
    hasfield(PTXCompilerTarget, :shared_recip)    && (target_kw = merge(target_kw, (; shared_recip)))
    hasfield(PTXCompilerTarget, :inline_helpers)  && (target_kw = merge(target_kw, (; inline_helpers)))
    hasfield(PTXCompilerTarget, :target_aware_tm) && (target_kw = merge(target_kw, (; target_aware_tm)))
    hasfield(PTXCompilerTarget, :llvmgpu_mid_o3)  && (target_kw = merge(target_kw, (; llvmgpu_mid_o3)))
    if norm_clustersize !== nothing && sm >= v"9.0" && hasfield(PTXCompilerTarget, :clustersize)
        target_kw = merge(target_kw, (; clustersize=norm_clustersize))
    end
    target = PTXCompilerTarget(; target_kw..., kwargs...)
    ptxas_flags = ptxas_flags_tuple(ptxas_flags)
    params = CUDACompilerParams(; sm=ptxas_sm, ptx=ptxas_ptx, rdc, ptxas_flags,
                                  alias_key=normalize_alias_key(alias_key), alias_invariant,
                                  alias_streaming_mask=UInt64(alias_streaming_mask),
                                  alias_l2_256b, argument_bounds)

    # arguments that don't fit the parameter space are passed through device memory (which
    # keeps a launch with `dependent=true` from overlapping with the preceding kernel).
    # the `kernel_param_budget` keyword lowers the limit; it is internal, for testing.
    limit = param_limit(ptxas_sm, ptxas_ptx)
    if kernel_param_budget === nothing
        kernel_param_budget = kernel ? limit : nothing
    elseif !(kernel_param_budget isa Integer && 1 <= kernel_param_budget <= limit)
        throw(ArgumentError("`kernel_param_budget` must be an integer between 1 and $limit"))
    end
    CompilerConfig(target, params; kernel, name, always_inline, debug_level,
                   kernel_param_budget, passes)
end

# the number of bytes the parameters of a kernel can take
param_limit(sm::SMVersion, ptx::VersionNumber) =
    base_version(sm) >= v"7.0" && ptx >= v"8.1" ? 32764 : 4096

# does the host-side layout of an argument type match the device-side one?
#
# the back-end unconditionally aligns 128-bit integers to 16 bytes, whereas Julia only
# started doing so in 1.12, so aggregates with (U)Int128 fields may lay out differently.
# returns the device-side (size, alignment) of `T`, `:opaque` for types whose layout is
# defined by Julia on both sides (e.g. unions, or non-isbits types passed by reference),
# or `:mismatch`.
function device_layout(@nospecialize(T))
    if T === Int128 || T === UInt128
        return (16, 16)
    elseif !(T isa DataType) || !isbitstype(T)
        return :opaque
    elseif fieldcount(T) == 0
        return (sizeof(T), Base.datatype_alignment(T))
    end
    offset = 0
    align = 1
    for i in 1:fieldcount(T)
        field = device_layout(fieldtype(T, i))
        field === :mismatch && return :mismatch
        if field === :opaque || offset < 0
            # we cannot track offsets anymore, but keep verifying nested layouts
            offset = -1
            continue
        end
        field_size, field_align = field
        offset = cld(offset, field_align) * field_align
        offset == fieldoffset(T, i) || return :mismatch
        offset += field_size
        align = max(align, field_align)
    end
    offset < 0 && return :opaque
    size = cld(offset, align) * align
    size == sizeof(T) || return :mismatch
    return (size, align)
end
# walk `T` and every type reachable from it through type parameters and fields, returning
# `true` as soon as `bad(S)` holds for some reached type `S`. we must look through type
# parameters, not just fields: an aggregate with a mismatching layout is typically reached
# through a pointer (e.g. the element type of a `CuDeviceArray`, carried as a type parameter
# and never as a field), so inspecting only the argument's own fields would miss it and the
# kernel would silently read or write garbage.
function layout_reaches(bad, @nospecialize(T), seen=Base.IdSet{Any}())
    (T isa Type && !(T in seen)) || return false
    push!(seen, T)
    bad(T) && return true
    T isa DataType || return false
    any(p -> layout_reaches(bad, p, seen), T.parameters) && return true
    isconcretetype(T) || return false
    any(i -> layout_reaches(bad, fieldtype(T, i), seen), 1:fieldcount(T))
end

device_compatible_layout(@nospecialize(T)) =
    # since Julia 1.12, host and device layouts are identical
    Base.datatype_alignment(Int128) == 16 ||
    !layout_reaches(S -> device_layout(S) === :mismatch, T)

# compile to executable machine code
function compile(@nospecialize(job::CompilerJob))
    ptx = emit_ptx(job)
    asm, _ = with_known_numbers(job, ptx.asm, ptx.entry, ptx.known_words)
    image = assemble(job, asm, ptx.needs_cudadevrt)
    return (; image, ptx.entry, ptx.relocations, ptx.exception_sites, ptx.param_spill,
              ptx.levels_in_use, ptx.accesses)
end

const PTXResult = @NamedTuple{asm::String, entry::String,
                              relocations::GPUCompiler.Relocations,
                              exception_sites::Vector{GPUCompiler.ExceptionSite},
                              param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan},
                              levels_in_use::UInt32,
                              accesses::ArgumentAccesses,
                              needs_cudadevrt::Bool,
                              known_words::Dict{Tuple{Int,Int},UInt32}}

# functions that `ptxas` provides, so that they don't have to be linked
const functions_of_ptxas = ("vprintf", "malloc", "free", "__assertfail")

# check that the kernel can be launched, and lower it to PTX
function emit_ptx(@nospecialize(job::CompilerJob))
    check_argument_layout(job)

    # inspect the IR while GPUCompiler keeps it (and its context) alive
    function inspect(asm, meta)
        ir = meta.ir::LLVM.Module

        # check if we'll need the device runtime
        undefined_fs = filter(collect(ir.functions)) do f
            isdeclaration(f) && !LLVM.isintrinsic(f) &&
            # intrinsics unknown to the in-process LLVM are still lowered by the back-end
            !startswith(f.name, "llvm.")
        end
        intrinsic_fns = [functions_of_ptxas...,
                         "__nvvm_reflect" #= TODO: should have been optimized away =#]
        needs_cudadevrt = !isempty(setdiff(map(f -> f.name, undefined_fs), intrinsic_fns))

        # Post-opt relocation scan: libNVVM 2.0 and LLVM `default<O3>` aggressively
        # DCE unreachable throw paths and their `.weak .global` relocation symbols; prune
        # dead records against delimited symbol tokens in emitted PTX `.global`/`.const`
        # declarations so `cuModuleGetGlobal` never fails (and avoid prefix false matches).
        relocs = meta.relocations
        if !isempty(relocs)
            ptx_globals = Set{String}()
            for line in eachline(IOBuffer(asm))
                occursin(".global", line) || occursin(".const", line) || continue
                for m in eachmatch(r"[^\s,;=\[\](){}<>+]+", line)
                    push!(ptx_globals, m.match)
                end
            end
            live_records = filter(rec -> rec.name in ptx_globals, relocs.records)
            if length(live_records) != length(relocs.records)
                relocs = GPUCompiler.Relocations(live_records)
            end
        end

        # (a launch copies arguments to memory that don't fit in the parameters)
        accesses = meta.param_spill === nothing || isempty(meta.param_spill.spilled) ?
                   argument_accesses(job, meta.entry) : "some of its arguments are in memory"
        PTXResult((asm, meta.entry.name, relocs, meta.exception_sites,
                   meta.param_spill, levels_in_use(ir), accesses, needs_cudadevrt,
                   known_words(job, meta.entry, meta.param_spill)))
    end
    try
        # (calls in another world aren't inferred)
        return GPUCompiler.invoke_compiler(job) do job
            GPUCompiler.compile(inspect, :asm, job)
        end::PTXResult
    catch err
        err isa GPUCompiler.ParamBudgetError || rethrow()
        throw_param_budget_error(job, err)
    end
end

function check_argument_layout(@nospecialize(job::CompilerJob))
    for dt in (KernelState, job.source.specTypes.parameters...)
        (isghosttype(dt) || Core.Compiler.isconstType(dt)) && continue
        if !device_compatible_layout(dt)
            error("Kernel argument of type $dt references 128-bit integer fields. This is only supported on Julia 1.12 or later.")
        end
    end
end

@noinline function throw_param_budget_error(@nospecialize(job::CompilerJob),
                                            err::GPUCompiler.ParamBudgetError)
    sm = job.config.params.sm
    ptx = job.config.params.ptx
    limit = param_limit(sm, ptx)
    source = err.budget == limit ? "$(cpu_name(sm)) / PTX v$(ptx.major).$(ptx.minor)" :
                                   "`kernel_param_budget`"
    msg = """Kernel invocation uses too much parameter memory.
             $(Base.format_bytes(err.plan.param_size)) exceeds the $(Base.format_bytes(err.budget)) limit imposed by $source"""
    msg *= isempty(err.plan.spilled) ? ".\n" :
           ", also when passing some arguments through device memory.\n"
    msg *= "\n" * err.details
    if err.budget == limit < param_limit(sm, v"8.1") &&
       err.plan.param_size <= param_limit(sm, v"8.1")
        msg *= "\nNote: use a newer CUDA to support more parameters on your device.\n"
    end
    error(msg)
end

# tell users (with `JULIA_DEBUG=CUDACore`) which arguments a kernel takes through device
# memory, as every launch of it then allocates and uploads a copy of them
@noinline function log_param_spill(@nospecialize(job::CompilerJob),
                                   plan::GPUCompiler.ParamSpillPlan)
    types = Base.unwrap_unionall(job.source.specTypes).parameters
    lines = map(plan.spilled) do param
        what = param.position == 1 ? "the function" : "argument $(param.position - 1)"
        how = param.copied ? ", which the kernel copies to the stack" : ""
        "  - $what ($(types[param.position])): $(Base.format_bytes(param.size))$how"
    end
    @debug """Kernel $(job.source) passes $(length(plan.spilled)) of its arguments through device memory, as they don't fit in $(Base.format_bytes(job.config.kernel_param_budget)) of parameters:
              $(join(lines, '\n'))""" _group=:CUDA
end

# A compiler pass can ask for a limit of registers, so that more threads fit. It can't know what `ptxas` then has to
# spill. If that isn't little, the kernel gets the next one of these limits, and none after the last. It is little if a
# thread spills at most so many bytes, or if storing and loading them again is at most this part of the instructions, none in a loop.
# (Each of them is a step at which one more or one fewer group of 256 threads fits. Without a limit, `ptxas` takes registers
# that it doesn't need: a kernel with 157 had nothing to spill with 112.)
# (In a storm of 45 kernels the limits that stand spill 0 to 20 bytes, and those that don't 48 and more.)
const FEW_BYTES_FOR_A_LIMIT = 24
const SMALL_PART_OF_A_KERNEL = 0.01
const NEXT_LIMITS = (80, 96, 128)

function spills_little(code::AbstractString)
    # (with other functions or kernels beside it, nobody knows here what a loop calls)
    count(r"^\s*\.section\s+\.text\."m, code) == 1 || return false
    instructions = spills = 0
    spills_before = Dict{SubString{String},Int}()       # each label
    for line in eachsplit(code, '\n')
        label = match(r"^\s*(\.L_x_\d+):", line)
        label === nothing || (spills_before[label[1]] = spills)
        instruction = match(r"^\s*/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?(.*?)\s*;", line)
        instruction === nothing && continue
        instructions += 1
        spills += startswith(instruction[1], r"(?:STL|LDL)\b")
        jump = match(r"^BRA\b.*\((\.L_x_\d+)\)", instruction[1])
        jump === nothing || get(spills_before, jump[1], spills) == spills || return false
    end
    return spills <= SMALL_PART_OF_A_KERNEL * instructions
end

# The PTX code with the next limit of registers, if the one that a pass asked for spills too much. `nothing` if it can
# stay. `machine_code()` is what `ptxas` has made of it, or `nothing` if there is no disassembler.
function with_next_limit(@nospecialize(job::CompilerJob), asm::String, log::AbstractString, machine_code)
    job.config.target.maxregs === nothing || return nothing     # (the launch asked for it)
    limit = match(r"\.maxnreg\s+(\d+)", asm)
    limit === nothing && return nothing
    spilled = maximum(parse(Int, m[1]) for m in eachmatch(r"(\d+) bytes spill (?:stores|loads)", log); init=0)
    spilled <= FEW_BYTES_FOR_A_LIMIT && return nothing
    code = machine_code()
    code !== nothing && spills_little(code) && return nothing
    next = findfirst(>(parse(Int, limit[1])), NEXT_LIMITS)
    return replace(asm, r"\.maxnreg\s+\d+" => next === nothing ? "" : ".maxnreg $(NEXT_LIMITS[next])")
end

# the machine code in a cubin as text, `nothing` if there is no `nvdisasm`
has_disassembler() = isfile(first(CUDA_Compiler.nvdisasm()::Cmd))
disassembled(cubin::String, options::Cmd=``) =
    has_disassembler() ? read(`$(CUDA_Compiler.nvdisasm()::Cmd) --print-code $options $cubin`, String) : nothing

# run `ptxas` on PTX code. returns the file with the machine code, and what `ptxas` says about it.
function run_ptxas(@nospecialize(job::CompilerJob), asm::String, options::Vector{String})
    # NOTE: we use tempname since mktemp doesn't support suffixes, and mktempdir is slow
    ptx_input = tempname(cleanup=false) * ".ptx"
    ptxas_output = tempname(cleanup=false) * ".cubin"
    write(ptx_input, asm)

    # we could use the driver's embedded JIT compiler, but that has several disadvantages:
    # 1. fixes and improvements are slower to arrive, by using `ptxas` we only need to
    #    upgrade the toolkit to get a newer compiler;
    # 2. version checking is simpler, we otherwise need to use NVML to query the driver
    #    version, which is hard to correlate to PTX JIT improvements;
    # 3. if we want to be able to use newer (minor upgrades) of the CUDA toolkit on an
    #    older driver, we should use the newer compiler to ensure compatibility.
    ptxas_opts = [
        options...,
        "--verbose",
        "--gpu-name", cpu_name(job.config.params.sm),
        "--output-file", ptxas_output,
        job.config.params.ptxas_flags...,
        ptx_input
    ]
    proc, log = run_and_collect(`$(CUDA_Compiler.ptxas()::Cmd) $ptxas_opts`)
    if !success(proc)
        reason = proc.termsignal > 0 ? "ptxas received signal $(proc.termsignal)" :
                                       "ptxas exited with code $(proc.exitcode)"
        msg = "Failed to compile PTX code ($reason)"
        msg *= "\nInvocation arguments: $(join(ptxas_opts, ' '))"
        if !isempty(log)
            msg *= "\n" * log
        end
        msg *= "\nIf you think this is a bug, please file an issue and attach $(ptx_input)"
        if parse(Bool, get(ENV, "BUILDKITE", "false"))
            run(`buildkite-agent artifact upload $(ptx_input)`)
        end
        error(msg)
    elseif !isempty(log)
        @debug "PTX compiler log:\n" * log _group=:CUDA
    end
    rm(ptx_input)
    with_more = with_next_limit(job, asm, log, () -> disassembled(ptxas_output))
    if with_more !== nothing
        rm(ptxas_output; force=true)
        return run_ptxas(job, with_more, options)
    end
    return ptxas_output, log
end

function ptxas_options(@nospecialize(job::CompilerJob), rdc::Bool)
    options = String[]
    if job.config.debug_level == 1
        push!(options, "--generate-line-info")
    elseif job.config.debug_level >= 2
        push!(options, "--device-debug")
    end
    rdc && push!(options, "--compile-only")
    return options
end

# `nvdisasm` takes most of a second to start, so what it says is kept for other sessions: the last
# `limit` texts. `key` is all that a text depends on.
function kept_machine_code(disassemble, key; limit=1000,
                           directory=joinpath(first(DEPOT_PATH), "scratchspaces",
                                              string(Base.PkgId(@__MODULE__).uuid), "machine_code"))
    path = joinpath(directory, join(string(hash(key, seed); base=62) for seed in UInt.((0, 1))))
    try
        return read(path, String)
    catch err
        err isa SystemError || rethrow()
    end
    code = disassemble()    # (fails if a process does)
    try
        # other processes that read or write the same file only see complete ones
        temporary = tempname(mkpath(directory); cleanup=false)
        try
            write(temporary, code)
            Base.Filesystem.rename(temporary, path)
        finally
            rm(temporary; force=true)
        end
        files = readdir(directory; join=true)
        length(files) > limit && foreach(file -> rm(file; force=true),
                                         sort!(files; by=mtime)[1:end-limit])
    catch err
        err isa Union{SystemError,Base.IOError} || rethrow()
        @debug "Could not keep machine code" exception=err
    end
    return code
end

# what `ptxas` makes of PTX code, as text, with the lines of the PTX code that instructions belong to
function GPUCompiler.machine_code(@nospecialize(job::AnyCUDAJob), asm::String)
    if !has_disassembler()
        @warn "`nvdisasm` is missing, so some kernels are compiled without optimizations that need to see their machine code." maxlog=1
        return nothing
    end
    called = (m[1] for m in eachmatch(r"\.extern\s+\.func\s+(?:\([^)]*\)\s*)?([\w$]+)", asm))
    rdc = job.config.params.rdc || !issubset(called, functions_of_ptxas)
    options = ptxas_options(job, rdc)
    job.config.debug_level == 0 && push!(options, "--generate-line-info")
    params = job.config.params
    key = (asm, options, params.ptxas_flags, cpu_name(params.sm), compiler_version())
    return kept_machine_code(key) do
        cubin, _ = run_ptxas(job, asm, options)
        try
            disassembled(cubin, `--print-line-info-ptx`)
        finally
            rm(cubin)
        end
    end
end

# assemble PTX code into a cubin, linking the device runtime if needed. this only runs
# external tools on private temporary files, so it does not need `cufunction_lock`.
function assemble(@nospecialize(job::CompilerJob), asm::String, needs_cudadevrt::Bool)
    arch = cpu_name(job.config.params.sm)

    ## relocatable device code
    rdc = needs_cudadevrt || job.config.params.rdc
    ptxas_opts = ptxas_options(job, rdc)
    nvlink_opts = job.config.debug_level >= 2 ? ["--debug"] : String[]

    ptxas_output, _ = run_ptxas(job, asm, ptxas_opts)

    # link device libraries, if necessary
    #
    # this requires relocatable device code, which prevents certain optimizations and
    # usually hurts performance. as such, we only do so when absolutely necessary, or when
    # requested with `rdc=true`.
    # TODO: try LTO, `--link-time-opt --nvvmpath /opt/cuda/nvvm`.
    #       fails with `Ignoring -lto option because no LTO objects found`
    if !rdc
        image = read(ptxas_output)
        rm(ptxas_output)
        return image
    end
    nvlink_output = tempname(cleanup=false) * ".cubin"
    append!(nvlink_opts, [
        "--verbose", "--extra-warnings",
        "--arch", arch,
        "--library-path", dirname(CUDA_Compiler.libcudadevrt),
        "--library", "cudadevrt",
        "--output-file", nvlink_output,
        ptxas_output
    ])
    proc, log = run_and_collect(`$(CUDA_Compiler.nvlink()::Cmd) $nvlink_opts`)
    if !success(proc)
        reason = proc.termsignal > 0 ? "nvlink received signal $(proc.termsignal)" :
                                       "nvlink exited with code $(proc.exitcode)"
        msg = "Failed to link PTX code ($reason)"
        msg *= "\nInvocation arguments: $(join(nvlink_opts, ' '))"
        if !isempty(log)
            msg *= "\n" * log
        end
        msg *= "\nIf you think this is a bug, please file an issue and attach $(ptxas_output)"
        error(msg)
    elseif !isempty(log)
        @debug "PTX linker info log:\n" * log _group=:CUDA
    end
    rm(ptxas_output)

    image = read(nvlink_output)
    rm(nvlink_output)
    return image
end

# link a compiled image into a session-local `CuFunction` on the active context
function link_kernel(image::Vector{UInt8}, entry::String,
                     relocs::GPUCompiler.Relocations)
    # load as an executable kernel object on the current context
    mod = try
        CuModule(image)
    catch err
        # loading synchronizes the device first, which reports exceptions of kernels that
        # ran before; that isn't a problem with the image.
        err isa CuError || rethrow()

        # Module loading during capture is unsupported by older drivers. Let the
        # capture caller handle the original error without reporting a bad image.
        if ERROR_STREAM_CAPTURE_UNSUPPORTED <= err.code <= ERROR_STREAM_CAPTURE_IMPLICIT
            rethrow()
        end

        # the driver rejected our compiled image (e.g. ERROR_NOT_SUPPORTED). dump the cubin
        # so the failure can be reported with a reproducer, mirroring how we keep the PTX
        # around when `ptxas` fails above.
        cubin = tempname(cleanup=false) * ".cubin"
        write(cubin, image)
        @error "Failed to load compiled kernel image.\nIf you think this is a bug, please file an issue and attach $(cubin)"
        if parse(Bool, get(ENV, "BUILDKITE", "false"))
            run(`buildkite-agent artifact upload $(cubin)`)
        end
        rethrow()
    end
    # patch every relocation record with its session-resolved word. resolution permanently
    # roots the referenced Julia values, so no per-kernel root bookkeeping is needed.
    for (rec, word) in GPUCompiler.resolved_relocations(relocs)
        ptr_ref = Ref{CuPtr{Cvoid}}()
        size_ref = Ref{Csize_t}()
        cuModuleGetGlobal_v2(ptr_ref, size_ref, mod, rec.name)
        rec.offset + sizeof(UInt) <= size_ref[] ||
            error("Relocation '$(rec.name)+$(rec.offset)' is outside its " *
                  "$(size_ref[])-byte global")
        word_ref = Ref(word)
        cuMemcpyHtoD_v2(ptr_ref[] + rec.offset, word_ref, sizeof(UInt))
    end
    return CuFunction(mod, entry)
end

# look up the cached compilation artifacts for `job`, running the compiler on a miss.
#
# Storage is managed by `GPUCompiler.cached_results`: Julia's integrated code cache on 1.11+
# (which also persists artifacts through precompilation), or a session-local store on 1.10.
# `image === nothing` identifies a freshly-created `CUDACompilerResults` that hasn't been
# compiled yet. Every lookup is reported to the `@device_code_*` hook, so reflection
# observes cached kernels without recompiling them.
#
# Must be called with `cufunction_lock` held. Code generation happens under that lock, but
# it is released while `ptxas` and `nvlink` run, so that other tasks can generate or look
# up other kernels in the meantime. Concurrent requests for a job that is being assembled
# wait for that result instead of compiling the job again.
#
# Specialize on the target/parameter types so callers can avoid boxing CompilerJob.
# Keep the body out of callers that specialize per kernel.
@noinline function compile_or_lookup(job::CompilerJob)::CUDACompilerResults
    GPUCompiler.run_compile_hook(job)
    while true
        res = GPUCompiler.cached_results(CUDACompilerResults, job)
        if res !== nothing && res.image !== nothing
            return res
        end
        cache = active_kernel_cache()
        if cache !== nothing
            res = cache.lookup(job)::Union{Nothing,CUDACompilerResults,GPUCompiler.AccuraciesNeeded}
            res isa GPUCompiler.AccuraciesNeeded && throw(res)
            res === nothing || return res
        end
        assembled = get(assembling_jobs, job, nothing)
        assembled === nothing && return compile_and_store(job)
        # the other task may fail, in which case we compile the job ourselves
        Base.wait(assembled)
    end
end

# kept separate so that the cache-hit path above stays cheap
@noinline function compile_and_store(job::CompilerJob)::CUDACompilerResults
    t0 = time_ns()
    ptx = try
        emit_ptx(job)
    catch err
        # (another session needn't generate this kernel to learn that)
        cache = active_kernel_cache()
        err isa GPUCompiler.AccuraciesNeeded && cache !== nothing && cache.store(job, err)
        rethrow()
    end
    compile_time = time_ns() - t0
    assembled = Threads.Condition(cufunction_lock)
    assembling_jobs[job] = assembled
    try
        # when the lock is held reentrantly, this keeps it held and assembles under it
        unlock(cufunction_lock)
        cache = active_kernel_cache()
        t0 = time_ns()
        image, final = try
            asm, final = with_known_numbers(job, ptx.asm, ptx.entry, ptx.known_words)
            run_tools() = assemble(job, asm, ptx.needs_cudadevrt)
            (cache === nothing ? run_tools() :
                cache.assemble(run_tools, job, asm, ptx.needs_cudadevrt)::Vector{UInt8}), final
        finally
            # (not counting the wait for the lock)
            compile_time += time_ns() - t0
            # an interrupt here would leave us without the lock, unable to wake waiters
            Base.disable_sigint(() -> lock(cufunction_lock))
        end
        record_compilation!(compile_time / 1e9)

        # GPUCompiler selects persistent or session-local storage from the relocation
        # strategy and the Julia runtime's relocation support.
        res = GPUCompiler.cached_results(CUDACompilerResults, job)::CUDACompilerResults
        res.entry = ptx.entry
        res.relocations = ptx.relocations
        res.exception_sites = ptx.exception_sites
        # (kernels that fit their parameter budget take all arguments by value)
        plan = ptx.param_spill
        res.param_spill = plan === nothing || isempty(plan.spilled) ? nothing : plan
        res.param_spill === nothing || log_param_spill(job, res.param_spill)
        res.levels_in_use = ptx.levels_in_use
        res.accesses = ptx.accesses
        res.image = image
        cache === nothing || !final || cache.store(job, res)
        return res
    finally
        delete!(assembling_jobs, job)
        notify(assembled)
    end
end

# jobs whose PTX code is being assembled, see `compile_or_lookup`
const assembling_jobs = Dict{CompilerJob,Threads.Condition}()


## compilation statistics, reported by `CUDA.@timed` and `CUDA.@time`

mutable struct CompileStats
    # kernels compiled to a device image, and the time that took
    Base.@atomic compile_count::Int
    Base.@atomic compile_time::Float64

    # kernel images loaded into a context
    Base.@atomic link_count::Int
end

CompileStats() = CompileStats(0, 0.0, 0)

Base.copy(stats::CompileStats) =
    CompileStats(stats.compile_count, stats.compile_time, stats.link_count)

Base.:(-)(a::CompileStats, b::CompileStats) = (;
    compile_count = a.compile_count - b.compile_count,
    compile_time  = a.compile_time  - b.compile_time,
    link_count    = a.link_count    - b.link_count)

const compile_stats = CompileStats()

# (not while generating output, which would persist the counts in the package image)
function record_compilation!(time::Float64)
    ccall(:jl_generating_output, Cint, ()) == 1 && return
    Base.@atomic compile_stats.compile_count += 1
    Base.@atomic compile_stats.compile_time += time
    return
end

function record_link!()
    ccall(:jl_generating_output, Cint, ()) == 1 && return
    Base.@atomic compile_stats.link_count += 1
    return
end


## helpers

# run a binary and collect all relevant output
function run_and_collect(cmd)
    stdout = Pipe()
    proc = run(pipeline(ignorestatus(cmd); stdout, stderr=stdout), wait=false)
    close(stdout.in)

    # (not on another task, which would inherit the caller's scoped values, like a graph
    # capture, and could keep them alive)
    log = strip(String(read(stdout)))
    Base.wait(proc)

    return proc, log
end
