# Floating-point functions of Base without branches, exceptions or calls. The results are the same.

# in a table of its own, which `method_tables` leaves out if the compiler target says so. The methods
# hide those of `method_table` with the same arguments, so they cannot call these.
Base.Experimental.@MethodTable(branchless_math)
macro branchless_override(ex)
    esc(GPUToolbox.Overlays.device_override(__module__, GlobalRef(CUDACore, :branchless_math), ex))
end

# Base throws for a negative number, which takes a branch, and stack space for the exception.
# Return NaN there, as the other functions do on the device.
@branchless_override Base.sqrt(x::Float64) = ccall("llvm.sqrt.f64", llvmcall, Cdouble, (Cdouble,), x)
@branchless_override Base.sqrt(x::Float32) = ccall("llvm.sqrt.f32", llvmcall, Cfloat, (Cfloat,), x)

# Base's definition without its branches. The comparisons are the same, so NaN, zeros of either sign
# and bounds in the wrong order give the same result.
@branchless_override @inline function Base.clamp(x::Union{Float16, Float32, Float64}, lo::Real, hi::Real)
    T = promote_type(typeof(x), typeof(lo), typeof(hi))
    ifelse(x > hi, convert(T, hi), ifelse(x < lo, convert(T, lo), convert(T, x)))
end

@device_function fmod(x::Float64, y::Float64) = ccall("extern __nv_fmod", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_function fmod(x::Float32, y::Float32) = ccall("extern __nv_fmodf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)
@branchless_override @inline function Base.rem(x::T, y::T) where {T<:Union{Float32, Float64}}
    # a fractional part is exact, unless the back-end fuses a product in `x` into the subtraction
    isone(y) && return copysign(sub_rn(x, trunc(x)), x)
    return fmod(x, y)
end
