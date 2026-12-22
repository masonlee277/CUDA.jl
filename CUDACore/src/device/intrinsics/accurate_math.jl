# Replacements for floating-point functions of Base with a slow or inexact device version

# in a table of its own, which `method_tables` leaves out if the compiler target says so. The methods
# hide those of `method_table` with the same arguments, so they cannot call these.
Base.Experimental.@MethodTable(accurate_math)
macro accurate_override(ex)
    esc(GPUToolbox.Overlays.device_override(__module__, GlobalRef(CUDACore, :accurate_math), ex))
end


## powers

# Small literal powers. A chain of multiplications rounds at every step, so add back what the
# roundings lost: `h + l` is a square and `p + c` the power, with `l` and `c` small. `add_rn`
# keeps the back-end from fusing the last product into the sum, which counts its error twice.
#
# For Float32 the error is at most 0.5001 ulp if the power is above 2^-100, or 0.75 ulp if
# subnormals are flushed. Below that the lost parts are subnormal themselves. If they are kept, the
# error is at most 1 ulp for positive and 1.5 ulp for negative powers. If they are flushed, it is
# that of the multiplications. `p` can overflow when the power itself rounds to a finite number,
# which happens for `x^-3` with `abs(x)` of 1.4323644f-13 or the next number.
@inline function add_correction(p::T, c::T) where {T}
    ifelse(zero(T) < abs(p) < T(Inf), add_rn(p, c), p)
end

@inline function square_and_error(x)
    h = x * x
    return h, fma(x, x, -h)
end

@inline function pow4(x)
    h, l = square_and_error(x)
    p, e = square_and_error(h)
    return p, fma(h, 2l, e)
end

const LiteralPowerBase = Union{Float32, Float64}

@accurate_override @inline Base.literal_pow(::typeof(^), x::LiteralPowerBase, ::Val{4}) =
    add_correction(pow4(x)...)

@accurate_override @inline function Base.literal_pow(::typeof(^), x::LiteralPowerBase, ::Val{5})
    q, d = pow4(x)
    p = q * x
    add_correction(p, fma(d, x, fma(q, x, -p)))
end

@accurate_override @inline function Base.literal_pow(::typeof(^), x::LiteralPowerBase, ::Val{6})
    h, l = square_and_error(x)
    t = h * x
    u = fma(l, x, fma(h, x, -t))
    p, e = square_and_error(t)
    add_correction(p, fma(t, 2u, e))
end

# With `y` close to `1 / x` and `e = 1 - x * y`, the power `x^-n` is `y^n * (1 + n * e)`.
@inline approximate_inv(x::Float32) = ccall("llvm.nvvm.rcp.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline approximate_inv(x::Float64) = inv(x)

@accurate_override @inline function Base.literal_pow(::typeof(^), x::LiteralPowerBase, ::Val{-3})
    y = approximate_inv(x)
    h, l = square_and_error(y)
    p = h * y
    add_correction(p, fma(p, 3 * fma(-x, y, one(x)), fma(l, y, fma(h, y, -p))))
end

@accurate_override @inline function Base.literal_pow(::typeof(^), x::LiteralPowerBase, ::Val{-4})
    y = approximate_inv(x)
    p, c = pow4(y)
    add_correction(p, fma(p, 4 * fma(-x, y, one(x)), c))
end


## scaling by a power of two

@device_function scale_exponent(x::Float64, n::Int32) = ccall("extern __nv_ldexp", llvmcall, Cdouble, (Cdouble, Int32), x, n)
@device_function scale_exponent(x::Float32, n::Int32) = ccall("extern __nv_ldexpf", llvmcall, Cfloat, (Cfloat, Int32), x, n)

# an exponent that does not fit an Int32 gives zero or infinity, as the closest one that does
@accurate_override Base.ldexp(x::Union{Float32, Float64}, n::Signed) =
    scale_exponent(x, clamp(n, typemin(Int32), typemax(Int32)) % Int32)
@accurate_override Base.ldexp(x::Union{Float32, Float64}, n::Unsigned) =
    scale_exponent(x, min(n, typemax(Int32) % UInt32) % Int32)


## extrema

# `ccall` cannot pass a Float16 to an intrinsic
for (f, intrinsic) in ((:min, "llvm.minimum.f16"), (:max, "llvm.maximum.f16"))
    ir = """
        declare half @$intrinsic(half, half)
        define half @entry(half %x, half %y) #0 {
          %r = call half @$intrinsic(half %x, half %y)
          ret half %r
        }
        attributes #0 = { alwaysinline }"""
    @eval @accurate_override Base.$f(x::Float16, y::Float16) =
        Base.llvmcall(($ir, "entry"), Float16, Tuple{Float16, Float16}, x, y)
end

@accurate_override Base.minmax(x::Float16, y::Float16) = min(x, y), max(x, y)
