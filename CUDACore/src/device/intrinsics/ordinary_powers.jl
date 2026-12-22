# Powers of ordinary numbers, with the same bits as libdevice's `__nv_powf`
#
# That function computes `x^y` as `2^(y * log2(x))`, with the logarithm as a sum of two numbers. Many
# of its instructions are for special operands, but run for all of them. Here, one check finds out
# whether `x` is a positive normal number and `y * log2(x)` at most 125, so that the result is a
# normal number too. Then the steps in between are enough. Other operands are left to the library.

# in a table of its own, which `method_tables` leaves out if the compiler target says so
Base.Experimental.@MethodTable(ordinary_powers)
macro ordinary_override(ex)
    esc(GPUToolbox.Overlays.device_override(__module__, GlobalRef(CUDACore, :ordinary_powers), ex))
end

@device_function approximate_inv(x::Float32) = ccall("llvm.nvvm.rcp.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)

# `mul_rn` keeps the back-end from fusing two products into the sums that compute their rounding errors.
@ordinary_override @inline function Base.:(^)(x::Float32, y::Float32)
    # x = 2^e * m, with m between sqrt(1/2) and sqrt(2)
    bits = reinterpret(UInt32, x)
    e_bits = (bits - reinterpret(UInt32, 0.70710677f0)) & 0xff800000
    m = reinterpret(Float32, bits - e_bits)
    e = reinterpret(Int32, e_bits) * 1.1920929f-7

    # log2(x) = hi + lo, by a polynomial in s = 2(m - 1) / (m + 1)
    f = m - 1f0
    r = approximate_inv(m + 1f0)
    s = mul_rn(2f0 * f, r)
    s_lo = r * fma(-s, f, 2f0 * (f - s))
    s² = s * s
    p = s² * fma(fma(fma(s², 0.00065688626f0, 0.0032181653f0), s², 0.018033719f0), s², 0.12022459f0)
    h = fma(s, 1.442695f0, e)
    l = fma(s, 1.9251367f-8, fma(s_lo, 1.442695f0, fma(s, 1.442695f0, e - h)))
    l = fma(p, s, fma(3f0 * p, s_lo, l))
    hi = h + l
    lo = l - (hi - h)

    # y * log2(x) = i + q, with the integer i in the lowest bits of `shifted`
    t = mul_rn(hi, y)
    t_lo = fma(lo, y, fma(hi, y, -t))
    shifted = t + 12582912f0
    i = shifted - 12582912f0
    is_ordinary = (bits - 0x00800000 < 0x7f000000) & (abs(t) <= 125f0) & (abs(t - i) < 0.5f0)
    is_ordinary || return ccall("extern __nv_powf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)

    q = (t - i) + t_lo
    z = fma(fma(fma(q, 0.00015239252f0, 0.0013391353f0), q, 0.009618839f0), q, 0.05550359f0)
    z = fma(fma(fma(z, q, 0.24022645f0), q, 0.6931472f0), q, 1f0)
    return reinterpret(Float32, reinterpret(UInt32, z) + (reinterpret(UInt32, shifted) << 23))
end
