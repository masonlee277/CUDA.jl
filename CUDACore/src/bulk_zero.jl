# Zero-filling of arrays with the bulk stores of Blackwell

const BULK_ZERO_BYTES_PER_BLOCK = Int64(128 * 1024)
const BULK_ZERO_MINIMUM_BYTES = 8 * 1024 * 1024

"""
    supports_bulk_zero(dev::CuDevice, address, bytes)

Whether `bytes` bytes of memory at `address` are to be set to zero with bulk stores on `dev`. Smaller
arrays, addresses or sizes that are not a multiple of 8, and devices before compute capability 10.0
use `memset`. Adding `F9` to the comma-separated list `ENV["AEOLUS_INFRA_DISABLE"]` turns this off.
"""
supports_bulk_zero(dev::CuDevice, address, bytes) = supports_bulk_zero(capability(dev), address, bytes)

function supports_bulk_zero(capability::VersionNumber, address::UInt64, bytes)
    capability ≥ v"10.0" || return false
    bytes ≥ BULK_ZERO_MINIMUM_BYTES && bytes % 8 == 0 && address % 8 == 0 || return false
    return "F9" ∉ eachsplit(get(ENV, "AEOLUS_INFRA_DISABLE", ""), ',')
end

# Each block has one thread, which zeroes one range of the array
function bulk_zero_kernel!(array, bytes::Int64)
    start = (blockIdx().x - Int64(1)) * BULK_ZERO_BYTES_PER_BLOCK
    bulk_zero!(pointer(array) + start, min(BULK_ZERO_BYTES_PER_BLOCK, bytes - start))
    return nothing
end

function bulk_zero!(A::DenseCuArray)
    bytes = Int64(sizeof(A))
    # one kernel for all element types and numbers of dimensions
    data = reinterpret(UInt64, reshape(A, length(A)))
    @cuda threads=1 blocks=cld(bytes, BULK_ZERO_BYTES_PER_BLOCK) bulk_zero_kernel!(data, bytes)
    return A
end
