using CUDA.CUDACore: compress!, is_compressed, supports_generic_compression

@testset "compress!" begin
    a = CuArray(rand(Float32, 1000, 2000))
    values, address = Array(a), pointer(a)
    @test !is_compressed(a)

    if supports_generic_compression()
        @test compress!(a)
        @test is_compressed(a) && pointer(a) != address
        @test compress!(a)      # a second time changes nothing
        b = a .+ 1              # kernels read it, and new arrays are ordinary ones
        @test !is_compressed(b) && Array(b) == values .+ 1
        copyto!(a, b)
        @test is_compressed(a) && Array(a) == values .+ 1
    else
        @test !compress!(a) && pointer(a) == address
        @test Array(a) == values
    end

    # an array that shares its memory stays where it is
    c = CuArray(values)
    part = view(c, :, 2:3)
    address = pointer(c)
    @test !compress!(c) && pointer(c) == address
    @test Array(part) == values[:, 2:3]

    # and so does one of another device
    if length(devices()) > 1
        d = CuArray(values)
        address = pointer(d)
        other = first(filter(!=(device()), collect(devices())))
        @test !device!(() -> compress!(d), other) && pointer(d) == address
    end
end
