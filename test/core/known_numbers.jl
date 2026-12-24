using CUDACore: argument_bounds, argument_numbers, ask_device, constant_numbers, constants_for_approximates, find_known_numbers, is_approximate, known_numbers,
                last_numbers, numbers_by_key, NumbersOfLaunch, put_known_numbers, read_functions

# parameters that say so, and the same ones in a type that doesn't
struct KeptParameters{T}
    divisor::Float32
    exponent::Float32
    limits::Tuple{Float32,Float32}
    factor::Float32
    option::Float32
    more::T
end
struct OtherParameters
    kept::NTuple{6,Float32}
end
CUDACore.constant_numbers(::Type{<:KeptParameters}) = true

# integers count only in a type that says so, also inside of one whose numbers are kept
struct KeptIntegers{T}
    values::T
end
CUDACore.constant_integers(::Type{<:KeptIntegers}) = true

# the code that the pass makes from PTX code, with answers in place of a device
module TextOfKnownNumbers
    header = """
    .version 8.0
    .target sm_90
    .address_size 64
    .visible .entry example(
    .param .u64 example_param_0,
    .param .align 4 .b8 example_param_1[24]
    )
    {
    .reg .pred %p<9>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<4>;
    \tmov.b64 \t%rd1, example_param_1;
    \tld.param.b32 \t%r1, [%rd1];
    \tld.param.v2.b32 \t{%r2, %r3}, [example_param_1+4];
    \tld.param.b64 \t%rd2, [example_param_0];
    \tld.global.b32 \t%r10, [%rd2];
    """
    example(body) = header * join("\t" .* strip.(split(strip(body), '\n')), '\n') * "\n\tst.global.b32 \t[%rd2], %r30;\n\tret;\n}\n"
    numbers = Dict((1, 0) => 273.16f0, (1, 4) => 2.0f0, (1, 8) => 0.5f0)
    value_of(parameter, byte) = haskey(numbers, (parameter, byte)) ? reinterpret(UInt32, numbers[(parameter, byte)]) : nothing
end

function example_with_numbers(body, results; differ=UInt64[0])
    asm = TextOfKnownNumbers.example(body)
    found = find_known_numbers(asm, "example", TextOfKnownNumbers.value_of)
    found === nothing && return asm, found
    words = UInt32[get(results, r, 0) isa Bool ? get(results, r, 0) : reinterpret(UInt32, Float32(get(results, r, 0))) for r in found.question.registers[1]]
    for (_, r) in found.question.divisors[1]
        append!(words, reinterpret(UInt32, [273.16f0, 0.00366085791f0]))
    end
    return put_known_numbers(found, [(words, fill(differ[1], length(found.question.divisors[1])))]), found
end

@testset "known numbers in PTX code" begin
    # what depends on nothing else is asked, and used
    asm, found = example_with_numbers("""
        mul.rn.f32 \t%r11, %r2, %r3;
        rcp.approx.f32 \t%r12, %r1;
        fma.rn.f32 \t%r30, %r10, %r11, %r12;""", Dict("%r11" => 1, "%r12" => 0.25))
    @test found.question.registers[1] == ["%r11", "%r12"]
    @test occursin("fma.rn.f32 \t%r30, %r10, 0f3F800000, 0f3E800000;", asm)
    @test occursin("rcp.approx.f32 \t%r12, %r1;", asm)     # (with the loaded number)
    @test occursin("rcp.approx.f32 \t%r12, %r1;", found.question.asm) && occursin("ld.global.b32 %r1,", found.question.asm)

    # a division by a known number is a product, if the device says that it is the same
    division = "div.approx.f32 \t%r30, %r10, %r1;"
    @test occursin("mul.rn.f32 \t%r30, %r10, 0f$(uppercase(string(reinterpret(UInt32, 0.00366085791f0); base=16)));", first(example_with_numbers(division, Dict())))
    @test occursin(division, first(example_with_numbers(division, Dict(); differ=UInt64[1])))
    # with a loaded number, or with none at all, nothing changes
    @test occursin("div.approx.f32 \t%r30, %r1, %r10;", first(example_with_numbers("div.approx.f32 \t%r30, %r1, %r10;", Dict())))
    @test example_with_numbers("add.rn.f32 \t%r30, %r10, %r10;", Dict())[1] == TextOfKnownNumbers.example("add.rn.f32 \t%r30, %r10, %r10;")

    # a sum or a product that `ptxas` may still fuse
    @test CUDACore.rounds_as_it_likes("\tadd.f32 \t%r1, %r2, %r3;") && CUDACore.rounds_as_it_likes("\tmul.ftz.f32 \t%r1, %r2, %r3;")
    @test !CUDACore.rounds_as_it_likes("\tadd.rn.f32 \t%r1, %r2, %r3;\n\tfma.rn.f32 \t%r1, %r2, %r3, %r4;\n\tadd.s32 \t%r1, %r2, %r3;")

    # approximate instructions don't meet a constant behind a choice, though everything else gets its numbers
    asm, _ = example_with_numbers("""
        setp.lt.f32 \t%p1, %r10, %r2;
        selp.f32 \t%r11, %r2, %r10, %p1;
        rcp.approx.f32 \t%r12, %r11;
        mul.rn.f32 \t%r30, %r12, %r3;""", Dict())
    @test occursin("selp.f32 \t%r11, %r2, %r10, %p1;", asm) && occursin("mul.rn.f32 \t%r30, %r12, 0f3F000000;", asm)
    @test isempty(constants_for_approximates(split(asm, '\n')))

    # nor behind an equality, after which `%r10` is a constant
    @test occursin("setp.eq.f32 \t%p1, %r10, %r2;", first(example_with_numbers("setp.eq.f32 \t%p1, %r10, %r2;\nselp.f32 \t%r30, %r10, %r3, %p1;", Dict())))

    # a comparison of known numbers leaves one way
    options(result) = first(example_with_numbers("""
        setp.gt.f32 \t%p1, %r2, %r3;
        mov.b32 \t%r30, %r10;
        @%p1 bra \t\$L_1;
        mul.rn.f32 \t%r30, %r10, %r10;
        \$L_1:
        selp.f32 \t%r30, %r30, %r10, %p1;""", Dict("%p1" => result)))
    @test occursin("\tbra \t\$L_1;", options(true)) && !occursin("bra", options(false))
    @test occursin("mov.f32 \t%r30, %r30;", options(true)) && occursin("mov.f32 \t%r30, %r10;", options(false))

    # an integer that turns into a number
    asm, found = example_with_numbers("""
        cvt.rn.f32.s32 \t%r11, %r2;
        mul.rn.f32 \t%r30, %r10, %r11;""", Dict("%r11" => 1))
    @test found.question.registers[1] == ["%r11"] && occursin("mul.rn.f32 \t%r30, %r10, 0f3F800000;", asm)

    # but it stays if an approximate instruction had only a constant then
    body = """
        setp.gt.f32 \t%p1, %r2, %r3;
        mov.b32 \t%r11, 0f40400000;
        @%p1 bra \t\$L_1;
        mov.b32 \t%r11, %r10;
        \$L_1:
        rcp.approx.f32 \t%r30, %r11;"""
    @test occursin("@%p1 bra", first(example_with_numbers(body, Dict("%p1" => true))))
    @test !occursin("bra", first(example_with_numbers(body, Dict("%p1" => false))))

    # also if the block that the branch leads to stands behind the end of the kernel, where nothing else leads to
    behind_the_end = """
        setp.gt.f32 \t%p1, %r2, %r3;
        mov.b32 \t%r11, 0f41300000;
        @%p1 bra \t\$L_2;
        \$L_1:
        rcp.approx.f32 \t%r30, %r11;
        st.global.b32 \t[%rd2], %r30;
        ret;
        \$L_2:
        mov.b32 \t%r11, %r10;
        bra.uni \t\$L_1;"""
    @test occursin("@%p1 bra", first(example_with_numbers(behind_the_end, Dict("%p1" => false))))
    @test !occursin("@%p1 bra", first(example_with_numbers(behind_the_end, Dict("%p1" => true))))

    # a number of ours isn't the second one of two that an approximate instruction can meet, either
    beside_another = """
        setp.gt.f32 \t%p1, %r10, 0f41200000;
        setp.lt.f32 \t%p2, %r10, 0f40A00000;
        selp.f32 \t%r11, 0f41300000, %r10, %p1;
        selp.f32 \t%r12, %r2, %r11, %p2;
        rcp.approx.f32 \t%r30, %r12;"""
    @test first(example_with_numbers(beside_another, Dict())) == TextOfKnownNumbers.example(beside_another)
    # (without the approximate instruction, it gets there)
    @test occursin("selp.f32 \t%r12, 0f40000000, %r11, %p2;", first(example_with_numbers(replace(beside_another, "rcp.approx.f32 \t" => "abs.f32 \t"), Dict())))

    # what the reader has to see: a statement behind a label or a brace, and braces inside of a function
    reads(body) = only(read_functions(split(TextOfKnownNumbers.example(body), '\n')))
    @test !CUDACore.has_one_value(reads("mov.b32 \t%r11, %r1;\n\$L_1: mov.b32 \t%r11, %r10;"), "%r11")
    @test !CUDACore.has_one_value(reads("{\nmov.b32 \t%r11, %r1;\n} mov.b32 \t%r11, %r10;"), "%r11")
    @test CUDACore.has_one_value(reads("{\nmov.b32 \t%r11, %r1;\n}\nmov.b32 \t%r12, %r1;"), "%r12")
    # a branch or an approximate instruction that nobody has read: this kernel gets no numbers
    for line in ("\$L_1: bra.uni \t\$L_2;", "{ rcp.approx.f32 \t%r11, %r10; mov.b32 \t%r12, %r11; }")
        @test last(example_with_numbers("mul.rn.f32 \t%r30, %r10, %r2;\n" * line, Dict())) === nothing
    end
    @test last(example_with_numbers("mul.rn.f32 \t%r30, %r10, %r2;\n\$L_1:\nbra.uni \t\$L_1;", Dict())) !== nothing
    with_braces = replace(TextOfKnownNumbers.example("BEGIN\nmov.b32 \t%r11, %r1;\nEND\nmov.b32 \t%r11, %r10;"), "\tBEGIN" => "{", "\tEND" => "}")
    @test only(read_functions(split(with_braces, '\n'))).definitions["%r11"] == 2
end

ptx_lines(body) = split("header\n.visible .entry example(\n)\n{\n.reg .b32 %r<40>;\n" * join("\t" .* strip.(split(strip(body), '\n')), '\n') * "\n\tret;\n}\n", '\n')

@testset "equal in two steps" begin
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.le.f32 \t%p1, %r1, 0f43889333;\nsetp.ltu.f32 \t%p2, %r1, 0f43889333;")) == []
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.le.f32 \t%p1, %r1, 0f43889333;\nsetp.ge.f32 \t%p2, %r1, 0f43889333;")) == [6, 7]
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.le.f32 \t%p1, %r1, 0f43889333;\nsetp.leu.f32 \t%p2, 0f43889333, %r1;")) == [6, 7]
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.eq.f32 \t%p1, %r1, 0f43889333;\nsetp.lt.f32 \t%p2, %r1, 0f43889333;")) == [6, 7]
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.le.f32 \t%p1, %r1, 0f43889333;\nsetp.ge.f32 \t%p2, %r2, 0f43889333;\nsetp.ge.f32 \t%p3, %r1, 0f43889334;")) == []
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.le.f32 \t%p1, %r1, 0f00000000;\nsetp.ge.f32 \t%p2, %r1, 0f80000000;")) == [6, 7]      # 0 and -0
    # a limit beside a comparison with the same number
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.ge.f32 \t%p1, %r1, 0f40000000;\nmin.f32 \t%r2, %r1, 0f40000000;")) == [6, 7]
    @test CUDACore.equalities_in_two_steps(ptx_lines("setp.ge.f32 \t%p1, %r1, 0f40000000;\nmin.f32 \t%r2, %r1, 0f40000001;\nmin.f32 \t%r3, %r1, 0f40000001;")) == []
end

@testset "comparisons out of range" begin
    # (the comparison is the last line, and the others make its first operand)
    decided(body) = (found = CUDACore.comparisons_out_of_range(ptx_lines(body)); 5 + count(';', body) in found)
    minus_one, zero, one, two, infinity = "0fBF800000", "0f00000000", "0f3F800000", "0f40000000", "0f7F800000"
    for comparison in ("setp.lt.f32 \t%p1", "setp.geu.f32 \t%p1", "min.f32 \t%r9", "max.f32 \t%r9"), (made, inside, outside) in (
            ("ld.global.f32 \t%r2, [%rd1];", (minus_one, zero, two), (infinity, "0fFF800000")), ("abs.f32 \t%r2, %r1;", (one,), (zero, "0f80000000", minus_one, infinity)),
            ("ex2.approx.f32 \t%r2, %r1;", (one,), (zero, minus_one)), ("cos.approx.f32 \t%r2, %r1;", (zero,), (one, minus_one, two)),
            ("add.rn.sat.f32 \t%r2, %r1, %r1;", ("0f3F000000",), (zero, one, two)), ("cvt.rn.f32.s32 \t%r2, %r1;", (), (minus_one, zero, two)),
            ("abs.f32 \t%r3, %r1;\nneg.f32 \t%r4, %r3;\nmov.b32 \t%r2, %r4;", (minus_one,), (zero, one)),
            ("min.f32 \t%r3, %r1, $one;\nmax.f32 \t%r2, %r3, $minus_one;", (zero,), (one, minus_one, two)),
            ("cos.approx.f32 \t%r3, %r1;\nabs.f32 \t%r2, %r3;", ("0f3F000000",), (zero, one, two)), ("max.f32 \t%r3, %r1, $one;\nabs.f32 \t%r2, %r3;", (two,), (zero, one)),
            ("max.f32 \t%r3, %r1, 0f3F000000;\ncvt.sat.f32.f32 \t%r2, %r3;", ("0f3F400000",), (zero, "0f3F000000", one)),
            # from two places, and from the round before: one way that tells it is enough
            ("abs.f32 \t%r2, %r1;\nld.global.f32 \t%r2, [%rd1];", (one,), (zero, minus_one, infinity)), ("abs.f32 \t%r2, %r1;\nmin.f32 \t%r2, %r2, $two;", (one,), (zero, minus_one, two)),
            ("ld.global.f32 \t%r3, [%rd1];\nmax.f32 \t%r2, %r3, $minus_one;\nsin.approx.f32 \t%r3, %r2;", (zero,), (one, minus_one, two)),
            # numbers alone, whatever is made of them
            ("selp.f32 \t%r3, $one, $two, %p2;\nmul.rn.f32 \t%r2, %r3, $two;", (), (zero, one, two)))
        for number in inside, operands in ("%r2, $number", "$number, %r2")
            @test !decided("$made\n$comparison, $operands;")
        end
        for number in outside, operands in ("%r2, $number", "$number, %r2")
            @test decided("$made\n$comparison, $operands;")
        end
    end
    # a choice between equal numbers decides a comparison behind it: the numbers go back. No range is wide enough for an equality
    @test CUDACore.comparisons_out_of_range(ptx_lines("setp.gt.f32 \t%p1, %r1, $one;\nselp.f32 \t%r2, $two, $two, %p1;\nsetp.lt.f32 \t%p2, %r2, $one;")) == [7, 8]
    @test CUDACore.comparisons_out_of_range(ptx_lines("selp.f32 \t%r2, $one, %r3, %p1;\nsetp.eq.f32 \t%p2, %r2, $two;")) == [6, 7]
    # what isn't above 0 is limited to 0, so nothing but one number is left
    @test [6, 7] ⊆ last(constants_for_approximates(ptx_lines("min.f32 \t%r2, 0f00000000, %r1;\ncvt.sat.f32.f32 \t%r3, %r2;\nrcp.approx.f32 \t%r4, %r3;"))[8])
    # a loop: from the second round on, `max` compares a sine with 3e38, and `ptxas` computes both sines (found in the review)
    @test 8 in CUDACore.comparisons_out_of_range(ptx_lines("ld.global.f32 \t%r1, [%rd1];\n\$L_1:\nmax.f32 \t%r2, 0f7F61B1E6, %r1;\nsin.approx.f32 \t%r3, %r2;\nst.global.f32 \t[%rd1], %r3;\nmov.b32 \t%r1, %r3;\nbra.uni \t\$L_1;"))
    @test isempty(CUDACore.comparisons_out_of_range(ptx_lines("ld.global.f32 \t%r2, [%rd1];\nld.global.f32 \t%r3, [%rd1+4];\nsetp.lt.f32 \t%p2, %r2, %r3;")))
end
# (also through copies and choices. The first of each pair leaves one number, the second doesn't)
@testset "numbers that are copied on the way" begin
    ten, eleven = "0f41200000", "0f41300000"
    sees(body) = (lines = ptx_lines(body * "\nrcp.approx.f32 \t%r9, %r8;"); !isempty(constants_for_approximates(lines)) || !isempty(CUDACore.equalities_in_two_steps(lines)) || !isempty(CUDACore.comparisons_out_of_range(lines)))
    copied(limit) = "min.f32 \t%r2, %r1, $limit;\nmov.b32 \t%r3, %r2;\nmax.f32 \t%r8, %r3, $ten;"
    @test sees(copied(ten)) && !sees(copied(eleven))
    chosen(other) = "min.f32 \t%r2, %r1, $ten;\nselp.f32 \t%r3, %r2, $other, %p1;\nmax.f32 \t%r8, %r3, $ten;"
    @test sees(chosen(ten)) && !sees(chosen("%r4"))
    three(last) = "min.f32 \t%r2, %r1, $ten;\nmax.f32 \t%r3, %r2, 0f3F800000;\nmax.f32 \t%r8, %r3, $last;"
    @test sees(three(ten)) && !sees(three("0f40000000"))
    # each of the three lines can be the one that goes
    @test only(constants_for_approximates(ptx_lines(three(ten) * "\nrcp.approx.f32 \t%r9, %r8;"))) == (9 => (false, [6, 7, 8, 9]))
    @test sees("min.f32 \t%r2, %r1, $ten;\nmov.b32 \t%r3, 1092616192;\nmax.f32 \t%r8, %r2, %r3;")      # 10, as an integer
    compared(copy, limit) = "setp.ge.f32 \t%p1, %r1, $ten;\n$copy\nsetp.le.f32 \t%p2, %r8, $limit;"
    @test sees(compared("mov.b32 \t%r8, %r1;", ten)) && !sees(compared("mov.b32 \t%r8, %r1;", eleven))
    @test sees(compared("selp.f32 \t%r8, %r1, %r2, %p3;", ten)) && !sees(compared("selp.f32 \t%r8, %r3, %r2, %p3;", ten))
    # a register that is written on two ways
    @test sees(compared("mov.b32 \t%r8, %r2;\n@%p3 bra \t\$L_1;\nmov.b32 \t%r8, %r1;\n\$L_1:", ten))
end

# What the pass takes for granted, looked at in the machine code. RUN THIS with a new version of `ptxas` before adding it to `ASSEMBLERS_LOOKED_AT`:
# if it fails, the version mustn't get there
@testset "what the assembler does with constants" begin
    head = ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry kernel(.param .align 4 .b8 kernel_param_0[16], .param .u64 kernel_param_1)\n{\n" *
           ".reg .pred %p<9>;\n.reg .f32 %f<40>;\n.reg .b64 %rd<9>;\nld.param.f32 %f1, [kernel_param_0];\nld.param.f32 %f2, [kernel_param_0+4];\nld.param.u64 %rd1, [kernel_param_1];\nld.global.f32 %f10, [%rd1];\n"
    text(body) = head * body * "\nrcp.approx.ftz.f32 %f30, %f29;\nst.global.f32 [%rd1+4], %f30;\n\$L_9:\nret;\n}\n"
    function reciprocals(body)      # that are left for the device
        path = tempname(); write(path * ".ptx", text(body))
        run(`$(CUDACore.CUDA_Compiler.ptxas()) --gpu-name sm_90 --output-file $path.cubin $path.ptx`)
        return count("MUFU.RCP", read(`$(CUDACore.CUDA_Compiler.nvdisasm()) --print-code $path.cubin`, String))
    end
    @test reciprocals("mov.f32 %f29, 0f41200000;") == 0          # this is why no approximate instruction may get a constant
    @test reciprocals("mov.f32 %f29, %f1;") == 1                 # a loaded number stays one
    # instructions with loaded operands stay, also if others next to them have the same number written
    @test reciprocals("mul.rn.f32 %f28, %f10, 0f41200000;\nst.global.f32 [%rd1+8], %f28;\nmul.rn.f32 %f29, %f1, %f2;") == 1
    @test reciprocals("setp.gt.f32 %p1, %f10, 0f41200000;\nselp.f32 %f28, 0f41300000, 0f41400000, %p1;\nst.global.f32 [%rd1+8], %f28;\nadd.rn.f32 %f29, %f10, %f1;") == 1

    # Ways on which one number can be left. Whatever the assembler makes of them, the pass has to see each one that it folds
    ten, infinity = "0f41200000", "0f7F800000"
    ways = ["a written number" => "mov.f32 %f29, $ten;",
            "one more constant beside another" => "setp.gt.f32 %p1, %f10, 0f00000000;\nsetp.gt.f32 %p2, %f10, 0f3F000000;\nselp.f32 %f28, %f10, $ten, %p1;\nselp.f32 %f29, %f28, 0f41300000, %p2;",
            "the same with branches" => "mov.f32 %f29, 0f3F800000;\nsetp.gt.f32 %p1, %f10, 0f00000000;\n@%p1 bra \$L_5;\nmov.f32 %f29, $ten;\nsetp.gt.f32 %p2, %f10, 0fBF800000;\n@%p2 bra \$L_5;\nmov.f32 %f29, %f10;\n\$L_5:",
            "x >= 10, then min(x, 10)" => "setp.ge.f32 %p1, %f10, $ten;\n@!%p1 bra \$L_9;\nmin.f32 %f29, %f10, $ten;",
            "x > Inf decides a choice" => "setp.gt.f32 %p1, %f10, $infinity;\nselp.f32 %f29, %f10, 0f41300000, %p1;",
            "max(x, Inf)" => "max.f32 %f29, %f10, $infinity;",
            "max(min(x, 10), 10)" => "min.f32 %f28, %f10, $ten;\nmax.f32 %f29, %f28, $ten;",
            "the same through a copy" => "min.f32 %f28, %f10, $ten;\nmov.f32 %f27, %f28;\nmax.f32 %f29, %f27, $ten;",
            "x >= 10 and x <= 10" => "setp.ge.f32 %p1, %f10, $ten;\nsetp.le.f32 %p2, %f10, $ten;\nand.pred %p3, %p1, %p2;\n@!%p3 bra \$L_9;\nmov.f32 %f29, %f10;",
            "x > Inf decides a branch" => "mov.f32 %f29, 0f41300000;\nsetp.gt.f32 %p1, %f10, $infinity;\n@!%p1 bra \$L_5;\nmov.f32 %f29, %f10;\n\$L_5:",
            # what a function can't reach, and what follows from a choice between two equal numbers
            "cos(x) < -273 decides a choice" => "cos.approx.ftz.f32 %f28, %f10;\nsetp.lt.f32 %p1, %f28, 0fC388947B;\nselp.f32 %f29, %f10, $ten, %p1;",
            "|x| < 0" => "abs.f32 %f28, %f10;\nsetp.lt.f32 %p1, %f28, 0f00000000;\nselp.f32 %f29, %f10, $ten, %p1;",
            "2^x < 0" => "ex2.approx.ftz.f32 %f28, %f10;\nsetp.lt.f32 %p1, %f28, 0f00000000;\nselp.f32 %f29, %f10, $ten, %p1;",
            "a choice between 10 and 10, and then 10 < -1" => "setp.gt.f32 %p1, %f10, 0f00000000;\nselp.f32 %f28, $ten, $ten, %p1;\nsetp.lt.f32 %p2, %f28, 0fBF800000;\nselp.f32 %f29, %f10, $ten, %p2;"]
    for (way, body) in ways
        lines = String.(split(text(body), '\n'))
        @test reciprocals(body) == 1 || !isempty(constants_for_approximates(lines)) || !isempty(CUDACore.equalities_in_two_steps(lines)) || !isempty(CUDACore.comparisons_out_of_range(lines))
        # (and it sees them all, folded or not)
        @test !isempty(constants_for_approximates(lines)) || !isempty(CUDACore.equalities_in_two_steps(lines)) || !isempty(CUDACore.comparisons_out_of_range(lines))
    end
    # An integer that swallows the other operand leaves a number, too, and so do sums in which it cancels out. So no integer calculation gets one
    for calculation in ("mul.lo.s32 %r21, %r10, 0;", "and.b32 %r21, %r10, 0;", "or.b32 %r21, %r10, -1;", "shl.b32 %r21, %r10, 32;", "mad.lo.s32 %r21, %r10, 0, 3;")
        @test reciprocals(".reg .b32 %r<30>;\nld.global.u32 %r10, [%rd1];\n$calculation\nadd.s32 %r22, %r21, 3;\ncvt.rn.f32.s32 %f29, %r22;") == 0      # (as `ptxas` 13.5 does it)
    end
    # A comparison for equality never gets a number of ours: behind `x == 10`, `x` is 10
    @test !occursin(ten, first(example_with_numbers("setp.eq.f32 \t%p1, %r10, %r1;\nselp.f32 \t%r30, %r10, %r11, %p1;", Dict())))
end

# Random kernels. Each approximate instruction has a number of its own as input, and its result is stored at a place of its own, so the assembler may
# neither leave it out nor join it with another one. If one is gone, a number of ours has decided its input, and the bits can be others
module RandomKernels
    using Random
    const KNOWN = ("%r1", "%r2", "%r3")
    const VALUES = (273.16f0, 2f0, 1f0, 0.5f0, 5f9, 0f0, -1f0, -0.5f0, -273.16f0)
    const APPROXIMATE = ("rcp.approx.ftz.f32", "sqrt.approx.f32", "rsqrt.approx.f32", "ex2.approx.f32", "lg2.approx.f32", "sin.approx.f32")
    # (the assembler may know in which range their results are)
    const ONE_OPERAND = ("mov.b32", "neg.f32", "abs.f32", "abs.f32", "sqrt.approx.f32", "ex2.approx.f32", "ex2.approx.f32", "sin.approx.f32", "cos.approx.f32", "cvt.sat.f32.f32",
                         "cvt.rn.f32.u32", "cvt.rn.f32.s32", "cvt.rmi.f32.f32")
    const RESULTS_IN_A_RANGE = ("sin.approx.f32", "cos.approx.f32", "ex2.approx.f32", "sqrt.approx.f32")
    literal(x) = "0f" * uppercase(string(reinterpret(UInt32, x); base = 16, pad = 8))

    "The values of the three known numbers, and the lines of a kernel"
    function kernel(rng; approximates = 6)
        values = Tuple(shuffle(rng, collect(VALUES))[1:3])
        literals = (literal.(values)..., literal(Inf32), literal(0f0), literal(-1f0))      # (the same numbers can stand in the code already)
        lines, last = String[], Ref(99)
        next() = "%r$(last[] += 1)"
        number() = rand(rng, Bool) ? rand(rng, KNOWN) : rand(rng, literals)
        predicate() = "%p$(rand(rng, 1:8))"
        comparison(p, x) = "setp.$(rand(rng, ("lt", "le", "gt", "ge", "ltu", "geu"))).f32 \t$p, " * (rand(rng, 1:4) == 1 ? "$(number()), $x;" : "$x, $(number());")
        places = 0      # in memory, one for each number that is loaded or stored
        for _ in 1:approximates
            x = next(); push!(lines, "ld.global.b32 \t$x, [%rd2+$(4(places += 1))];")
            for _ in 1:rand(rng, 2:6)
                kind, y, p = rand(rng, 1:16), next(), predicate()
                if kind <= 2
                    push!(lines, "$(rand(rng, ("min", "max"))).f32 \t$y, $x, $(number());")
                elseif kind <= 5
                    push!(lines, comparison(p, x), "selp.$(rand(rng, ("f32", "b32"))) \t$y, " * (rand(rng, Bool) ? "$x, $(rand(rng, KNOWN))" : "$(rand(rng, KNOWN)), $x") * ", $p;")
                elseif kind <= 7      # a choice between two numbers, which can be the same one
                    push!(lines, comparison(p, x), "selp.f32 \t$y, $(rand(rng, KNOWN)), $(rand(rng, literals)), $p;")
                elseif kind <= 9
                    push!(lines, "$(rand(rng, ONE_OPERAND)) \t$y, $x;", "st.global.b32 \t[%rd2+$(4(places += 1))], $y;")
                elseif kind == 10
                    push!(lines, "fma.rn.f32 \t$y, $x, $(rand(rng, KNOWN)), $(number());")
                elseif kind >= 15      # a short loop, of which the assembler makes copies: what the first round gets, the second has calculated
                    limited, result, label = next(), next(), "\$L_$(last[])"
                    push!(lines, "mov.b32 \t$y, $(rand(rng, (x, x, KNOWN...)));", "mov.b32 \t%r31, 0;", "$label:",
                          "$(rand(rng, ("min", "max"))).f32 \t$limited, $(rand(rng, KNOWN)), $y;", "$(rand(rng, RESULTS_IN_A_RANGE)) \t$result, $limited;",
                          "st.global.b32 \t[%rd2+$(4(places += 1))], $result;", "mov.b32 \t$y, $result;", "add.s32 \t%r31, %r31, 1;", "setp.lt.s32 \t%p10, %r31, 4;", "@%p10 bra \t$label;")
                elseif kind == 13      # two questions about one number, joined
                    push!(lines, comparison("%p9", x), comparison("%p10", x), "$(rand(rng, ("and", "or"))).pred \t$p, %p9, %p10;",
                          "selp.f32 \t$y, $(rand(rng, KNOWN)), $(rand(rng, (x, literals...))), $p;")
                elseif kind == 14      # and the second one behind a branch of the first
                    label = "\$L_$(last[])"
                    push!(lines, "mov.b32 \t$y, $(rand(rng, (x, KNOWN...)));", comparison(p, x), "@$(rand(rng, ("", "!")))$p bra \t$label;",
                          comparison("%p9", x), "selp.f32 \t$y, $(rand(rng, KNOWN)), $(rand(rng, (x, literals...))), %p9;", "$label:")
                elseif kind == 11
                    push!(lines, "$(rand(rng, ("add.s32", "and.b32", "max.s32"))) \t$y, $x, $(rand(rng, KNOWN));")
                else
                    push!(lines, "$(rand(rng, ("add.rn.f32", "mul.rn.f32", "mul.rn.sat.f32"))) \t$y, $x, $(rand(rng, KNOWN));")
                end
                x = y
            end
            y = next(); push!(lines, "$(rand(rng, APPROXIMATE)) \t$y, $x;", "st.global.b32 \t[%rd2+$(4(places += 1))], $y;")
        end
        return values, join([lines; "mov.b32 \t%r30, %r10;"], '\n')
    end

    # all numbers, wherever they are read: this has to lose some, or these kernels show nothing
    function everywhere(line, values)
        startswith(line, r"\tld|\tst") && return line
        integer = occursin(r"^\t\S+\.(s|b)32", line)
        return foldl((l, (r, x)) -> replace(l, Regex("(?<=, )$r\\b") => integer ? "0x" * literal(x)[3:end] : literal(x)), zip(KNOWN, values); init = line)
    end
end

@testset "no approximate instruction is lost in random kernels" begin
    function approximates(text)      # that are left for the device
        path = tempname(); write(path * ".ptx", replace(text, ".reg .b32 %r<40>;" => ".reg .b32 %r<200>;", ".reg .pred %p<9>;" => ".reg .pred %p<11>;"))
        run(`$(CUDACore.CUDA_Compiler.ptxas()) --gpu-name sm_90 --output-file $path.cubin $path.ptx`)
        code = read(`$(CUDACore.CUDA_Compiler.nvdisasm()) --print-code $path.cubin`, String)
        foreach(rm, (path * ".ptx", path * ".cubin"))
        return count(r"MUFU\.", code)
    end
    counts = asyncmap(1:40; ntasks = 4) do seed
        values, body = RandomKernels.kernel(RandomKernels.Random.Xoshiro(seed))
        before = TextOfKnownNumbers.example(body)
        found = find_known_numbers(before, "example", (p, byte) -> p == 1 && byte <= 8 ? reinterpret(UInt32, values[byte÷4+1]) : nothing)
        @assert isempty(found.question.registers[1]) && isempty(found.question.divisors[1])
        after = put_known_numbers(found, [(UInt32[], UInt64[])])
        blindly = join((RandomKernels.everywhere(line, values) for line in split(before, '\n')), '\n')
        (; seed, before = approximates(before), after = approximates(after), blindly = approximates(blindly), written = before != after)
    end
    @test all(c -> c.before == c.after, counts)
    @test count(c -> c.written, counts) > 30
    @test count(c -> c.blindly < c.before, counts) > 10
end

@testset "integers that swallow the other operand" begin
    # `%r1` holds a known integer here, whatever its value is
    known = Set(["%r1"])
    use(line) = CUDACore.use_of(CUDACore.read_statement(1, line), known)
    swallowing = ("add.s32", "sub.s32", "add.s64", "mul.lo.s32", "mul.hi.u32", "mul.wide.s32", "and.b32", "or.b32", "shl.b32", "shr.u32", "shr.s32", "min.u32", "max.u32", "min.s32", "rem.u32", "div.s32", "bfe.u32", "setp.lt.u32", "setp.ge.s32", "mul24.lo.s32")
    for opcode in swallowing
        result = startswith(opcode, "setp") ? "%p1" : "%r21"
        @test use("\t$opcode \t$result, %r10, %r1;") === :nothing && use("\t$opcode \t$result, %r1, %r10;") === :nothing
    end
    @test use("\tmad.lo.s32 \t%r21, %r10, %r1, %r11;") === :nothing && use("\tmad.lo.s32 \t%r21, %r10, %r11, %r1;") === :nothing
    for opcode in ("add.rn.f32", "mul.rn.f32", "max.f32", "setp.lt.f32")
        @test use("\t$opcode \t$(startswith(opcode, "setp") ? "%p1" : "%r21"), %r10, %r1;") === :number
    end
    @test use("\tselp.b32 \t%r21, %r10, %r1, %p1;") === :number

    # A choice or a copy gets one, but not if a calculation behind it reads the result, also through another copy
    chosen = "selp.b32 \t%r21, %r10, %r2, %p1;\n"
    @test occursin("selp.b32 \t%r21, %r10, 1073741824, %p1;", first(example_with_numbers(chosen * "add.rn.f32 \t%r30, %r21, %r10;", Dict())))
    for behind in ("add.s32 \t%r30, %r21, %r10;", "mov.b32 \t%r22, %r21;\nadd.s32 \t%r30, %r22, %r10;", "selp.b32 \t%r22, %r21, %r10, %p2;\nshl.b32 \t%r30, %r22, 3;")
        @test occursin("selp.b32 \t%r21, %r10, %r2, %p1;", first(example_with_numbers(chosen * behind, Dict())))
    end
end

@testset "limits that leave one number" begin
    limited(a, b, first = "max", second = "min") = constants_for_approximates(ptx_lines("$first.f32 \t%r2, %r1, $a;\n$second.f32 \t%r3, %r2, $b;\nrcp.approx.f32 \t%r4, %r3;"))
    @test isempty(limited("0f3F800000", "0f40000000"))             # between 1 and 2
    @test limited("0f40000000", "0f3F800000") == Dict(8 => (false, [6, 7, 8]))
    @test limited("0f40000000", "0f40000000") == Dict(8 => (false, [6, 7, 8]))
    @test isempty(limited("0f40000000", "0f3F800000", "min", "max")) && !isempty(limited("0f3F800000", "0f40000000", "min", "max"))
end

@testset "bytes of machine code" begin
    # (a comment of 160,000 characters is in the file, and not in the code)
    asm(body) = ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry example(.param .u64 out)\n{\n.reg .b32 %r<9>;\n.reg .b64 %rd<2>;\nld.param.u64 %rd1, [out];\nmov.u32 %r1, %tid.x;\n$body\nst.global.u32 [%rd1], %r1;\nret;\n}\n"
    function code(text)
        path = tempname(); write(path * ".ptx", text)
        run(`$(CUDACore.CUDA_Compiler.ptxas()) --gpu-name sm_90 --output-file $path.cubin $path.ptx`)
        CUDACore.bytes_of_code(read(path * ".cubin"))
    end
    short, long = code(asm("")), code(asm(join(("mul.lo.u32 %r1, %r1, %r1;" for _ in 1:64), '\n')))
    @test short > 0 && short % 16 == 0 && long - short >= 64 * 16
    @test code(asm("") * "\n//" * "x"^160_000) == short
end

@testset "the numbers of a launch" begin
    before = argument_numbers[]
    try
        a = KeptParameters(273.16f0, 0.3f0, (1.0f0, 9.0f0), 0.1f0, 0.0f0, nothing)
        b = KeptParameters(273.16f0, 0.3f0, (9.0f0, 1.0f0), 0.1f0, 0.0f0, nothing)
        other = OtherParameters((273.16f0, 0.3f0, 1.0f0, 9.0f0, 0.1f0, 0.0f0))
        argument_numbers[] = false
        @test argument_bounds(identity, (a,)).numbers == 0
        argument_numbers[] = true
        @test argument_bounds(identity, (other, 1.0f0)).numbers == 0
        key = argument_bounds(identity, (a, 1.0f0)).numbers
        @test key != 0 && key == argument_bounds(identity, (a, 2.0f0)).numbers
        @test key != argument_bounds(identity, (b, 1.0f0)).numbers
        # each order of each number counts, also in fields of other types
        orders = [KeptParameters(x[1], x[2], (x[3], x[4]), x[5], x[6], (x[7], x[8])) for x in (circshift(Float32.(1:8), n) for n in 0:7)]
        swapped = [KeptParameters(x[1], x[2], (x[3], x[4]), x[5], x[6], (x[7], x[8])) for n in 1:7 for x in ([Float32.(1:n-1); n + 1.0f0; Float32(n); Float32.(n+2:8)],)]
        @test allunique(argument_bounds(identity, (p,)).numbers for p in [orders; swapped])
        @test numbers_by_key[key].values == reinterpret(UInt32, [273.16f0, 0.3f0, 1.0f0, 9.0f0, 0.1f0, 0.0f0])
        @test known_numbers(identity, ((; nested=(a, 3.0f0)),)) != 0
        known_numbers(identity, (a,))
        allocated(p) = @allocated known_numbers(identity, (p,))
        allocated(a)
        @test allocated(a) == 0
        # integers: each word of each of them, and none outside of such a type
        # with devices of different kinds around, no launch has known numbers
        found = CUDACore.has_other_chips()
        CUDACore.other_chips[] = true
        @test argument_bounds(identity, (a, 1.0f0)).numbers == 0
        CUDACore.other_chips[] = found
        # nor has one with an assembler that nobody has looked at
        @test CUDACore.assembler_was_looked_at(v"13.5.1") && !CUDACore.assembler_was_looked_at(v"13.6") && !CUDACore.assembler_was_looked_at(v"14.5")
        found = CUDACore.has_unknown_assembler()
        CUDACore.unknown_assembler[] = true
        @test argument_bounds(identity, (a, 1.0f0)).numbers == 0
        CUDACore.unknown_assembler[] = found
        integers(values...) = argument_bounds(identity, (KeptIntegers(values),)).numbers
        @test allunique([integers(1, 0), integers(0, 1), integers(1, 1), integers(1 << 32, 0), integers(1), integers(Int32(1), Int32(0)), integers(1, 0.0f0)])
        @test numbers_by_key[integers(-1, Int32(2), 1.0f0)].values == UInt32[0xffffffff, 0xffffffff, 2, 0x3f800000]
        @test argument_bounds(identity, (1, (2, Int32(3)))).numbers == 0
        with_integers = KeptParameters(273.16f0, 0.3f0, (1.0f0, 9.0f0), 0.1f0, 0.0f0, (KeptIntegers(7), 8))
        @test numbers_by_key[argument_bounds(identity, (with_integers,)).numbers].values == [reinterpret(UInt32, [273.16f0, 0.3f0, 1.0f0, 9.0f0, 0.1f0, 0.0f0]); 7; 0]
        # a hash with the numbers of somebody else is an error, and not a wrong result
        try
            numbers_by_key[key] = NumbersOfLaunch(key, reinterpret(UInt32, [273.16f0, 0.3f0, 9.0f0, 1.0f0, 0.1f0, 0.0f0]))
            last_numbers[] = NumbersOfLaunch(0, UInt32[])
            @test_throws "the same hash" known_numbers(identity, (a, 1.0f0))
            @test known_numbers(identity, (b, 1.0f0)) != 0
        finally
            delete!(numbers_by_key, key)
            last_numbers[] = NumbersOfLaunch(0, UInt32[])
        end
    finally
        argument_numbers[] = before
    end
end

function with_parameters!(out, x, p)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    @inbounds if i <= length(x)
        a = x[i]
        b = clamp(a, p.limits[1], p.limits[2])
        c = p.option > 0 ? exp(a) : @fastmath(a / p.divisor)
        out[i] = c + @fastmath(sqrt(b)) * exp(p.exponent * p.factor) + @fastmath(inv(p.divisor)) * b + @fastmath(p.factor / b)
    end
    return
end

function with_fractions!(out, x, kept)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    @inbounds if i <= length(x)
        a, b = x[i], x[length(x) - i + 1]
        out[i] = sum(map(f -> (f * a + (1 - f) * b) * a, kept.values))
    end
    return
end

@testset "kernels with known numbers" begin
    before = argument_numbers[]
    try
        x = CuArray(reinterpret(Float32, rand(UInt32, 1 << 16)))
        results(on, p) = (argument_numbers[] = on; out = similar(x); @cuda(threads=256, blocks=256, with_parameters!(out, x, p)); reinterpret(UInt32, Array(out)))
        same(a, b) = all(i -> a[i] == b[i] || (isnan(reinterpret(Float32, a[i])) && isnan(reinterpret(Float32, b[i]))), eachindex(a, b))
        parameters(divisor, option=0.0f0) = KeptParameters(divisor, 0.3f0, (0.7f0, 9.1f0), 0.1f0, option, nothing)
        for p in (parameters(273.16f0), parameters(67.0f0, 1.0f0), parameters(3.0f0))
            @test same(results(false, p), results(true, p))
        end
        # (and a number is really in the code: the reciprocal of 3 in place of a division)
        code(on) = (argument_numbers[] = on; out = similar(x); p = parameters(3.0f0);
                    sprint(io -> CUDA.@device_code_ptx io=io @cuda(threads=256, blocks=256, with_parameters!(out, x, p))))
        by_a_third = r"mul\.rn\.f32\s+%r\d+, %r\d+, 0f3EAAAA"
        @test occursin(by_a_third, code(true)) && !occursin(by_a_third, code(false))

        # integers that choose between two terms
        for parts in ((1, 1, 0), (0, Int32(1), 1), (1, 0, 2))
            sums(on) = (argument_numbers[] = on; out = similar(x); @cuda(threads=256, blocks=256, with_fractions!(out, x, KeptIntegers(parts))); reinterpret(UInt32, Array(out)))
            @test same(sums(false), sums(true))
        end

        # two models with other parameters, stepped in turns: each launch gets its own numbers
        models = (parameters(273.16f0), parameters(67.0f0), parameters(3.0f0, 1.0f0))
        right = map(p -> results(false, p), models)
        @test all(same(results(true, models[n]), right[n]) for _ in 1:3 for n in eachindex(models))

        # launched with other numbers than it was compiled for, a kernel loads them, and is compiled once more for that
        argument_numbers[] = true
        out = similar(x)
        kernel = @cuda launch=false with_parameters!(out, x, parameters(5.0f0))
        compiled = CUDACore.compile_stats.compile_count
        for divisor in (5.0f0, 6.0f0, 7.0f0, 8.0f0)
            kernel(out, x, parameters(divisor); threads=256, blocks=256)
            @test same(reinterpret(UInt32, Array(out)), results(false, parameters(divisor)))
            argument_numbers[] = true
        end
        @test CUDACore.compile_stats.compile_count <= compiled + 3
    finally
        argument_numbers[] = before
    end
end
