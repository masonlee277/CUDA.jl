# numbers that a kernel gets as arguments, and that never change
#
# The parameters of a physical scheme are arguments of a kernel, and it computes with them in each cell. With their values in the code,
# what depends on nothing else is computed once and for all, and the other instructions have the numbers in them.
#
# **The bits stay the same.** The PTX code that LLVM wrote changes here, not what LLVM sees: which products are fused, and how a division
# is done, was chosen without the values. Only one thing could change the bits then: `ptxas` computes `rcp.approx` or `ex2.approx` of a
# constant in another way than the device (its reciprocal is the nearest number, the device's is one off for each eighth divisor). So
#
# - an instruction whose operands are all known stays as it is, with loaded numbers. A copy of it runs on the device, once, and those
#   who use its result get the value that the device found;
# - no approximate instruction gets a constant as an operand. `x / known` turns into `x * c` with the device's reciprocal of the known
#   number, but only once the device has compared both for each of the 2^32 numbers that `x` can be.
#
# As the instructions with known operands keep reading loaded numbers, `ptxas` finds no constant for them that it wasn't given here, see
# [`constants_for_approximates`](@ref). It follows copies of a number, too, and all limits that it passes. What an assembler really does was
# looked at in its machine code, and one that nobody has looked at gets no numbers, see `ASSEMBLERS_LOOKED_AT`.

struct PTXInstruction
    line::Int
    guard::String
    opcode::String
    results::Vector{String}
    operands::Vector{String}
end

struct PTXFunction
    name::String
    lines::UnitRange{Int}
    instructions::Vector{PTXInstruction}
    # how often a register gets a value, and those that take part in something that wasn't understood
    definitions::Dict{String,Int}
    opaque::Set{String}
    # lines that weren't understood, and that go somewhere else or compute something approximately
    unclear::Vector{Int}
end

# instructions that compute a result from their operands, and do nothing else
const PURE_PTX = Set(["add", "sub", "mul", "mad", "div", "rem", "abs", "neg", "min", "max", "popc", "clz", "bfind", "brev", "bfe", "bfi", "sad", "mul24", "mad24",
                      "szext", "bmsk", "fma", "rcp", "sqrt", "rsqrt", "sin", "cos", "lg2", "ex2", "tanh", "copysign", "testp", "set", "setp", "selp", "slct",
                      "and", "or", "xor", "not", "cnot", "lop3", "shf", "shl", "shr", "prmt", "cvt", "mov"])
const WITHOUT_RESULT = Set(["st", "bra", "brx", "ret", "exit", "call", "barrier", "bar", "membar", "fence", "red", "prefetch", "trap", "pmevent", "nanosleep"])

root(opcode) = first(eachsplit(opcode, '.'))
is_pure(i::PTXInstruction) = root(i.opcode) in PURE_PTX && !occursin(".cc", i.opcode)
# (by the names of PTX: everything else is defined to the last bit)
is_approximate(opcode) = occursin(".approx", opcode) || occursin(".full", opcode)
is_register(operand) = occursin(r"^%[a-z]+\d+$", operand)
is_literal(operand) = occursin(r"^(-?\d+U?|-?0[xX][0-9a-fA-F]+U?|0[fF][0-9a-fA-F]{8}|0[dD][0-9a-fA-F]{16})$", operand)

const PTX_STATEMENT = r"^\s*(@!?%\w+\s+)?([a-z][\w.:]*)(?:\s+([^;{}]*|\{[^{}]*\}[^;{}]*))?;\s*(//.*)?$"      # (`ret;` has no operands)
const PTX_REGISTER = r"%[a-z]+\d+"

function split_operands(text)
    operands, depth, start = String[], 0, 1
    for (at, c) in pairs(text)
        c in "[{(" && (depth += 1)
        c in "]})" && (depth -= 1)
        c == ',' && depth == 0 && (push!(operands, strip(text[start:prevind(text, at)])); start = nextind(text, at))
    end
    push!(operands, strip(text[start:end]))
    return operands
end

function read_statement(line, text)
    m = match(PTX_STATEMENT, text)
    m === nothing && return nothing
    opcode, operands = String(m[2]), split_operands(something(m[3], ""))
    guard = m[1] === nothing ? "" : String(m[1])
    root(opcode) in WITHOUT_RESULT && return PTXInstruction(line, guard, opcode, String[], operands)
    results = [String(r.match) for r in eachmatch(PTX_REGISTER, first(operands))]
    return PTXInstruction(line, guard, opcode, results, operands[2:end])
end

function read_functions(lines)
    functions = PTXFunction[]
    name, first_line, depth = "", 0, 0
    for (n, line) in enumerate(lines)
        code = first(eachsplit(line, "//"))
        if first_line == 0
            m = match(r"^\s*(?:\.\w+\s+)*\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)", line)
            m === nothing || (name = String(m[1]))
            strip(code) == "{" && !isempty(name) && ((first_line, depth) = (n + 1, 1))
        else
            # (inline assembly can have braces of its own, also at the start of a line)
            depth += count('{', code) - count('}', code)
            depth <= 0 && (push!(functions, read_function(name, lines, first_line:n-1)); first_line = 0; name = "")
        end
    end
    return functions
end

function read_function(name, lines, range)
    f = PTXFunction(name, range, PTXInstruction[], Dict{String,Int}(), Set{String}(), Int[])
    for n in range
        text = lines[n]
        # (what stands behind a label or a brace on the same line is a statement, too)
        (isempty(strip(text)) || occursin(r"^\s*(//|\.reg|\.param|\.loc|\$[\w$]+:\s*(//.*)?$|[{}]\s*(//.*)?$)", text)) && !occursin(";.*;", text) && continue
        i = read_statement(n, text)
        if i === nothing
            union!(f.opaque, (m.match for m in eachmatch(PTX_REGISTER, text)))
            occursin(r"\b(bra|brx|ret|exit|trap)\b|\.approx|\.full", first(eachsplit(text, "//"))) && push!(f.unclear, n)
        else
            push!(f.instructions, i)
            for r in i.results
                f.definitions[r] = get(f.definitions, r, 0) + 1
            end
        end
    end
    return f
end

has_one_value(f::PTXFunction, r) = get(f.definitions, r, 0) == 1 && !(r in f.opaque)

# registers that hold a word of the arguments, whose value `value_of(parameter, byte)` knows
function known_loads(f::PTXFunction, value_of)
    base = Dict{String,String}()
    for i in f.instructions
        i.opcode == "mov.b64" && isempty(i.guard) && has_one_value(f, only(i.results)) && startswith(only(i.operands), f.name * "_param_") && (base[only(i.results)] = only(i.operands))
    end
    loads = Pair{String,UInt32}[]
    for i in f.instructions
        occursin(r"^ld\.param\.(v[24]\.)?[bfsu]32$", i.opcode) && isempty(i.guard) || continue
        m = match(r"^\[([%\w$]+)(?:\+(\d+))?\]$", only(i.operands))
        m === nothing && continue
        parameter = match(r"_param_(\d+)$", get(base, m[1], m[1]))
        parameter === nothing && continue
        for (n, r) in enumerate(i.results)
            value = value_of(parse(Int, parameter[1]), (m[2] === nothing ? 0 : parse(Int, m[2])) + 4 * (n - 1))
            value === nothing || !has_one_value(f, r) || push!(loads, r => value)
        end
    end
    return loads
end

# the instructions that only depend on known numbers, each behind those that it needs
function known_instructions(f::PTXFunction, loads)
    known = Set(first.(loads))
    found = PTXInstruction[]
    waiting = [i for i in f.instructions if isempty(i.guard) && is_pure(i) && length(i.results) == 1 && has_one_value(f, only(i.results)) &&
                                            all(o -> is_register(o) || is_literal(o), i.operands) && any(is_register, i.operands)]
    while true
        ready = filter(i -> all(o -> is_literal(o) || o in known, i.operands), waiting)
        isempty(ready) && return found, known
        append!(found, ready)
        union!(known, (only(i.results) for i in ready))
        filter!(i -> !(only(i.results) in known), waiting)
    end
end

# what becomes of an instruction with some known operands: `:number` puts them in, `:reciprocal` is a division by one, `:nothing` leaves it
function use_of(i::PTXInstruction, known)
    is_pure(i) && any(in(known), i.operands) && !all(o -> is_literal(o) || o in known, i.operands) || return :nothing
    if is_approximate(i.opcode)
        divides = occursin(r"^div\.(approx|full)(\.ftz)?\.f32$", i.opcode) && !(i.operands[1] in known) && !is_literal(i.operands[1])
        return divides ? :reciprocal : :nothing
    end
    # behind `x == known`, `x` is a constant, too
    occursin(r"^set.*\.(eq|ne|equ|neu)\.", i.opcode) && return :nothing
    is_integer_calculation(i) && return :nothing
    return :number
end

# No integer calculation gets a known number. It could swallow the other operand, as in `n * 0`, `n & 0` or `n << 32`, or let it cancel out
# later, as in `(n + 3) - n` or `((n & 7) + 8) >> 3`: one number is left then, and `ptxas` computes what depends on it by itself.
# (This is all that isn't about floating-point numbers, or about the way that a predicate decides. A conversion from an integer is one, too)
is_integer_calculation(i::PTXInstruction) = !(root(i.opcode) in ("selp", "slct", "mov")) && occursin(r"\.[subB](8|16|32|64)(x2)?$", i.opcode)

is_word(r) = startswith(r, r"%[rf]\d")
is_predicate(r) = startswith(r, r"%p\d")

"""
    QuestionForDevice

What the device has to compute before known numbers can be put into a kernel: `asm` holds a kernel `known_n` for each function of the
kernel, which reads `inputs[n]` and writes the values of `registers[n]`, followed by a reciprocal for each of the `divisors[n]`, and a
kernel `compare_n` for each of the ways to divide, `divisions[n]`.
"""
struct QuestionForDevice
    asm::String
    inputs::Vector{Vector{UInt32}}
    registers::Vector{Vector{String}}
    divisors::Vector{Vector{Tuple{String,String}}}
    divisions::Vector{String}
end

struct KnownNumbers
    lines::Vector{String}
    functions::Vector{PTXFunction}
    # registers that hold a number from the arguments, and all that hold a known number
    loads::Vector{Vector{Pair{String,UInt32}}}
    known::Vector{Set{String}}
    question::QuestionForDevice
end

reciprocal_of(division) = "rcp.approx" * (occursin(".ftz", division) ? ".ftz" : "") * ".f32"
product_for(division) = "mul.rn" * (occursin(".ftz", division) ? ".ftz" : "") * ".f32"

"""
    find_known_numbers(asm, entry, value_of) -> Union{Nothing,KnownNumbers}

Look for instructions of a kernel that known numbers can be put into. `value_of(parameter, byte)` is the value of 32 bits of the
arguments of `entry`, or `nothing` where it can change.
"""
function find_known_numbers(asm::String, entry::String, value_of)
    lines = String.(split(asm, '\n'))
    functions = read_functions(lines)
    main = findfirst(f -> f.name == entry, functions)
    main === nothing && return nothing
    # (nobody knows what a function does with a line in it that isn't understood)
    all(f -> isempty(f.unclear), functions) || return nothing
    known = [Set{String}() for _ in functions]
    inputs, registers, divisors, divisions, kernels = Vector{UInt32}[], Vector{String}[], Vector{Tuple{String,String}}[], String[], String[]
    loads = Dict(main => known_loads(functions[main], value_of))
    for (n, f) in enumerate(functions)
        n == main || (loads[n] = known_loads(f, passed_on(lines, functions[main], f, loads[main])))
    end
    for (n, f) in enumerate(functions)
        found, known[n] = known_instructions(f, loads[n])
        wanted, divided = String[], Tuple{String,String}[]
        for i in f.instructions
            use = use_of(i, known[n])
            use === :number && union!(wanted, filter(o -> o in known[n] && is_word(o), i.operands))
            use === :reciprocal && union!(divided, [(i.opcode, i.operands[2])])
            union!(wanted, (r.match for text in (i.guard, i.operands...) for r in eachmatch(r"%p\d+", text) if r.match in known[n]))
        end
        # the values of loaded numbers need no question
        filter!(r -> !any(l -> first(l) == r, loads[n]), wanted)
        union!(divisions, first.(divided))
        push!(inputs, last.(loads[n])); push!(registers, wanted); push!(divisors, divided)
        push!(kernels, kernel_for_known(n, lines, f, loads[n], found, wanted, divided))
    end
    all(isempty, known) && return nothing
    header = filter(l -> occursin(r"^\.(version|target|address_size)", l), lines)
    question = join([header; kernels; [kernel_that_compares(n, division) for (n, division) in enumerate(divisions)]], '\n') * '\n'
    return KnownNumbers(lines, functions, [loads[n] for n in eachindex(functions)], known, QuestionForDevice(question, inputs, registers, divisors, divisions))
end

# the arguments that the only call of a function hands on
function passed_on(lines, caller::PTXFunction, callee::PTXFunction, loads)
    nowhere(parameter, byte) = nothing
    named = Regex("(^|[^\\w\$])\\Q$(callee.name)\\E([^\\w\$]|\$)")
    calls = findall(l -> occursin(callee.name, l) && occursin(named, l) && !occursin(".func", l), lines)
    length(calls) == 1 && only(calls) in caller.lines || return nowhere
    call = only(calls)
    start = findprev(l -> occursin("// callseq", l), lines, call)
    start !== nothing && start in caller.lines || return nowhere
    values = Dict(loads)
    passed = Dict{Int,UInt32}()
    for i in caller.instructions
        start < i.line < call && i.opcode == "st.param.b32" || continue
        m = match(r"^\[param(\d+)(?:\+0)?\]$", i.operands[1])
        m === nothing || !haskey(values, i.operands[2]) || (passed[parse(Int, m[1])] = values[i.operands[2]])
    end
    return (parameter, byte) -> byte == 0 ? get(passed, parameter, nothing) : nothing
end

function kernel_for_known(n, lines, f::PTXFunction, loads, found, wanted, divided)
    io = IOBuffer()
    print(io, ".visible .entry known_$n(.param .u64 inputs, .param .u64 outputs)\n{\n")
    foreach(l -> println(io, lines[l]), filter(l -> occursin(r"^\s*\.reg\s", lines[l]), f.lines))
    print(io, ".reg .b64 %in_and_out<2>;\n.reg .b32 %word;\nld.param.u64 %in_and_out0, [inputs];\nld.param.u64 %in_and_out1, [outputs];\n")
    for (k, (r, _)) in enumerate(loads)
        println(io, "ld.global.b32 $r, [%in_and_out0+$(4 * (k - 1))];")
    end
    needed = Set([wanted; last.(divided)])
    for i in Iterators.reverse(found)
        only(i.results) in needed && union!(needed, i.operands)
    end
    foreach(i -> println(io, lines[i.line]), filter(i -> only(i.results) in needed, found))
    # (a sign that it ran)
    print(io, "ld.global.b32 %word, [%in_and_out0+$(4 * length(loads))];\nnot.b32 %word, %word;\n",
              "st.global.b32 [%in_and_out1+$(4 * (length(wanted) + 2 * length(divided)))], %word;\n")
    for (k, r) in enumerate(wanted)
        is_predicate(r) && println(io, "selp.b32 %word, 1, 0, $r;")
        println(io, "st.global.b32 [%in_and_out1+$(4 * (k - 1))], $(is_predicate(r) ? "%word" : r);")
    end
    for (k, (division, r)) in enumerate(divided)
        at = 4 * (length(wanted) + 2 * (k - 1))
        print(io, "$(reciprocal_of(division)) %word, $r;\nst.global.b32 [%in_and_out1+$at], $r;\nst.global.b32 [%in_and_out1+$(at + 4)], %word;\n")
    end
    print(io, "ret;\n}")
    return String(take!(io))
end

# For each of the 2^32 numbers `x`: is `x / b` the same as `x * c`? Adds up how often it is, and how often it isn't. In 65,536 blocks of
# 256 threads; `b` and `c` are in memory.
kernel_that_compares(n, division) = """
    .visible .entry compare_$n(.param .u64 numbers, .param .u64 counts)
    {
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [numbers];
    ld.param.u64 %rd1, [counts];
    ld.global.b32 %r0, [%rd0];
    ld.global.b32 %r1, [%rd0+4];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mad.lo.u32 %r4, %r3, 256, %r2;
    mov.b32 %r5, 0;
    mov.b32 %r6, 0;
    again:
    $division %r7, %r4, %r0;
    $(product_for(division)) %r8, %r4, %r1;
    setp.eq.b32 %p0, %r7, %r8;
    testp.notanumber.f32 %p1, %r7;
    testp.notanumber.f32 %p2, %r8;
    and.pred %p1, %p1, %p2;
    or.pred %p0, %p0, %p1;
    selp.b32 %r9, 1, 0, %p0;
    add.u32 %r5, %r5, %r9;
    add.u32 %r4, %r4, 16777216;
    add.u32 %r6, %r6, 1;
    setp.lt.u32 %p3, %r6, 256;
    @%p3 bra again;
    sub.u32 %r6, %r6, %r5;
    cvt.u64.u32 %rd2, %r5;
    cvt.u64.u32 %rd3, %r6;
    red.global.add.u64 [%rd1], %rd2;
    red.global.add.u64 [%rd1+8], %rd3;
    ret;
    }"""

"""
    put_known_numbers(found::KnownNumbers, answers) -> String

The PTX code with known numbers in it. `answers[n]` has the words that the device wrote for function `n`, and for each of its divisors
how many products differ from the quotient.
"""
function put_known_numbers(found::KnownNumbers, answers)
    # what a line turns into. Without it, the line stays as it is
    changed = Dict{Int,String}()
    foreach(n -> put_known_numbers!(changed, found, n, answers[n]...), eachindex(answers))
    # An approximate instruction can still meet a number: behind a choice between two of them, for example. Those lines stay.
    before = constants_for_approximates(found.lines)
    while true
        new = [get(changed, n, found.lines[n]) for n in eachindex(found.lines)]
        givers = Set{Int}()
        for (line, (always, through)) in constants_for_approximates(new)
            union!(givers, filter(l -> haskey(changed, l), through))
            # (it was one of several numbers, and is the only one now because of a branch)
            always > first(get(before, line, (true, through))) && union!(givers, (i.line for f in found.functions for i in f.instructions if root(i.opcode) == "bra" && haskey(changed, i.line)))
        end
        # behind `x <= known` and `x >= known`, `x` is a constant, as it is behind `x == known`. And `cos(x) > 2` is never true
        union!(givers, filter(l -> haskey(changed, l), [equalities_in_two_steps(new); comparisons_out_of_range(new)]))
        isempty(givers) && return join(new, '\n')
        foreach(l -> delete!(changed, l), givers)
    end
end

function put_known_numbers!(changed, found::KnownNumbers, n, words, differ)
    (; question, functions) = found
    f, known = functions[n], copy(found.known[n])
    answer = Dict{String,UInt32}(zip(question.registers[n], words))
    value = merge(Dict{String,UInt32}(found.loads[n]), filter(is_word ∘ first, answer))
    truth = Dict{String,Bool}(r => v == 1 for (r, v) in answer if is_predicate(r))
    reciprocals = Dict(d => words[length(question.registers[n]) + 2k] for (k, d) in enumerate(question.divisors[n]) if differ[k] == 0)
    # what follows from known comparisons: only one way for some choices, and for other comparisons
    choices = Dict{Int,String}()
    while true
        size = length(choices) + length(truth)
        for i in f.instructions
            isempty(i.guard) && length(i.results) == 1 || continue
            r = only(i.results)
            if root(i.opcode) == "selp" && haskey(truth, i.operands[3])
                chosen = choices[i.line] = i.operands[truth[i.operands[3]] ? 1 : 2]
                haskey(value, chosen) && is_word(r) && has_one_value(f, r) && (value[r] = value[chosen]; push!(known, r))
            elseif !has_one_value(f, r)
                continue
            elseif i.opcode in ("and.pred", "or.pred") && !haskey(truth, r)
                decides = i.opcode == "or.pred"
                any(o -> get(truth, o, !decides) == decides, i.operands) && (truth[r] = decides)
                all(o -> haskey(truth, o), i.operands) && (truth[r] = decides ? any(o -> truth[o], i.operands) : all(o -> truth[o], i.operands))
            elseif i.opcode == "not.pred" && haskey(truth, only(i.operands))
                truth[r] = !truth[only(i.operands)]
            end
        end
        length(choices) + length(truth) == size && break
    end
    calculated = registers_for_integers(f)
    for i in f.instructions
        use = use_of(i, known)
        # (a copy or a choice would hand the number on to it)
        hands_on = !isempty(copied_operands(i)) && any(in(calculated), i.results)
        hands_on && (use = :nothing)
        decided = root(i.opcode) == "bra" ? match(PTX_REGISTER, i.guard) : nothing
        if decided !== nothing && haskey(truth, decided.match)
            changed[i.line] = truth[decided.match] == !occursin("!", i.guard) ? "\t$(i.opcode) \t$(only(i.operands));" : ""
        elseif haskey(choices, i.line) && !(hands_on && is_literal_or_known(choices[i.line], value))
            changed[i.line] = statement(i, "mov." * last(split(i.opcode, '.')), [choices[i.line]])
        elseif i.opcode in ("and.pred", "or.pred") && count(o -> haskey(truth, o), i.operands) == 1 && !haskey(truth, only(i.results))
            changed[i.line] = statement(i, "mov.pred", filter(o -> !haskey(truth, o), i.operands))
        elseif use === :number
            type = last(split(i.opcode, '.'))
            operands = [is_word(o) && haskey(value, o) ? literal(value[o], type) : o for o in i.operands]
            operands == i.operands || (changed[i.line] = statement(i, i.opcode, operands))
        elseif use === :reciprocal && haskey(reciprocals, (i.opcode, i.operands[2]))
            changed[i.line] = statement(i, product_for(i.opcode), [i.operands[1], literal(reciprocals[(i.opcode, i.operands[2])], "f32")])
        end
    end
    return changed
end

is_literal_or_known(o, value) = is_literal(o) || haskey(value, o)

# The registers that an integer calculation reads, also through copies and choices
function registers_for_integers(f::PTXFunction)
    found = Set(o for i in f.instructions if is_integer_calculation(i) for o in i.operands if is_register(o))
    while true
        before = length(found)
        for i in f.instructions
            any(in(found), i.results) && union!(found, filter(is_register, copied_operands(i)))
        end
        length(found) == before && return found
    end
end

statement(i::PTXInstruction, opcode, operands) = "\t" * i.guard * opcode * " \t" * join([i.results; operands], ", ") * ";"
literal(value::UInt32, type) = type == "f32" ? "0f" * uppercase(string(value; base=16, pad=8)) : string(type in ("u32", "b32") ? value : reinterpret(Int32, value))

is_float(operand) = occursin(r"^0[fF][0-9a-fA-F]{8}$", operand)
float_of(literal) = reinterpret(Float32, parse(UInt32, literal[3:end]; base=16))

# Which registers' numbers can stand in each register: its own, those that it is a copy of, and both that it is chosen from. A register that
# is written in several places can have any of them. Nobody knows what a line does that wasn't understood, so all its registers have one source
function sources_of_registers(f::PTXFunction)
    sources = Dict{String,Set{String}}()
    of(r) = get!(() -> r in f.opaque ? Set((r, "?")) : Set((r,)), sources, r)
    while true
        before = sum(length, values(sources); init=0)
        for i in f.instructions, o in copied_operands(i), r in i.results
            is_register(o) && union!(of(r), of(o))
        end
        sum(length, values(sources); init=0) == before && return of
    end
end

copied_operands(i::PTXInstruction) =
    root(i.opcode) == "mov" ? i.operands : root(i.opcode) in ("selp", "slct") ? i.operands[1:2] : String[]

const COMPARISON = r"^(?:setp\.(eq|ne|lt|le|gt|ge|equ|neu|ltu|leu|gtu|geu)\..*|(min|max)(?:\..*)?\.)f32$"

# The register and the number that an instruction compares, if it does that
function compared_with_number(i::PTXInstruction)
    occursin(COMPARISON, i.opcode) || return nothing, ""
    a, b = i.operands
    return is_register(a) && is_float(b) ? (a, b) : is_register(b) && is_float(a) ? (b, a) : (nothing, "")
end

# The lines that compare a number with the same known one in both directions, or for equality and in another way
function equalities_in_two_steps(lines)
    found = Int[]
    for f in read_functions(lines)
        comparisons = Dict{Tuple{String,Float32},Vector{Pair{Char,Int}}}()
        sources = sources_of_registers(f)
        for i in f.instructions
            m = match(COMPARISON, i.opcode)
            x, number = compared_with_number(i)
            x === nothing && continue
            # (behind `x >= 2`, `min(x, 2)` is 2)
            direction = m[1] === nothing ? m[2][2] : m[1][1] in "en" ? '=' : (m[1][1] == 'l') == is_register(first(i.operands)) ? '<' : '>'
            for source in sources(x)
                push!(get!(() -> Pair{Char,Int}[], comparisons, (source, float_of(number) + 0.0f0)), direction => i.line)
            end
        end
        foreach(is -> allequal(first.(is)) || append!(found, last.(is)), values(comparisons))
    end
    return unique!(sort!(found))
end

# The lines that lead to a comparison whose answer the ranges of its two sides tell, as `cos(x) > 2` is never true, and `x < Inf` is only a question
# about NaN: the comparison, and the limits and copies that the ranges come from. For an equality no range is wide enough. One way through the code
# is enough: `ptxas` makes copies of the rounds of a loop, and knows in each of them where the numbers of the round before come from
function comparisons_out_of_range(lines)
    found = Set{Int}()
    for f in read_functions(lines)
        writers = writers_of_registers(f.instructions)
        numbers = made_of_numbers(f.instructions)
        # (what `ptxas` knows about an integer isn't followed here, and neither what it makes of numbers alone: NaN is outside of everything)
        range = ranges_of_registers(f.instructions; of_integers = (NaN32, NaN32), numbers)
        range_of(o) = is_register(o) ? get(range, o, (-Inf32, Inf32)) : is_float(o) ? (float_of(o), float_of(o)) : (-Inf32, Inf32)
        for i in f.instructions
            occursin(COMPARISON, i.opcode) || continue
            a, b = map(range_of, i.operands)
            occursin(r"^setp\.(eq|ne)", i.opcode) || !(a[1] < b[2] && b[1] < a[2]) || continue
            push!(found, i.line)
            pending = copy(i.operands)
            while !isempty(pending)
                for w in get(writers, pop!(pending), ())
                    (passes_a_range_on(w) || w.line in numbers) && !(w.line in found) || continue
                    push!(found, w.line); append!(pending, w.operands)
                end
            end
        end
    end
    return sort!(collect(found))
end

function writers_of_registers(instructions)
    writers = Dict{String,Vector{PTXInstruction}}()
    for i in instructions, r in i.results
        push!(get!(() -> PTXInstruction[], writers, r), i)
    end
    return writers
end

# The lines that calculate with nothing but written numbers, and with what is calculated from these alone, on some way through the code
function made_of_numbers(instructions)
    registers, found = Set{String}(), Set{Int}()
    is_number(o) = is_literal(o) || o in registers
    makes(i) = is_pure(i) && all(is_number, root(i.opcode) == "selp" ? i.operands[1:2] : i.operands)
    while (more = [i for i in instructions if !(i.line in found) && makes(i)]; !isempty(more))
        union!(found, (i.line for i in more))
        foreach(i -> union!(registers, i.results), more)
    end
    return found
end

is_limit(i::PTXInstruction) = root(i.opcode) in ("min", "max") && endswith(i.opcode, ".f32")
# (`cvt.sat` limits a number to 0..1, as `min` and `max` do)
clamps(i::PTXInstruction) = root(i.opcode) == "cvt" && occursin(".sat.", i.opcode) && endswith(i.opcode, ".f32.f32")
passes_a_range_on(i::PTXInstruction) = is_limit(i) || clamps(i) || changes_sign(i) || !isempty(copied_operands(i))
changes_sign(i::PTXInstruction) = i.opcode in ("neg.f32", "neg.ftz.f32", "abs.f32", "abs.ftz.f32")

# The smallest and the largest result of an instruction, if its operands can be anything
function range_of_results(i::PTXInstruction, of_integers, numbers)
    name = root(i.opcode)
    i.line in numbers && return (NaN32, NaN32)
    name == "cvt" && occursin(r"\.f\d+\.[usb]\d+$", i.opcode) && return of_integers
    endswith(i.opcode, ".f32") && occursin(".sat.", i.opcode) && return (0f0, 1f0)
    name in ("sin", "cos", "tanh") && return (-1f0, 1f0)
    name in ("ex2", "sqrt", "rsqrt") && return (0f0, Inf32)
    return (-Inf32, Inf32)
end

# The largest lower end and the smallest upper end of what each register can hold, over all places where it is written: the range on the way that
# tells most. (Limits, copies and signs keep that: `max(x, 2)` moves both ends as it moves a number.) If the lower end isn't below the upper one,
# there is a way with one number, or there are two ways that have no number in common. A choice is no such way: it can hold what either side holds
function ranges_of_registers(instructions; of_integers = (-Inf32, Inf32), numbers = ())
    anything = (-Inf32, Inf32)
    range = Dict{String,Tuple{Float32,Float32}}()
    only_one(x) = isnan(x) ? anything : (x, x)
    # (`mov.b32` can have the bits of a number as an integer. A special register or an argument can be anything)
    range_of(o) = is_register(o) ? get(range, o, nothing) : is_float(o) ? only_one(float_of(o)) :
                  (bits = tryparse(Int64, o)) === nothing ? anything : only_one(reinterpret(Float32, bits % UInt32))
    on_two_ways(a, b) = a === nothing ? b : b === nothing ? a : (max(a[1], b[1]), min(a[2], b[2]))
    either(a, b) = a === nothing ? b : b === nothing ? a : (min(a[1], b[1]), max(a[2], b[2]))
    written = Set(r for i in instructions for r in i.results)
    for i in instructions, o in i.operands      # (what nothing writes here, as an argument of a function, can be anything)
        is_register(o) && !(o in written) && (range[o] = anything)
    end
    while true
        before = copy(range)
        for i in instructions
            limits, one = is_limit(i), changes_sign(i) || clamps(i)
            ranges = map(range_of, limits || one ? i.operands : copied_operands(i))
            new = isempty(ranges) ? range_of_results(i, of_integers, numbers) : !limits && !one ? foldl(either, ranges) : any(isnothing, ranges) ? nothing :
                  clamps(i) ? clamp.(only(ranges), 0f0, 1f0) : one ? with_other_sign(root(i.opcode), only(ranges)...) :
                  (f = root(i.opcode) == "max" ? max : min; (f(ranges[1][1], ranges[2][1]), f(ranges[1][2], ranges[2][2])))
            new === nothing || foreach(r -> range[r] = on_two_ways(get(range, r, nothing), new), i.results)
        end
        isequal(range, before) && return range
    end
end

# (of several ways, the absolute value can only come out narrower than it is)
with_other_sign(name, low, high) = name == "neg" ? (-high, -low) : (max(0f0, low, -high), max(-low, high))

# The registers that limits leave one number for on some way, as `min(max(x, 2), 1)` does, also with copies, choices and more limits in between
function limited_to_one_number(instructions)
    range = ranges_of_registers(instructions)
    return Set(r for i in instructions if is_limit(i) || clamps(i) for r in i.results if haskey(range, r) && range[r][1] >= range[r][2])
end

"""
    constants_for_approximates(lines) -> Dict{Int,Tuple{Bool,Vector{Int}}}

The lines of the approximate instructions in PTX code with an operand that `ptxas` could find to be constant: whether it is constant on
all ways through the code, or only on some, and the lines of the instructions that lead there from constants.
"""
function constants_for_approximates(lines)
    found = Dict{Int,Tuple{Bool,Vector{Int}}}()
    for f in read_functions(lines)
        instructions = reachable_instructions(lines, f)
        writers = writers_of_registers(instructions)
        # on some ways: one of those that write a register only needs constants
        limited = limited_to_one_number(instructions)
        sometimes = copy(limited)
        could_be(o) = is_literal(o) || o in sometimes
        leads(i) = is_pure(i) && (root(i.opcode) == "selp" ? any(could_be, i.operands[1:2]) : all(could_be, i.operands))
        while (more = [r for (r, is) in writers if !(r in sometimes) && any(leads, is)]; !isempty(more))
            union!(sometimes, more)
        end
        # on all ways: each of them does
        always = Set(r for r in sometimes if !(r in f.opaque))
        must_be(o) = is_literal(o) || o in always
        while (fewer = [r for r in always if !all(i -> is_pure(i) && all(must_be, root(i.opcode) == "selp" ? i.operands[1:2] : i.operands), writers[r])]; !isempty(fewer))
            setdiff!(always, fewer)
        end
        for i in instructions
            is_approximate(i.opcode) && any(could_be, i.operands) || continue
            through, pending = Set{Int}(i.line), copy(i.operands)
            while !isempty(pending)
                o = pop!(pending)
                o in sometimes || continue
                for w in writers[o]
                    # (of the limits that leave one number, each can go)
                    o in limited && union!(through, lines_of_limits(o, writers))
                    leads(w) && !(w.line in through) && (push!(through, w.line); append!(pending, w.operands))
                end
            end
            found[i.line] = (any(must_be, i.operands), sort!(collect(through)))
        end
    end
    return found
end

# the lines of all limits and copies that a register's number has passed
function lines_of_limits(register, writers)
    found, pending = Set{Int}(), [register]
    while !isempty(pending)
        for w in get(writers, pop!(pending), ())
            passes_a_range_on(w) && !(w.line in found) || continue
            push!(found, w.line); append!(pending, w.operands)
        end
    end
    return found
end

# the instructions that some way through the code leads to
function reachable_instructions(lines, f::PTXFunction)
    at = Dict{String,Int}(m[1] => n for n in f.lines for m in (match(r"^\s*(\$[\w$]+):", lines[n]),) if m !== nothing)
    by_line = Dict(i.line => i for i in f.instructions)
    any(i -> root(i.opcode) == "brx", f.instructions) && return f.instructions
    seen, pending = Set{Int}(), [first(f.lines)]
    while !isempty(pending)
        n = pop!(pending)
        while n in f.lines && !(n in seen)
            push!(seen, n)
            i = get(by_line, n, nothing)
            if i !== nothing && root(i.opcode) == "bra"
                push!(pending, at[only(i.operands)])
                isempty(i.guard) && break
            elseif i !== nothing && root(i.opcode) in ("ret", "exit") && isempty(i.guard)
                break
            end
            n += 1
        end
    end
    return filter(i -> i.line in seen, f.instructions)
end

## the numbers of a launch

"""
    CUDACore.constant_numbers(::Type{T}) -> Bool

Whether the `Float32` numbers in a converted argument of type `T`, and in all that it is made of, stay the same from launch to launch,
as the parameters of a physical scheme do. A kernel is compiled for these values then. Launched with others, it is compiled once more,
and then it loads them.

Extend this for a type that brings many such numbers to a kernel that computes a lot with them. Not for a number that changes while a
program runs, as a time step can: that would cost a second compilation, and nothing would be gained.
"""
constant_numbers(T) = false

"""
    CUDACore.constant_integers(::Type{T}) -> Bool

The same for the integers as well as the `Float32` numbers in `T`. Only for a type that holds nothing else: with a known size of an array
or a known end of a loop, `ptxas` writes loops out in another way.
"""
constant_integers(T) = false

# which numbers in something of type `T` are known, if `known` are those of what it is in: 0 for none, 1 for `Float32`, 2 for integers, too
known_in(T, known) = constant_integers(T) ? 2 : max(known, constant_numbers(T) ? 1 : 0)

const KnownInteger = Union{Int32,UInt32,Int64,UInt64}
words(x::Float32) = (reinterpret(UInt32, x),)
words(x::Union{Int32,UInt32}) = (x % UInt32,)
words(x::Union{Int64,UInt64}) = (x % UInt32, (x >>> 32) % UInt32)

# whether to compile kernels for them. (Not an uppercase name as other switches have, which are a part of the key of each kernel on
# disk: the numbers are part of it already.)
const argument_numbers = Ref(false)
compiles_for_numbers() = argument_numbers[]

# The versions of `ptxas` whose machine code was looked at: what do they do with approximate instructions, and with limits and comparisons
# that leave one number? Run the test "what the assembler does with constants" (test/core/known_numbers.jl) with a new version, and only add it
# here if that passes. Until then, no kernel is compiled for its numbers with it
const ASSEMBLERS_LOOKED_AT = [v"13.5"]
assembler_was_looked_at(version=compiler_version()) = any(v -> (v.major, v.minor) == (version.major, version.minor), ASSEMBLERS_LOOKED_AT)

# Whether a launch can have known numbers here. With devices of different kinds it can't: a session has one kernel for all of them, and what
# one computes doesn't have to be what another one does. (Asked at the launch, and not when compiling: the kernel could come from the disk)
const other_chips = Ref{Union{Nothing,Bool}}(nothing)
@inline has_other_chips() = (found = other_chips[]; found === nothing ? look_for_other_chips() : found)
const unknown_assembler = Ref{Union{Nothing,Bool}}(nothing)
@inline has_unknown_assembler() = (found = unknown_assembler[]; found === nothing ? look_at_assembler() : found)
@noinline function look_at_assembler()
    known = assembler_was_looked_at()
    known || @warn "Kernels aren't compiled for the numbers in their arguments: nobody has looked yet at what ptxas $(compiler_version()) does with constants. See `CUDACore.ASSEMBLERS_LOOKED_AT`" maxlog=1
    return unknown_assembler[] = !known
end
@noinline look_for_other_chips() = other_chips[] = functional() && !allequal(name(device) for device in devices())

has_fields(::Type{T}) where {T} = isbitstype(T) && !(T <: Core.LLVMPtr) && !(T <: Ptr) && fieldcount(T) > 0

# A hash of the numbers in the arguments, or 0 if there are none
@inline number_key(x::T) where {T} =
    constant_integers(T) ? key_of_all(x) : constant_numbers(T) ? key_of_numbers(x) : has_fields(T) ? _combine_fields(number_key, x) : UInt64(0)
@inline key_of_numbers(x::Float32) = UInt64(reinterpret(UInt32, x)) + 1
@inline key_of_numbers(x::T) where {T} = constant_integers(T) ? key_of_all(x) : has_fields(T) ? _combine_fields(key_of_numbers, x) : UInt64(0)
@inline key_of_all(x::Union{Float32,KnownInteger}) = foldl(add_key, words(x); init=UInt64(1))
@inline key_of_all(x::T) where {T} = has_fields(T) ? _combine_fields(key_of_all, x) : UInt64(0)
# (not the same for `b` and `a`: parameters that change places are others)
@inline add_key(a, b) = (h = (bitrotate(UInt64(a), 5) ⊻ UInt64(b)) * 0x9e3779b97f4a7c15; h ⊻ (h >> 32))

# The numbers that belong to such a hash, in the order of `number_leaves!`
mutable struct NumbersOfLaunch
    const key::UInt64
    const values::Vector{UInt32}
end
const numbers_by_key = Dict{UInt64,NumbersOfLaunch}()
const numbers_lock = ReentrantLock()
const last_numbers = Ref(NumbersOfLaunch(0, UInt32[]))

@inline function known_numbers(f, args)
    compiles_for_numbers() && !has_other_chips() && !has_unknown_assembler() || return UInt64(0)
    key = add_key(number_key(f), _combine_fields(number_key, args))
    key === UInt64(0) && return key
    numbers = last_numbers[]
    numbers.key === key || (numbers = remember_numbers(key, f, args))
    # (two sets of numbers with one hash are next to impossible, but nobody would notice that a kernel has the wrong ones)
    position_behind(numbers.values, 1, (f, args), 0) === length(numbers.values) + 1 || throw_same_hash()
    return key
end

@noinline throw_same_hash() = error("Two launches have other numbers and the same hash of them. Switch off kernels with known numbers: AEOLUS_INFRA_DISABLE=F181")

@noinline function remember_numbers(key, f, args)
    numbers = Base.@lock numbers_lock get!(numbers_by_key, key) do
        values = UInt32[]
        foreach(x -> collect_numbers!(values, x, 0), (f, args...))
        NumbersOfLaunch(key, values)
    end
    last_numbers[] = numbers
    return numbers
end

values_of(bounds::ArgumentBounds) =
    (numbers = Base.@lock numbers_lock get(numbers_by_key, bounds.numbers, nothing); numbers === nothing ? nothing : numbers.values)

# Do the numbers of `x` stand in `values` from position `n` on? The position behind them, or 0
@inline position_behind(values, n, x::Float32, known) = known < 1 ? n : behind_words(values, n, words(x))
@inline position_behind(values, n, x::KnownInteger, known) = known < 2 ? n : behind_words(values, n, words(x))
@inline behind_words(values, n, words) =
    0 < n && n + length(words) - 1 <= length(values) && all(i -> @inbounds(values[n+i-1]) === words[i], eachindex(words)) ? n + length(words) : 0
@inline @generated function position_behind(values, n, x::T, known) where {T}
    has_fields(T) || return :n
    steps = [:(n = position_behind(values, n, getfield(x, $i), known)) for i in 1:fieldcount(T)]
    return :(known = known_in(T, known); $(steps...); n)
end

function collect_numbers!(values, @nospecialize(x), known)
    T = typeof(x)
    known = known_in(T, known)
    if T === Float32 || T <: KnownInteger
        known >= (T === Float32 ? 1 : 2) && append!(values, words(x))
    elseif has_fields(T)
        foreach(i -> collect_numbers!(values, getfield(x, i), known), 1:fieldcount(T))
    end
end

function number_leaves!(leaves, @nospecialize(T), arg, offset, known, world)
    known = Base.invoke_in_world(world, known_in, T, known)::Int
    if T === Float32 || T <: KnownInteger
        known >= (T === Float32 ? 1 : 2) && append!(leaves, ((arg, offset + byte) for byte in 0:4:sizeof(T)-1))
    elseif has_fields(T)
        foreach(i -> number_leaves!(leaves, fieldtype(T, i), arg, offset + Int(fieldoffset(T, i)), known, world), 1:fieldcount(T))
    end
    return leaves
end

# The known words of the parameters that a kernel has in PTX: by the number of the parameter, from 0, and the byte in it
function known_words(@nospecialize(job::CompilerJob), entry::LLVM.Function, param_spill)
    words = Dict{Tuple{Int,Int},UInt32}()
    job isa CUDAKernelJob || return words
    key = job.config.params.argument_bounds.numbers
    key === UInt64(0) && return words
    leaves = Tuple{Int,Int}[]
    for (arg, T) in enumerate(job.source.specTypes.parameters)
        number_leaves!(leaves, T, arg, 0, 0, job.world)
    end
    values = values_of(job.config.params.argument_bounds)::Vector{UInt32}
    length(leaves) == length(values) || error("The numbers of a launch don't belong to the arguments of its kernel")
    args = GPUCompiler.classify_arguments(job, entry.function_type; post_optimization=true)
    # (the kernel state is the first one)
    parameter(arg) = args[arg + 1].idx
    in_memory = param_spill === nothing ? () : [param.position for param in param_spill.spilled]
    for ((arg, byte), value) in zip(leaves, values)
        n = parameter(arg)
        n === nothing || n in in_memory || (words[(n - 1, byte)] = value)
    end
    return words
end


## asking the device

const Answers = Vector{Tuple{Vector{UInt32},Vector{UInt64}}}

"""
    ask_device(image, question::QuestionForDevice) -> Union{Nothing,Answers}

Let the device compute with numbers that a kernel gets, see [`QuestionForDevice`](@ref). `nothing` if there is no device that computes.
`image` is the machine code of the question.
"""
function ask_device(image::Vector{UInt8}, question::QuestionForDevice)
    functional() || return nothing
    # in a task of its own, which has a stream of its own: launches on the other one can be recorded for later
    return fetch(@async run_question(image, question))::Union{Nothing,Answers}
end

const NUMBERS_FOR_SIGN = 0x35a1c0de

function run_question(image, question::QuestionForDevice)
    mod = CuModule(image)
    answers = Answers()
    for n in eachindex(question.inputs)
        results = length(question.registers[n]) + 2 * length(question.divisors[n])
        inputs, outputs = CuArray([question.inputs[n]; NUMBERS_FOR_SIGN]), CUDACore.fill!(CuArray{UInt32}(undef, results + 1), 0)
        cudacall(CuFunction(mod, "known_$n"), Tuple{CuPtr{UInt32},CuPtr{UInt32}}, inputs, outputs)
        words = Array(outputs)
        words[end] == ~NUMBERS_FOR_SIGN || return nothing
        differ = map(enumerate(question.divisors[n])) do (d, (division, _))
            counts = CuArray(zeros(UInt64, 2))
            numbers = pointer(outputs) + 4 * (length(question.registers[n]) + 2 * (d - 1))
            compare = CuFunction(mod, "compare_$(findfirst(==(division), question.divisions))")
            GC.@preserve outputs cudacall(compare, Tuple{CuPtr{UInt32},CuPtr{UInt64}}, numbers, counts; threads=256, blocks=65536)
            same, other = Array(counts)
            same + other == UInt64(1) << 32 || error("$(same + other) of 2^32 quotients were compared")
            other
        end
        push!(answers, (words[1:end-1], differ))
    end
    return answers
end


## which code to take

# The machine code in what `ptxas` writes, an ELF file. (The file also has the PTX code in it, which gets shorter with numbers, too)
function bytes_of_code(image::Vector{UInt8})
    word(T, at) = ltoh(only(reinterpret(T, image[at+1:at+sizeof(T)])))
    image[1:4] == b"\x7fELF" && image[5] == 2 || error("`ptxas` didn't write an ELF file of 64 bits")
    headers, size, count, names = word(UInt64, 0x28), word(UInt16, 0x3a), word(UInt16, 0x3c), word(UInt16, 0x3e)
    header(n) = Int(headers) + n * Int(size)
    name_at = Int(word(UInt64, header(names) + 0x18))
    is_code(n) = (at = name_at + Int(word(UInt32, header(n))); image[at+1:at+6] == b".text.")
    return sum((Int(word(UInt64, header(n) + 0x20)) for n in 0:Int(count)-1 if is_code(n)); init=0)
end

# What `ptxas` says about its code: how many groups of 32 threads fit into a processor, the bytes that a thread has to spill, and how many
# instructions there are
function resources(@nospecialize(job::CompilerJob), asm::String)
    file, log = run_ptxas(job, asm, String[])
    registers = maximum(parse(Int, m[1]) for m in eachmatch(r"(\d+) registers", log); init=0)
    spilled = maximum(parse(Int, m[1]) for m in eachmatch(r"(\d+) bytes spill (?:stores|loads)", log); init=0)
    instructions = bytes_of_code(read(file)) ÷ 16
    rm(file)
    return (; warps=4 * min(16, 512 ÷ max(8, 8 * cld(registers, 8))), registers, spilled, instructions)
end

# A number that goes to memory and back takes about as long as this many instructions
const INSTRUCTIONS_FOR_A_SPILL = 45

is_worse(new, old) = new.warps < old.warps || new.instructions > old.instructions ||
                     (new.spilled - old.spilled) ÷ 4 * INSTRUCTIONS_FOR_A_SPILL > old.instructions - new.instructions

# Whether `ptxas` may still fuse a product with a sum: with a number in one of them it could choose otherwise
rounds_as_it_likes(asm) = occursin(r"(?<![\w.$%])(?:add|sub|mul|mad)(?:\.(?:ftz|sat))*\.f(?:32|64)\s", asm)

"""
    with_known_numbers(job, ptx) -> (asm, final)

The PTX code of a kernel with the numbers in it that never change, or its own code if that is better. Not `final` if the device has to
be asked first and there is none: then it is the kernel's own code, too.
"""
function with_known_numbers(@nospecialize(job::CompilerJob), asm::String, entry::String, words)
    isempty(words) && return asm, true
    rounds_as_it_likes(asm) && return asm, true
    found = find_known_numbers(asm, entry, (parameter, byte) -> get(words, (parameter, byte), nothing))
    found === nothing && return asm, true
    file, _ = run_ptxas(job, found.question.asm, String[])
    image = read(file)
    rm(file)
    cache = active_kernel_cache()
    answers = cache === nothing || !haskey(cache, :ask) ? ask_device(image, found.question) : cache.ask(job, image, found.question)
    if answers === nothing
        @warn "Kernels load numbers that never change: no device has computed with them yet. They aren't kept on disk" maxlog=1
        return asm, false
    end
    new = put_known_numbers(found, answers)
    old_code, new_code = resources(job, asm), resources(job, new)
    worse = is_worse(new_code, old_code)
    @debug "Known numbers in $(job.source.def.name): $(worse ? "not used" : "used")" loads=old_code constants=new_code divisors=sum(length, found.question.divisors) kept=sum(a -> count(!=(0), a[2]), answers)
    return worse ? asm : new, true
end

# Whoever looks at the PTX code of a kernel sees what runs
function GPUCompiler.code_native(io::IO, @nospecialize(job::CUDAKernelJob); raw::Bool=false, dump_module::Bool=false)
    job.config.params.argument_bounds.numbers === UInt64(0) &&
        return invoke(GPUCompiler.code_native, Tuple{IO,CompilerJob}, io, job; raw, dump_module)
    ptx = emit_ptx(job)
    asm, _ = with_known_numbers(job, ptx.asm, ptx.entry, ptx.known_words)
    return GPUCompiler.highlight(io, asm, GPUCompiler.source_code(job.config.target))
end
