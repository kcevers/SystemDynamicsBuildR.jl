# Tests for src/run.jl: the engine that runs the models sdbuildR sends from R, and
# the results file R reads.

using Test
using Random
using SystemDynamicsBuildR
const SD = SystemDynamicsBuildR

include("common.jl")

const STATS = collect(SD.STATISTICS)

decay(path; values = [0.5, 100.0], keep = [1, 2], method = "Euler()", save_kind = "all",
      save_value = nothing, seed = nothing, setup = DECAY_SETUP, nstock = 1) =
    SD.run_simulation(path, DECAY_MODEL, setup, values, nstock, keep, DECAY_NAMES, method,
        0.0, 1.0, 0.1, save_kind, save_value, seed)

noise(path; seed = 1.0) =
    SD.run_simulation(path, NOISE_MODEL, NOISE_SETUP, nothing, 1, 1, nothing, "Euler()",
        0.0, 1.0, 0.1, "all", nothing, seed)

blowup(path, method, stop) =
    SD.run_simulation(path, BLOWUP_MODEL, BLOWUP_SETUP, nothing, 1, nothing, nothing, method,
        0.0, stop, 0.1, "all", nothing, nothing)

ensemble(path; model = DECAY_MODEL, setup = DECAY_SETUP, values = [0.5, 100.0, 0.2, 50.0],
         keep = [1, 2], names = DECAY_NAMES, method = "Euler()", stop = 1.0, seed = 1.0,
         save_sims = true, stats = STATS, quantiles = [0.025, 0.975]) =
    SD.run_ensemble(path, model, setup, values, 2, 3, 1, keep, names, method, 0.0, stop, 0.1,
        "all", nothing, seed, save_sims, stats, quantiles)

# The results of a run as a matrix: save times x columns
results(path, nt) = (x = read_blocks(path)[6]; reshape(x, nt, length(x) ÷ nt))

@testset "run.jl" begin
    path = tempname()
    path2 = tempname()

    @testset "save times" begin
        st = [0.0, 0.1, 0.2, 0.8]
        @test SD.save_slot(st, 0.1) == 2
        @test SD.save_slot(st, 0.7999999999999999) == 4   # where a step can end
        @test SD.save_slot(st, 0.15) == 0
        @test SD.save_slot(st, 1.0) == 0
        @test SD.save_slot(Float64[], 0.0) == 0

        @test SD.save_times("all", Float64[], 0.0, 1.0, 0.25) == [0.0, 0.25, 0.5, 0.75, 1.0]
        @test SD.save_times("by", [0.5], 0.0, 1.0, 0.1) == [0.0, 0.5, 1.0]
        @test SD.save_times("times", [0.7, 0.2, 0.2], 0.0, 1.0, 0.1) == [0.2, 0.7]
        @test SD.save_times("length", [3.0], 0.0, 1.0, 0.1) == [0.0, 0.5, 1.0]
        @test SD.save_times("length", [1.0], 0.0, 1.0, 0.1) == [1.0]
        @test_throws ArgumentError SD.save_times("every", Float64[], 0.0, 1.0, 0.1)

        @test SD.run_settings(" RK4 ( ) ", 0.0, 1.0, 0.1, "all", Float64[]).method == "RK4()"
        @test_throws ArgumentError SD.run_settings("Rosenbrock23()", 0.0, 1.0, 0.1, "all", Float64[])
    end

    @testset "arguments as R passes them" begin
        # A vector of length 1 comes as a number, NULL as nothing
        @test SD.floats(nothing) == Float64[]
        @test SD.floats(2) == [2.0]
        @test SD.floats([1, 2]) == [1.0, 2.0]
        @test SD.floats([1.0 2.0; 3.0 4.0]) == [1.0, 3.0, 2.0, 4.0]
        @test SD.ints(nothing) == Int[]
        @test SD.ints(2.0) == [2]
        @test SD.ints([1.0, 3.0]) == [1, 3]
        @test SD.strings(nothing) == String[]
        @test SD.strings("a") == ["a"]
        @test SD.strings(["a", "b"]) == ["a", "b"]
        @test SD.symbols("a") == [:a]
        @test SD.seed_value(nothing) === nothing
        @test SD.seed_value(3.0) === 3
    end

    @testset "statistics as R's" begin
        # R 4.6.0: mean, median, sd, min, max, the number of NA, and
        # quantile(type = 7) of c(3, 1, 4, 1, 5, 9, 2, 6); NaN is left out, as with
        # na.rm = TRUE
        X = [3.0 1 4 1 5 9 2 6 NaN]
        S = SD.summarise(X, STATS, [0.025, 0.5, 0.975])
        @test S[1, :] ≈ [3.875, 3.5, 2.7483761439387129, 1, 9, 1, 1, 3.5, 8.4750000000000014]
        # One value: no sd; no values: only the number missing
        S = SD.summarise([7.0 NaN; NaN NaN], ["sd", "mean", "missing_count"], [0.025, 0.975])
        @test isequal(S, [NaN 7.0 1.0 7.0 7.0; NaN NaN 2.0 NaN NaN])
        @test_throws ArgumentError SD.summarise(X, ["mode"], Float64[])
    end

    @testset "results file" begin
        io = IOBuffer()
        SD.write_block(io, [1, 2])
        SD.write_block(io, Bool[])
        SD.write_block(io, [1.5 2.5])
        @test reinterpret(Float64, take!(io)) == [2.0, 1.0, 2.0, 0.0, 2.0, 1.5, 2.5]
    end

    @testset "simulate: the blocks R reads" begin
        @test decay(path) == String[]
        save_t, lens, cvals, u0, numeric, out = read_blocks(path)
        @test save_t == collect(0:0.1:1)
        @test lens == [1, 3, 0]          # a number, a vector, a lookup
        @test cvals == [0.5, 1, 2, 3]
        @test u0 == [100.0]
        @test numeric == [1.0, 1.0]
        X = reshape(out, 11, 3)
        @test X[:, 1] ≈ 100 .* 0.95 .^ (0:10) rtol = 1e-12     # the steps of Euler
        # The auxiliaries and flows at the saved states
        @test X[:, 2] == 0.5 .* X[:, 1]
        @test X[:, 3] == 2 .* X[:, 1]
    end

    @testset "every solver; the variables at the saved states" begin
        exact = 100 .* exp.(-0.5 .* (0:0.1:1))
        for method in keys(SD.SOLVERS)
            @test decay(path; method = method) == String[]
            X = results(path, 11)
            @test X[:, 1] ≈ exact rtol = (method == "Euler()" ? 0.02 : 1e-3)
            # Not the values at a state the solver predicted within a step
            @test X[:, 2] == 0.5 .* X[:, 1]
            @test X[:, 3] == 2 .* X[:, 1]
        end
        decay(path; method = "RK4()")
        @test results(path, 11)[:, 1] ≈ exact rtol = 1e-7
        decay(path; method = "Tsit5()")
        @test results(path, 11)[:, 1] ≈ exact rtol = 1e-5
    end

    @testset "save schedules" begin
        decay(path; save_kind = "by", save_value = 0.5)
        @test read_blocks(path)[1] == [0.0, 0.5, 1.0]
        @test results(path, 3)[:, 1] ≈ 100 .* 0.95 .^ [0, 5, 10] rtol = 1e-12
        # Between the steps of the solver: the stocks interpolated, the auxiliaries
        # and flows computed at the interpolated state
        decay(path; save_kind = "times", save_value = [0.25, 0.7])
        @test read_blocks(path)[1] == [0.25, 0.7]
        X = results(path, 2)
        @test 100 * 0.95^3 < X[1, 1] < 100 * 0.95^2
        @test X[:, 2] == 0.5 .* X[:, 1]
        decay(path; save_kind = "length", save_value = 1)
        @test read_blocks(path)[1] == [1.0]
    end

    @testset "stocks only, or some variables" begin
        decay(path; keep = nothing)
        b = read_blocks(path)
        @test b[5] == Float64[]
        @test length(b[6]) == 11
        decay(path; keep = 2)
        @test read_blocks(path)[5] == [1.0]
        X = results(path, 11)
        @test size(X, 2) == 2
        @test X[:, 2] == 2 .* X[:, 1]
    end

    @testset "other values need no new code" begin
        empty!(SD.MODELS)
        decay(path)
        m = SD.MODELS[DECAY_MODEL]
        @test length(SD.MODELS) == 1
        @test length(m.setups) == 1
        decay(path; values = [0.1, 50.0])
        @test length(SD.MODELS) == 1
        @test length(m.setups) == 1
        @test results(path, 11)[:, 1] ≈ 50 .* 0.99 .^ (0:10) rtol = 1e-12
        # Another setup (e.g. when a constant is no longer a number) is kept as well
        decay(path; setup = replace(DECAY_SETUP, "[1.0, 2.0, 3.0]" => "[1.0, 2.0]"))
        @test length(m.setups) == 2
        @test read_blocks(path)[2] == [1, 2, 0]
        # Each model in a module of its own
        @test parentmodule(m.ode) === m.mod
        @test m.mod !== SD
    end

    @testset "random numbers" begin
        noise(path)
        a = read(path)
        noise(path)
        @test read(path) == a                  # the same seed, the same results
        noise(path; seed = 2.0)
        @test read(path) != a
        noise(path; seed = nothing)
        b = read(path)
        noise(path; seed = nothing)
        @test read(path) != b                  # without a seed, the session's numbers
        # The value saved at a time is the one the step from that time used
        noise(path)
        X = results(path, 11)
        @test diff(X[:, 1]) ≈ 0.1 .* X[1:10, 2] rtol = 1e-12
        # A seed leaves the session's random numbers as they were
        Random.seed!(5)
        x = rand()
        Random.seed!(5)
        noise(path)
        @test rand() == x
    end

    @testset "a run that stops early" begin
        w = blowup(path, "Tsit5()", 2.0)
        @test length(w) == 1
        @test startswith(w[1], "The solver stopped early, after t = ")
        X = read_blocks(path)[6]
        @test X[1:9] ≈ 1 ./ (1 .- (0:0.1:0.8)) rtol = 1e-4
        @test all(isnan, X[12:end])            # NaN after it stopped
        # Fixed steps go on, as in R
        @test blowup(path, "Euler()", 3.0) == String[]
        X = read_blocks(path)[6]
        @test length(X) == 31
        @test X[end] == Inf
    end

    @testset "a variable that is not a number" begin
        model = replace(DECAY_MODEL, "(outflow, doubled)" => "(outflow, \"text\")")
        SD.run_simulation(path, model, DECAY_SETUP, [0.5, 100.0], 1, [1, 2], DECAY_NAMES,
            "Euler()", 0.0, 1.0, 0.1, "all", nothing, nothing)
        @test read_blocks(path)[5] == [1.0, 0.0]
        X = results(path, 11)
        @test X[:, 2] == 0.5 .* X[:, 1]
        @test all(isnan, X[:, 3])
    end

    @testset "initial values as R sends them" begin
        setup(init) = "(t, dt, times, sdbuildR_values) -> (NamedTuple(), $(init))"
        sim(init) = SD.run_simulation(path, NOISE_MODEL, setup(init), nothing, 1, nothing,
            nothing, "Euler()", 0.0, 1.0, 0.1, "all", nothing, 1.0)
        sim("(; S = 2.0)")
        @test read_blocks(path)[4] == [2.0]
        sim("(; S = [3.0])")                     # one number in a vector, as R's c(3)
        @test read_blocks(path)[4] == [3.0]
        @test_throws "the initial value of S is not a number" sim("(; S = [1.0, 2.0])")
    end

    @testset "errors" begin
        @test_throws "unknown solver Rosenbrock23()" decay(path; method = "Rosenbrock23()")
        @test_throws "1 initial values for 2 stocks" decay(path; nstock = 2)
        bad = "function sdbuildR_ode!(dSdt"
        @test_throws LoadError SD.run_simulation(path, bad, NOISE_SETUP, nothing, 1, nothing,
            nothing, "Euler()", 0.0, 1.0, 0.1, "all", nothing, nothing)
        @test !haskey(SD.MODELS, bad)          # a model that failed is not kept
        # R gets the message, without a stacktrace that names the model's function
        fails = replace(DECAY_MODEL, "(outflow, doubled)" => "error(\"too low\")")
        printed = try
            SD.run_simulation(path, fails, DECAY_SETUP, [0.5, 100.0], 1, [1, 2], DECAY_NAMES,
                "Euler()", 0.0, 1.0, 0.1, "all", nothing, nothing)
        catch e
            sprint(showerror, e, catch_backtrace())
        end
        @test startswith(printed, "too low")
        @test occursin("run_simulation", printed)
        @test !occursin("sdbuildR_ode!", printed)
    end

    @testset "ensemble: the blocks R reads" begin
        @test ensemble(path) == String[]
        b = read_blocks(path)
        @test length(b) == 14
        @test b[1] == collect(0:0.1:1)
        @test b[2] == [1, 3, 0]
        @test b[3] == [1.0, 1.0]
        for (c, values) in enumerate(([0.5, 100.0], [0.2, 50.0]))
            stats = reshape(b[2 + 2c], 33, 8)
            runs = reshape(b[3 + 2c], 11, 3, 3)
            decay(path2; values = values)
            X = results(path2, 11)
            @test all(i -> runs[:, :, i] == X, 1:3)
            @test stats == SD.summarise(reshape(runs, 33, 3), STATS, [0.025, 0.975])
            @test stats[:, 1] ≈ vec(X)          # the mean of equal runs
            @test all(iszero, stats[:, 6])      # none missing
        end
        consts = reshape(b[8], 4, 6)
        inits = reshape(b[9], 1, 6)
        @test consts == [0.5 0.5 0.5 0.2 0.2 0.2; 1 1 1 1 1 1; 2 2 2 2 2 2; 3 3 3 3 3 3]
        @test inits == [100.0 100 100 50 50 50]
        @test reshape(b[10], 4, 8) == SD.summarise(consts[:, 1:3], STATS, [0.025, 0.975])
        @test reshape(b[13], 1, 8) == SD.summarise(inits[:, 4:6], STATS, [0.025, 0.975])
        @test b[14] == Float64[]                # no run failed

        # Without the runs, one statistic, no quantiles (as R passes them)
        ensemble(path; save_sims = false, stats = "mean", quantiles = nothing)
        b = read_blocks(path)
        @test length(b) == 12
        @test length(b[4]) == 33
    end

    @testset "ensemble: run r has the random numbers of seed + r - 1" begin
        ensemble(path; model = NOISE_MODEL, setup = NOISE_SETUP, values = nothing, keep = 1,
            names = nothing, seed = 10.0)
        b = read_blocks(path)
        runs = (reshape(b[5], 11, 2, 3), reshape(b[7], 11, 2, 3))
        for c in 1:2, i in 1:3
            noise(path2; seed = 10.0 + (c - 1) * 3 + i - 1)
            @test runs[c][:, :, i] == results(path2, 11)
        end
    end

    @testset "ensemble: the results do not depend on the number of threads" begin
        run_noise_ensemble(path)
        nthreads = Threads.nthreads() == 1 ? 3 : 1
        code = "using SystemDynamicsBuildR; include($(repr(joinpath(@__DIR__, "common.jl")))); " *
               "run_noise_ensemble($(repr(path2)))"
        cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$(nthreads)
               --project=$(Base.active_project()) -e $(code)`
        @test success(pipeline(cmd; stderr = stderr))
        @test read(path2) == read(path)
    end

    @testset "ensemble: failed runs, runs that stop early" begin
        # The rate is the first value; runs with a negative rate fail
        setup = replace(DECAY_SETUP, "k = sdbuildR_values[1]" =>
            "k = sdbuildR_values[1]\n    k < 0 && error(\"negative rate\")")
        fails(values) = ensemble(path; setup = setup, values = values)

        # The failed runs are NaN, and left out of the statistics
        w = fails([0.5, 100.0, -0.5, 100.0])
        @test w == ["3/6 simulations failed.\nFirst error (simulation 1 of condition 2): negative rate"]
        b = read_blocks(path)
        @test b[14] == [4.0, 5.0, 6.0]
        @test all(isnan, b[7])                  # the runs of condition 2
        @test all(isnan, reshape(b[6], 33, 8)[:, 1])
        @test all(iszero, reshape(b[6], 33, 8)[:, 6])  # none missing: no runs
        @test all(isnan, reshape(b[8], 4, 6)[:, 4:6])

        # Runs before the first that succeeds
        w = fails([-0.5, 100.0, 0.5, 100.0])
        @test w == ["3/6 simulations failed.\nFirst error (simulation 1 of condition 1): negative rate"]
        b = read_blocks(path)
        @test b[14] == [1.0, 2.0, 3.0]
        @test all(isnan, b[5])
        decay(path2)
        @test reshape(b[7], 11, 3, 3)[:, :, 1] == results(path2, 11)

        @test_throws "All 6 simulations failed. First error: negative rate" fails([-0.5, 100.0, -0.5, 100.0])

        w = ensemble(path; model = BLOWUP_MODEL, setup = BLOWUP_SETUP, values = nothing,
            keep = nothing, names = nothing, method = "Tsit5()", stop = 2.0)
        @test length(w) == 1
        @test startswith(w[1], "The solver stopped early in 6/6 simulations.\nFirst (simulation 1 of condition 1): after t = ")
        @test SD.which_sim(4, 3, 1) == "simulation 1"
        @test SD.which_sim(6, 3, 2) == "simulation 3 of condition 2"
    end

    rm(path; force = true)
    rm(path2; force = true)
end
