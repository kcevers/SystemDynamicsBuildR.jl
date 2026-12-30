# Tests for the PrecompileTools workload in src/precompile.jl.
#
# @compile_workload only runs while the package is being precompiled, so its body is
# unreachable from here. The body therefore lives in SystemDynamicsBuildR._pc_workload(),
# which these tests call directly.
#
# This is not only about coverage. A workload that has drifted out of step with the
# engine does not fail loudly - it just stops precompiling the paths it was meant to
# cover, and the per-session JIT cost quietly comes back. Calling it here turns that
# into a test failure.

using Test
using SystemDynamicsBuildR
const SD = SystemDynamicsBuildR

include("common.jl")

@testset "precompile workload" begin
    out = SD._pc_workload()

    @testset "runs every solver" begin
        @test Set(k for k in keys(out) if endswith(k, "()")) == Set(keys(SD.SOLVERS))
        for method in keys(SD.SOLVERS)
            warnings, file = out[method]
            @test warnings == String[]
            save_t, lens, cvals, u0, numeric, results = read_blocks(file)
            @test save_t == collect(0:0.1:1)
            @test lens == [1, 1]
            @test cvals == [1.1, 0.4]
            @test u0 == [5.0, 10.0]
            @test numeric == [1.0, 1.0]
            @test length(results) == 11 * 4
            @test all(isfinite, results)
        end
    end

    @testset "runs with arguments of each kind R passes" begin
        b = read_blocks(out["one variable"].file)
        @test b[1] == [0.0, 0.5, 1.0]
        @test b[3] == [1.1]
        @test length(b[6]) == 3 * 3

        b = read_blocks(out["stocks only"].file)
        @test b[1] == [0.0, 0.5]
        @test b[5] == Float64[]
        @test length(b[6]) == 2 * 2

        b = read_blocks(out["ensemble"].file)
        @test length(b) == 14
        @test length(b[4]) == 3 * 4 * 8         # save times x columns, by statistic

        b = read_blocks(out["ensemble, stocks only"].file)
        @test length(b) == 9
        @test length(b[4]) == 11 * 2 * 2
    end

    @testset "keeps no models" begin
        @test isempty(SD.MODELS)
        @test SD.WORKLOAD_MODULE[] === nothing
    end
end
