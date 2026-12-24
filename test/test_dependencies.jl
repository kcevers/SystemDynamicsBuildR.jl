# Smoke tests of the dependencies whose functions the translated models call by
# name (e.g. R's sample() becomes StatsBase.sample()). The solvers are tested
# through the engine in test_run.jl.

using Test
using StatsBase

@testset "Dependencies the translated models call" begin

    @testset "StatsBase" begin
        # Julia equivalent of R's sample()

        # Unweighted sampling without replacement
        result = StatsBase.sample(1:10, 3, replace=false)
        @test length(result) == 3
        @test length(unique(result)) == 3
        @test all(x -> x in 1:10, result)

        # Unweighted sampling with replacement
        result_rep = StatsBase.sample(1:5, 20, replace=true)
        @test length(result_rep) == 20

        # Weighted sampling — all weight on one item
        items = ["a", "b", "c"]
        weights = StatsBase.pweights([0.0, 0.0, 1.0])
        result_w = StatsBase.sample(items, weights, 5, replace=true)
        @test all(x -> x == "c", result_w)
    end

end
