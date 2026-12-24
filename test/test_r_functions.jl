# Tests for src/r_functions.jl and r_min()/r_max(): the functions that give R's
# results where Julia's own functions differ (throw, or give another value).
#
# The expected values are R 4.6.0's.

using Test
using SystemDynamicsBuildR

# Equal, with NaN equal to NaN and the same sign of infinity
same(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-14)

@testset "R's functions" begin

    @testset "NaN outside the domain, where Julia throws" begin
        @test isnan(r_sqrt(-1.0))
        @test r_sqrt(4.0) == 2.0
        @test isnan(r_log(-1.0))
        @test r_log(0.0) == -Inf
        @test r_log(8.0, 2.0) ≈ 3.0                  # the base comes second, as in R
        @test isnan(r_log(-8.0, 2.0))
        @test isnan(r_log2(-1.0))
        @test r_log10(100.0) ≈ 2.0
        @test isnan(r_log1p(-2.0))
        @test r_log1p(-1.0) == -Inf
        @test isnan(r_asin(2.0))
        @test isnan(r_acos(-2.0))
        @test isnan(r_acosh(0.5))
        @test isnan(r_atanh(2.0))
        @test r_atanh(1.0) == Inf
        @test r_nan(1) isa Float64
    end

    @testset "powers" begin
        @test isnan(r_pow(-8.0, 1 / 3))
        @test r_pow(-2.0, 3) == -8.0
        @test isnan(r_pow(-2.0, Inf))
        @test isnan(r_pow(-2.0, -Inf))
        @test r_pow(2.0, Inf) == Inf
        @test isnan(r_pow(-0.5, Inf))
        @test r_pow(2, 3) === 8.0                    # integers give a Float64, as R's doubles
    end

    @testset "gamma, lgamma, beta, lbeta, factorial, lfactorial" begin
        x = [0.0, -1.0, -2.0, -1.5, 0.5, 5.0, Inf, -Inf]
        R = [NaN, NaN, NaN, 2.3632718012073548, 1.7724538509055161, 24.0, Inf, NaN]
        @test all(same.(r_gamma.(x), R))

        x = [0.0, -1.0, -1.5, 0.5, 100.0, Inf, -Inf]
        R = [Inf, Inf, 0.86004701537648109, 0.57236494292470008, 359.13420536957539753, Inf, Inf]
        @test all(same.(r_lgamma.(x), R))

        a = [-0.5, 0.0, 2.0, 0.5]
        b = [2.0, 1.0, 3.0, 0.5]
        @test all(same.(r_beta.(a, b), [NaN, Inf, 0.083333333333333329, 3.141592653589793560]))
        @test all(same.(r_lbeta.(a, b), [NaN, Inf, -2.4849066497880004, 1.1447298858494004]))

        x = [-1.0, -1.5, 0.0, 5.0, 0.5]
        R = [NaN, -3.54490770181103221, 1.0, 120.0, 0.88622692545275805]
        @test all(same.(r_factorial.(x), R))
        @test r_factorial(5) == 120.0                # an integer, as Julia's factorial(5)

        x = [-1.0, 0.0, 5.0, 100.0]
        R = [Inf, 0.0, 4.7874917427820458, 363.7393755555634698]
        @test all(same.(r_lfactorial.(x), R))
    end

    @testset "choose" begin
        @test r_choose(5, 2) == 10
        @test r_choose(5.5, 2) ≈ 12.375
        @test r_choose(-3, 2) == 6
        @test r_choose(5, -1) == 0
        @test r_choose(4, 2.4) == 6                  # k is rounded
        @test r_choose(0.5, 3) ≈ 0.0625
        @test r_choose(50, 25) == 126410606437752
        @test r_isint(3.00000001)
        @test !r_isint(3.1)
    end

    @testset "lookups NaN outside their points" begin
        f = r_na_lookup([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])
        @test all(same.(f([0.5, 1.5, 3.5]), [NaN, 15.0, NaN]))
        @test f(2.0) == 20.0
        g = r_na_lookup([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]; method = "constant")
        @test all(same.(g([0.5, 2.5, 3.0, 3.5]), [NaN, 20.0, 30.0, NaN]))
    end

    @testset "max and min of several arguments, vectors among them" begin
        @test r_max([1.0, 5.0], 3.0) == 5.0
        @test r_min([1.0, 5.0], 3.0) == 1.0
        @test r_max(2.0, [1.0, 5.0], [7.0]) == 7.0
        @test r_min([4.0, 2.0], 3.0, [5.0]) == 2.0
        @test isnan(r_max(NaN, 1.0))
        @test isnan(r_min([2.0, NaN]))
        @test isnan(r_max([1.0, NaN], 3.0))
    end
end
