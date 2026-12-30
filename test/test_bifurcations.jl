# The extension BifurcationsExt (ext/), on models whose bifurcations follow by hand

using Test, SystemDynamicsBuildR

@testset "bifurcations() has no method without BifurcationKit" begin
    @test isempty(methods(SystemDynamicsBuildR.bifurcations))
end

import BifurcationKit, REPL
const Ext = Base.get_extension(SystemDynamicsBuildR, :BifurcationsExt)

# As R sends it: a model with the constants a and b, and stocks from -2 to 2 that start
# at 0.1. `held_at` holds the last stocks at a value; with `closed`, the last stock
# follows from the total of all stocks.
function find(change, varied, starts; nstock = 1, cycles = false, from = [-1.0, -0.5], to = [1.0, 2.0], b = 0.0,
              held_at = Float64[], closed = false)
    states = join(["x$i = current_state[$i]" for i in 1:nstock], "\n")
    changes = join(["dSdt[$i] = $(change[i])" for i in 1:nstock], "\n")
    code_model = """
    function sdbuildR_ode!(dSdt, current_state, sdbuildR_constants, t, dt, times, sdbuildR_recorder)
        (; a, b) = sdbuildR_constants
        $states
        $changes
        return nothing
    end
    """
    code_setup = "(t, dt, times, v) -> ((a = v[1], b = v[2]), Float64[$(join(fill("0.1", nstock), ", "))])"
    dir = mktempdir()
    k = length(varied)
    n = nstock - length(held_at) - closed
    SystemDynamicsBuildR.bifurcations(code_model, code_setup, [0.0, b], varied, from[1:k], to[1:k], nstock,
        collect(1:n), fill(-2.0, n), fill(4.0, n), closed ? [] : collect((n + 1):nstock), held_at,
        fill(Int(closed), nstock), closed ? [nstock] : [], 1.0, [0.0, 1.0, 0.1],
        vec(starts), k == 2 ? (b - from[2]) / (to[2] - from[2]) : 0.0, cycles, dir)
    read_rows(file) = [split(l, ",") for l in readlines(joinpath(dir, file))[2:end]]
    # Back from 0 to 1 to the units of the model
    value(x) = from[1] + parse(Float64, x) * (to[1] - from[1])
    points = sort([(type = String(r[1]), kind = String(r[2]), a = value(r[3]), x = -2 + 4 * parse(Float64, r[4])) for r in read_rows("points.csv")]; by = p -> p.a)
    return points, read_rows
end

@testset "saddle-node: x' = a + x - x^3" begin
    points, _ = find(["a + b * x1 - x1^3"], [1], [0.5 0.75]; b = 1.0)
    @test [p.type for p in points] == ["saddle-node", "saddle-node"]
    @test [p.a for p in points] ≈ [-1, 1] .* 2 / sqrt(27) atol = 1e-6
    @test [p.x for p in points] ≈ [1, -1] ./ sqrt(3) atol = 1e-4
end

@testset "transcritical: x' = a x - x^2" begin
    points, _ = find(["a * x1 - x1^2"], [1], [0.25 0.5])
    @test [p.type for p in points] == ["transcritical"]
    @test points[1].a ≈ 0 atol = 1e-6
end

@testset "pitchfork: x' = a x - x^3" begin
    points, _ = find(["a * x1 - x1^3"], [1], [0.25 0.5])
    @test [p.type for p in points] == ["pitchfork"]
    @test points[1].a ≈ 0 atol = 1e-6
end

@testset "Hopf, with cycles of radius sqrt(a)" begin
    points, read_rows = find(["(a - x1^2 - x2^2) * x1 - x2", "x1 + (a - x1^2 - x2^2) * x2"], [1], [0.25 0.5 0.5]; nstock = 2, cycles = true)
    @test [p.type for p in points] == ["Hopf"]
    @test points[1].kind == "supercritical"
    @test points[1].a ≈ 0 atol = 1e-6
    rows = read_rows("cycles.csv")
    @test length(rows) > 5
    for r in rows
        a, high = -1 + 2 * parse(Float64, r[2]), -2 + 4 * parse(Float64, r[7])
        a > 0.01 && @test high ≈ sqrt(a) atol = 5e-3
        @test r[3] == "true"
        @test parse(Float64, r[4]) ≈ 2pi atol = 1e-3
    end
end

@testset "subcritical Hopf: unstable cycles of radius sqrt(-a)" begin
    points, read_rows = find(["(a + x1^2 + x2^2) * x1 - x2", "x1 + (a + x1^2 + x2^2) * x2"], [1], [0.25 0.5 0.5]; nstock = 2, cycles = true)
    @test [(p.type, p.kind) for p in points] == [("Hopf", "subcritical")]
    @test points[1].a ≈ 0 atol = 1e-6
    @test all(r -> r[3] == "false", read_rows("cycles.csv"))
end

@testset "a bifurcation on two branches is given once" begin
    # x = 0 and x = a cross at a = 0; the third start is on x = 0 again
    points, read_rows = find(["a * x1 - x1^2"], [1], [0.25 0.5; 0.25 0.375; 0.75 0.5])
    @test [p.type for p in points] == ["transcritical"]
    @test sort(unique(first.(read_rows("curves.csv")))) == ["1", "2"]
end

@testset "a stock held at a value" begin
    # With the second stock at 1, the saddle-nodes of x' = a + x - x^3
    points, _ = find(["a + x2 * x1 - x1^3", "x1"], [1], [0.5 0.75]; nstock = 2, held_at = [1.0])
    @test [p.type for p in points] == ["saddle-node", "saddle-node"]
    @test [p.a for p in points] ≈ [-1, 1] .* 2 / sqrt(27) atol = 1e-6
end

@testset "stocks with a total that never changes" begin
    # The total is 0.2, so x1' = (a + 0.2 - x1) x1
    points, _ = find(["(a + x2) * x1", "-(a + x2) * x1"], [1], [0.25 0.5]; nstock = 2, closed = true)
    @test [p.type for p in points] == ["transcritical"]
    @test points[1].a ≈ -0.2 atol = 1e-6
end

@testset "an equilibrium that cannot be followed is in the log" begin
    points, read_rows = find(["a > 0.5 ? error(\"too far\") : a - x1"], [1], [0.5 0.5])
    @test isempty(points)
    @test any(line -> occursin("too far", join(line)), read_rows("log.txt"))
end

@testset "two constants: the cusp, a^2 = 4 b^3 / 27" begin
    _, read_rows = find(["a + b * x1 - x1^3"], [1, 2], [0.5 0.75]; b = 1.0)
    rows = read_rows("two.csv")
    @test length(rows) > 20
    for r in rows
        a, b = -1 + 2 * parse(Float64, r[3]), -0.5 + 2.5 * parse(Float64, r[4])
        @test a^2 ≈ 4 * b^3 / 27 atol = 1e-6
    end
end

@testset "the code that is compiled in advance runs" begin
    out = Ext.workload()
    @test length(out["saddle-node: points"]) == 3
    @test length(out["saddle-node: two"]) > 10
    @test startswith(out["transcritical: points"][2], "transcritical")
    @test startswith(out["Hopf: points"][2], "Hopf,supercritical")
    @test length(out["Hopf: cycles"]) > 5
    @test SystemDynamicsBuildR.WORKLOAD_MODULE[] === nothing
end

@testset "a mistake in the model gives an error" begin
    @test_throws "not_a_constant" find(["a + not_a_constant"], [1], [0.5 0.75])
end
