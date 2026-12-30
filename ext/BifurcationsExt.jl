# Bifurcations of a stock-and-flow model, with BifurcationKit.jl
#
# bifurcations() in the R package sdbuildR sends the Julia code of a model here. This file only
# prepares the model for BifurcationKit and writes down what it finds, in csv files
# that R reads. BifurcationKit follows the equilibria, and finds the bifurcations,
# the curves of two constants, and the cycles.
module BifurcationsExt

using BifurcationKit, LinearAlgebra, Logging, PrecompileTools, SystemDynamicsBuildR
# Not used here, but JuliaConnectoR loads it in every session from R. If it was not loaded
# when this is compiled, Julia compiles most of it again at the first diagram.
import REPL
# The code of models names these modules
using SystemDynamicsBuildR: Distributions, Random, Statistics, StatsBase
const BK = BifurcationKit

# ------------------------------------------------------------------------------
# The model
# ------------------------------------------------------------------------------

# The model as BifurcationKit needs it: the change in the state `u` with the
# constants `p`. Both are scaled: 0 is the low end of the range that the user gave,
# and 1 the high end. Every model has this same type, so that Julia compiles
# BifurcationKit once and not again for each model.
struct Model
    ode!::Any                    # the model function that sdbuildR writes
    setup::Any                   # computes the constants and initial values
    values::Vector{Float64}      # the values that setup() reads
    varied::Vector{Int}          # which of those are the one or two constants
    from::Vector{Float64}        # their range
    to::Vector{Float64}
    nstock::Int
    free::Vector{Int}            # stocks that can move, with their range
    lower::Vector{Float64}
    width::Vector{Float64}
    held::Vector{Int}            # stocks held at a value
    held_at::Vector{Float64}
    totals::Vector{Vector{Int}}  # stocks with a total that never changes,
    follows::Vector{Int}         # and the one that is computed from the others
    speed::Float64               # typical change, to scale time
    time::Vector{Float64}        # start, stop and dt
end

function (m::Model)(u::AbstractVector{U}, p::AbstractVector{P}, t = 0) where {U, P}
    T = promote_type(U, P)
    values = Vector{P}(m.values)
    for (i, k) in enumerate(m.varied)
        values[k] = m.from[i] + p[i] * (m.to[i] - m.from[i])
    end
    times = m.time[1]:m.time[3]:m.time[2]
    constants, initial = m.setup(m.time[1], m.time[3], times, values)
    x = zeros(T, m.nstock)
    x[m.held] .= m.held_at
    for (i, k) in enumerate(m.free)
        x[k] = m.lower[i] + u[i] * m.width[i]
    end
    for (group, k) in zip(m.totals, m.follows)
        x[k] = sum(initial[i] for i in group) - sum(x[i] for i in group if i != k)
    end
    dx = zeros(T, m.nstock)
    m.ode!(dx, x, constants, m.time[1], m.time[3], times, SystemDynamicsBuildR.Recorder(Float64[], false))
    return T[dx[k] / m.width[i] / m.speed for (i, k) in enumerate(m.free)]::Vector{T}
end

# ------------------------------------------------------------------------------
# Following with BifurcationKit
# ------------------------------------------------------------------------------

const MARGIN = 0.002 # follow until just past the range; R cuts it off

inside(u, margin = 0.02) = all(x -> -margin <= x <= 1 + margin, u)
stay_inside(z, tau, step, res; k...) = inside(z.u)

options(d; dsmax = 0.005, max_steps = 20000, detect = 3, tol_stability = 1e-8) = ContinuationPar(
    ds = dsmax / 10, dsmax = dsmax, dsmin = 1e-8, p_min = -MARGIN, p_max = 1 + MARGIN,
    max_steps = max_steps, nev = d, n_inversion = 20, max_bisection_steps = 60,
    detect_bifurcation = detect, save_sol_every_step = 1, tol_stability = tol_stability,
    newton_options = NewtonPar(tol = 1e-11, max_iterations = 20))

# Was the location of a bifurcation found? Then an eigenvalue has a real part of zero
located(br, i) = br.specialpoint[i].type == :endpoint || br.specialpoint[i].status == :converged ||
    minimum(abs.(real.(BK.eigenvalsfrombif(br, i)))) < 1e-5

# Is state u at p on this branch? By a straight line between its points
function on_branch(br, u, p; tol = 1e-3)
    s = br.sol
    for i in 1:(length(s) - 1)
        a, b = s[i].p, s[i + 1].p
        min(a, b) - 1e-9 <= p <= max(a, b) + 1e-9 || continue
        part = a == b ? 0.5 : (p - a) / (b - a)
        norm(s[i].x .+ part .* (s[i + 1].x .- s[i].x) .- u, Inf) < tol && return true
    end
    return false
end

# Name of a bifurcation, and for a Hopf whether the cycles that start there are stable
function name_of(br, i, log)
    type = br.specialpoint[i].type
    type in (:bp, :fold, :hopf) || return "other", ""
    what = "type of the bifurcation at $(br.specialpoint[i].param)"
    form = safely(what, log) do
        type == :hopf ? get_normal_form(br, i) : get_normal_form(br, i; tol_fold = Inf)
    end
    # At a saddle-node, the constant pushes the state (a01). At the others that push is
    # zero there, but not elsewhere (b11). BifurcationKit compares a01 with a fixed
    # number, which depends on the units of the model.
    form isa BK.Transcritical && return abs(form.nf.a01) > 1e-3 * abs(form.nf.b11) ? "saddle-node" : "transcritical", ""
    form isa BK.Pitchfork && return abs(form.nf.a01) > 1e-3 * abs(form.nf.b11) ? "saddle-node" : "pitchfork", ""
    type == :hopf || return "other", ""
    form === nothing && return "Hopf", ""
    return "Hopf", form.type == :SuperCritical ? "supercritical" : form.type == :SubCritical ? "subcritical" : ""
end

row(io, xs...) = println(io, join(xs, ","))
# Run f(), and write an error to the log instead of stopping
safely(f, what, log) = try
    f()
catch e
    e isa InterruptException && rethrow()
    println(log, what, ": ", first(first(split(sprint(showerror, e), "\n")), 300))
    nothing
end

"""
Follow the equilibria from each row of `starts` (the constant, then the state).

Writes to the folder `dir`: `curves.csv`, `points.csv`, `cycles.csv`, `two.csv` and
`log.txt`, all in scaled units.
"""
function analyse(m::Model, starts::Matrix{Float64}, second::Float64, cycles::Bool, dir::String)
    open(joinpath(dir, "log.txt"), "w") do log
        with_logger(() -> analyse(m, starts, second, cycles, dir, log), SimpleLogger(log, Logging.Warn))
    end
end

function analyse(m::Model, starts, second, cycles, dir, log)
    d = length(m.free)
    branches = []
    for k in axes(starts, 1)
        p, u = starts[k, 1], starts[k, 2:end]
        any(br -> on_branch(br, u, p), branches) && continue
        prob = ODEBifProblem(m, u, [p, second], (@optic _[1]); record_from_solution = (x, p; k...) -> (first = x[1],))
        # If a bifurcation cannot be located, it was probably no bifurcation: a step went
        # to another branch close by. Then take smaller steps
        br = nothing
        for dsmax in (0.005, 0.001, 0.0002)
            br = safely("equilibrium at $p", log) do
                continuation(prob, PALC(), options(d; dsmax); bothside = Val(true), normC = norminf, finalise_solution = stay_inside)
            end
            br === nothing || all(i -> located(br, i), eachindex(br.specialpoint)) && break
        end
        br === nothing || push!(branches, br)
    end

    found = [] # each bifurcation once: (branch, number, name)
    open(joinpath(dir, "curves.csv"), "w") do io
        row(io, "curve", "p", "stable", ["u$i" for i in 1:d]...)
        for (k, br) in enumerate(branches), i in 1:min(length(br.sol), length(br.branch))
            row(io, k, br.sol[i].p, br.branch[i].stable, br.sol[i].x...)
        end
    end
    open(joinpath(dir, "points.csv"), "w") do io
        row(io, "type", "kind", "p", ["u$i" for i in 1:d]...)
        for br in branches, (i, point) in enumerate(br.specialpoint)
            point.type == :endpoint && continue
            inside(point.x, 1e-6) && -1e-6 <= point.param <= 1 + 1e-6 || continue
            if !located(br, i)
                println(log, "NOT LOCATED,", point.param)
                continue
            end
            name, kind = name_of(br, i, log)
            same(old) = old[3] == name && abs(old[1].specialpoint[old[2]].param - point.param) < 1e-4 &&
                norm(old[1].specialpoint[old[2]].x .- point.x, Inf) < 1e-3
            any(same, found) && continue
            push!(found, (br, i, name))
            row(io, name, kind, point.param, point.x...)
        end
    end

    open(joinpath(dir, "cycles.csv"), "w") do io
        row(io, "curve", "p", "stable", "period", ["low$i" for i in 1:d]..., ["high$i" for i in 1:d]...)
        for (k, (br, i, name)) in enumerate(found)
            cycles && name == "Hopf" || continue
            safely("cycles from the Hopf at $(br.specialpoint[i].param)", log) do
                follow_cycles(io, k, br, i, m, d)
            end
        end
    end

    open(joinpath(dir, "two.csv"), "w") do io
        row(io, "curve", "type", "p", "q", ["u$i" for i in 1:d]...)
        length(m.varied) == 2 || return
        seen = []
        for (k, (br, i, name)) in enumerate(found)
            name in ("saddle-node", "Hopf") || continue
            point = br.specialpoint[i]
            any(s -> s[1] == name && any(z -> norm(z .- [point.param; second; point.x], Inf) < 3e-3, s[2]), seen) && continue
            safely("curve of the $name at $(point.param)", log) do
                curve = follow_two(br, i, d)
                push!(seen, (name, curve))
                for z in curve
                    row(io, k, name, z...)
                end
            end
        end
    end
    return length(branches)
end

# Is cycle `b` of a curve stable? The model returns to it if the exponents are negative.
# The exponent along the cycle itself is always zero, so leave out the one closest to
# zero. (BifurcationKit's own answer counts exponents just above zero as stable, and so
# also the unstable cycles close to a Hopf.)
function stable_cycle(curve, b)
    exponents = only(e for e in curve.eig if e.step == b.step).eigenvals
    along = argmin(abs.(exponents))
    return all(real(x) < 0 for (i, x) in enumerate(exponents) if i != along)
end

# The cycles that start at a Hopf bifurcation, until they leave the range
function follow_cycles(io, k, br, i, m, d)
    problem = Collocation(30, 4; jacobian = BK.DenseAnalyticalInplace(), meshadapt = true, K = 100)
    extremes(x, p) = begin
        orbit = get_periodic_orbit(p.prob, x, p.p)
        minimum(orbit[1:d, :]; dims = 2)[:], maximum(orbit[1:d, :]; dims = 2)[:], getperiod(p.prob, x, p.p)
    end
    record(x, p; k...) = begin
        low, high, period = extremes(x, p)
        (; period, NamedTuple{Tuple(Symbol.("low", 1:d))}(low)..., NamedTuple{Tuple(Symbol.("high", 1:d))}(high)...)
    end
    # A cycle without size is the equilibrium: it went back to where it came from
    size(b) = maximum(getproperty(b, Symbol("high", j)) - getproperty(b, Symbol("low", j)) for j in 1:d)
    first_period = Ref(0.0)
    # Near a cycle that hits a saddle, the period grows without limit
    keep_on(z, tau, step, res; k...) = begin
        last = res.branch[end]
        first_period[] == 0 && (first_period[] = last.period)
        size(last) > 1e-5 && inside([getproperty(last, Symbol("low", j)) for j in 1:d]) && inside([getproperty(last, Symbol("high", j)) for j in 1:d]) && last.period < 50 * first_period[]
    end
    curve = continuation(br, i, options(d; dsmax = 0.05, max_steps = 150, detect = 2, tol_stability = 1e-3), problem;
        δp = 1e-3, normC = norminf, alg = PALC(tangent = Bordered()), linear_algo = COPBLS(),
        record_from_solution = record, finalise_solution = keep_on)
    for b in curve.branch
        size(b) > 1e-5 || continue
        row(io, k, b.param, stable_cycle(curve, b), b.period / m.speed, [getproperty(b, Symbol("low", j)) for j in 1:d]..., [getproperty(b, Symbol("high", j)) for j in 1:d]...)
    end
end

# Where the bifurcation goes as the second constant changes too
function follow_two(br, i, d)
    # The state and the first constant, which BifurcationKit keeps together
    state(x::AbstractVector) = x[1:d], x[d + 1]
    state(x) = x.u, first(x.p)
    curve = continuation(br, i, (@optic _[2]), options(d; dsmax = 0.01, detect = 0);
        bothside = Val(true), normC = norminf, detect_codim2_bifurcation = 0, update_minaug_every_step = 1, jacobian_ma = BK.MinAug(),
        finalise_solution = (z, tau, step, res; k...) -> inside(state(z.u)[1]) && -0.02 <= state(z.u)[2] <= 1.02)
    return [[first(s.x.p1); s.p; s.x.x] for s in curve.sol]
end

# Called from R
function SystemDynamicsBuildR.bifurcations(code_model, code_setup, values, varied, from, to, nstock, free, lower, width, held, held_at,
             totals, follows, speed, time, starts, second, cycles, dir)
    floats(x) = Float64[x...]
    ints(x) = Int[x...]
    model = SystemDynamicsBuildR.model_code(String(code_model))
    setup = SystemDynamicsBuildR.setup_function(model, String(code_setup))
    groups = [findall(==(g), ints(totals)) for g in 1:length(follows)]
    m = Model(model.ode, setup, floats(values), ints(varied), floats(from), floats(to), Int(nstock), ints(free), floats(lower),
        floats(width), ints(held), floats(held_at), groups, ints(follows), Float64(speed), floats(time))
    s = reshape(floats(starts), :, 1 + length(m.free))
    # An error in the model has to stop here: later on, errors only go to the log, as then
    # they are about one of the curves
    SystemDynamicsBuildR.in_newest_world(m, s[1, 2:end], [s[1, 1], Float64(second)])
    return SystemDynamicsBuildR.in_newest_world(analyse, m, s, Float64(second), Bool(cycles), String(dir))
end

# ------------------------------------------------------------------------------
# Compiling in advance
# ------------------------------------------------------------------------------

# The example that `kind` selects: one model, as a function cannot be defined twice
# while a package is compiled
const EXAMPLES = """
function sdbuildR_ode!(dSdt, current_state, sdbuildR_constants, t, dt, times, sdbuildR_recorder)
    (; a, b, kind) = sdbuildR_constants
    x = current_state[1]
    if kind == 1
        dSdt[1] = a + b * x - x^3
    elseif kind == 2
        dSdt[1] = a * x - x^2 + b
    else
        y = current_state[2]
        dSdt[1] = (a - x^2 - y^2) * x - y
        dSdt[2] = x + (a - x^2 - y^2) * y + b
    end
    return nothing
end
"""
const EXAMPLES_SETUP = "(t, dt, times, v) -> ((a = v[1], b = v[2], kind = v[3]), Float64[0.1, 0.1])"

"""
    workload()

Find the bifurcations of small models, with arguments as R passes them, and return the
files it wrote, for the tests.

This runs when the extension is compiled, so that the first diagram in a session is
quick. All models have the same type, so what is compiled here serves every model.
"""
function workload()
    dir = mktempdir()
    out = Dict{String,Vector{String}}()
    example(name, kind, b, varied, n, start, second, cycles) = begin
        k = length(varied)
        SystemDynamicsBuildR.bifurcations(EXAMPLES, EXAMPLES_SETUP, [0.0, b, kind], varied, [-1.0, -0.5][1:k],
            [1.0, 2.0][1:k], n, collect(1.0:n), fill(-2.0, n), fill(4.0, n), Any[], Any[], zeros(n), Any[], 1.0,
            [0.0, 1.0, 0.1], start, second, cycles, dir)
        for file in ("points", "curves", "cycles", "two")
            out["$name: $file"] = readlines(joinpath(dir, "$file.csv"))
        end
    end
    SystemDynamicsBuildR.WORKLOAD_MODULE[] = ccall(:jl_generating_output, Cint, ()) == 1 ? BifurcationsExt : nothing
    try
        example("saddle-node", 1.0, 1.0, [1.0, 2.0], 1, [0.5, 0.75], 0.6, false)
        example("transcritical", 2.0, 0.0, [1.0], 1, [0.25, 0.5], 0.0, false)
        example("Hopf", 3.0, 0.0, [1.0, 2.0], 2, [0.25, 0.5, 0.5], 0.2, true)
    finally
        SystemDynamicsBuildR.WORKLOAD_MODULE[] = nothing
        empty!(SystemDynamicsBuildR.MODELS)
        rm(dir; recursive = true, force = true)
    end
    return out
end

@compile_workload begin
    workload()
end

end
