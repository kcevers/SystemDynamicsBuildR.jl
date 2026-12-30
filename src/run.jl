# run.jl
#
# The engine that runs the models sdbuildR sends from R.
#
# R translates a model to Julia code in two parts (see R/compile_julia.R in
# sdbuildR):
#
#   code_model  the user's custom functions and the model function
#                   sdbuildR_ode!(dSdt, current_state, sdbuildR_constants, t, dt,
#                                 times, sdbuildR_recorder)
#               which computes the change in the stocks and passes the
#               auxiliaries and flows to record!().
#   code_setup  an anonymous function
#                   (t, dt, times, sdbuildR_values) -> (constants, initial values)
#               which evaluates the constants, lookups and initial values.
#               `sdbuildR_values` holds the values of the constants and stocks that
#               are numbers, and of those an ensemble condition sets, so that a
#               model with other values needs no new code.
#
# Each model's code is evaluated once per session, in a module of its own. The
# solver gets the model function with the constants (ModelFunction), wrapped to the
# same type for every model (SciMLBase.FunctionWrapperSpecialize), so the solvers
# are compiled when this package is precompiled, not per model.
#
# The results go to R in a binary file of blocks: the number of values, then the
# values, all Float64 (see write_block()). R reads them with readBin().

using SciMLBase: SciMLBase, ODEProblem, solve
using OrdinaryDiffEqLowOrderRK: Euler, Midpoint, Heun, RK4, BS3
using OrdinaryDiffEqTsit5: Tsit5
using OrdinaryDiffEqVerner: Vern6, Vern7, Vern8, Vern9

# ============================================================================
# Saving the auxiliaries and flows
# ============================================================================

"""
    Recorder(save_t, on = true)

Keeps the values of the auxiliaries and flows that the model function computes
at the save times, with the state it computes them at.

The solver calls the model function several times per step, and a call at a save
time can be at a predicted state instead of the saved one (e.g. the last stage of
a step of RK4). After the run, the values at a save time are those of the newest
call at that time and the saved state: the call that starts the next step, so
random numbers are those the step used. A save time without such a call (the last
one, or one between steps) is computed again at the saved state.
"""
mutable struct Recorder
    save_t::Vector{Float64}   # the save times, sorted
    on::Bool                  # keep values at all
    force::Int                # > 0: keep the next call for this save time
    slot::Vector{Int}         # per kept call: its save time
    u::Vector{Float64}        # per kept call: its state
    v::Vector{Float64}        # per kept call: its values
    numeric::Vector{Bool}     # per variable: whether its values are numbers
end

Recorder(save_t::Vector{Float64}, on::Bool = true) =
    Recorder(save_t, on, 0, Int[], Float64[], Float64[], Bool[])

# The index of the save time that t is, up to rounding (a step can end at
# 0.7999999999999999 and be saved at 0.8), or 0
@inline function save_slot(save_t::Vector{Float64}, t::Float64)
    tol = sqrt(eps(Float64)) * max(abs(t), 1.0)
    k = searchsortedfirst(save_t, t - tol)
    return k <= length(save_t) && abs(save_t[k] - t) <= tol ? k : 0
end

"""
    record!(rec, t, state, values)

Called by the model function with the values of the auxiliaries and flows, as a
tuple. Keeps them if `t` is a save time.
"""
@inline function record!(rec::Recorder, t, state, values::Tuple)
    rec.on || return nothing
    k = rec.force > 0 ? rec.force : save_slot(rec.save_t, Float64(t))
    k == 0 && return nothing
    return keep_call!(rec, k, state, values)
end

function keep_call!(rec::Recorder, k::Int, state, values::Tuple)
    push!(rec.slot, k)
    append!(rec.u, state)
    isempty(rec.numeric) && append!(rec.numeric, map(x -> x isa Real, values))
    for x in values
        push!(rec.v, x isa Real ? Float64(x) : NaN)
    end
    return nothing
end

# Whether the state of kept call `c` is `s`
function same_state(rec::Recorder, c::Int, s::AbstractVector{Float64})
    offset = (c - 1) * length(s)
    @inbounds for i in eachindex(s)
        isequal(rec.u[offset + i], s[i]) || return false
    end
    return true
end

# Fill `out` with the solution at the save times (NaN where the solver did not
# reach them): the stocks, then the kept variables. `ts` and `us` are the times and
# states of the solution.
function fill_results!(out::Matrix{Float64}, ts::Vector{Float64}, us::Vector{Vector{Float64}},
                       rec::Recorder, @nospecialize(f), keep::Vector{Int})
    ns = size(out, 2) - length(keep)
    fill!(out, NaN)
    # Where each save time is in the solution
    idx = zeros(Int, length(rec.save_t))
    for j in eachindex(ts)
        k = save_slot(rec.save_t, ts[j])
        k > 0 && (idx[k] = j)
    end
    for k in eachindex(idx)
        j = idx[k]
        j == 0 && continue
        for i in 1:ns
            out[k, i] = us[j][i]
        end
    end
    isempty(keep) && return out

    # The newest call at each save time at the saved state
    call = zeros(Int, length(idx))
    for c in eachindex(rec.slot)
        k = rec.slot[c]
        j = idx[k]
        j > 0 && same_state(rec, c, us[j]) && (call[k] = c)
    end
    du = zeros(ns)
    for k in eachindex(idx)
        j = idx[k]
        j == 0 && continue
        if call[k] == 0
            # No such call: compute the values at the saved state
            rec.force = k
            f(du, us[j], SciMLBase.NullParameters(), ts[j])
            rec.force = 0
            (!isempty(rec.slot) && rec.slot[end] == k) ||
                error("the model function did not record its variables")
            call[k] = length(rec.slot)
        end
        nv = length(rec.numeric)
        offset = (call[k] - 1) * nv
        for (m, i) in enumerate(keep)
            out[k, ns + m] = rec.v[offset + i]
        end
    end
    return out
end

# ============================================================================
# Models
# ============================================================================

# The code of a model, evaluated: its module, its model function and the setup
# functions evaluated in the module so far, by their code
struct ModelCode
    mod::Module
    ode::Any
    setups::Dict{String,Any}
end

# The model function with the constants of a run, as the solver calls it
struct ModelFunction{F,C}
    ode!::F
    constants::C
    dt::Float64
    times::Tuple{Float64,Float64}
    recorder::Recorder
end

(f::ModelFunction)(dSdt, current_state, p, t) =
    f.ode!(dSdt, current_state, f.constants, t, f.dt, f.times, f.recorder)

const MODELS = Dict{String,ModelCode}()

# Models and setups kept per session: when there are more, all are dropped. A
# dropped model is evaluated again if it is run again.
const MAX_MODELS = 50
const MAX_SETUPS = 200

# Set while a precompilation workload runs, here or in an extension: code evaluated into
# a new module could not be saved, so the workload's model goes into this module
const WORKLOAD_MODULE = Ref{Union{Nothing,Module}}(nothing)

"""
    model_module()

A new module for the code of a model. The translated equations call this
package's functions and name the modules it uses (e.g. `Distributions.Normal`),
which are bound here as in the Julia session sdbuildR starts.
"""
function model_module()
    WORKLOAD_MODULE[] === nothing || return WORKLOAD_MODULE[]
    mod = Module(:SDModel)
    Core.eval(mod, :(const SystemDynamicsBuildR = $(@__MODULE__)))
    Core.eval(mod, :(using .SystemDynamicsBuildR))
    Core.eval(mod, :(using .SystemDynamicsBuildR: Distributions, LinearAlgebra, Random, Statistics, StatsBase))
    return mod
end

# Evaluate the code of a model, or return it if it was evaluated before
function model_code(code::String)
    m = get(MODELS, code, nothing)
    m === nothing || return m
    mod = model_module()
    Base.include_string(mod, code, "model code")
    ode = Core.eval(mod, :sdbuildR_ode!)
    length(MODELS) >= MAX_MODELS && empty!(MODELS)
    return MODELS[code] = ModelCode(mod, ode, Dict{String,Any}())
end

# Evaluate the setup function of a model, or return it if it was evaluated before
function setup_function(m::ModelCode, code::String)
    f = get(m.setups, code, nothing)
    f === nothing || return f
    f = Base.include_string(m.mod, code, "setup code")
    length(m.setups) >= MAX_SETUPS && empty!(m.setups)
    return m.setups[code] = f
end

"""
    in_newest_world(f, args...)

`f(args...)`, where `f` runs a model. The functions of a model are newer than the
call from R, so `f` has to run in the newest world. An error is passed on as its
message alone: JuliaConnectoR prints an error and its stacktrace in the older world,
and Julia warns when these name a function of the model.
"""
function in_newest_world(f, args...)
    try
        return Base.invokelatest(f, args...)
    catch e
        e isa InterruptException && rethrow()
        error(Base.invokelatest(sprint, showerror, e))
    end
end

# ============================================================================
# Solving
# ============================================================================

const SOLVERS = Dict{String,Any}(
    "Euler()" => Euler(), "Midpoint()" => Midpoint(), "Heun()" => Heun(),
    "RK4()" => RK4(), "BS3()" => BS3(), "Tsit5()" => Tsit5(),
    "Vern6()" => Vern6(), "Vern7()" => Vern7(), "Vern8()" => Vern8(), "Vern9()" => Vern9()
)

# Solvers that take steps of exactly dt, as deSolve's euler, rk2 and rk4 do
const FIXED_STEP = ("Euler()", "Midpoint()", "Heun()", "RK4()")

# With fixed steps, NaN does not stop the run, as in R
never_unstable(dt, u, p, t) = false

"""
    RunSettings

The settings of a run: solver, times, and the times to save.
"""
struct RunSettings
    method::String
    times::Tuple{Float64,Float64}
    dt::Float64
    save_t::Vector{Float64}
    tstops::Vector{Float64}
    maxiters::Int
end

function run_settings(method::String, t0::Float64, t1::Float64, dt::Float64, save_kind::String,
                      save_value::Vector{Float64})
    method = replace(method, r"\s" => "")
    haskey(SOLVERS, method) ||
        throw(ArgumentError("unknown solver $(method); use one of $(join(sort!(collect(keys(SOLVERS))), ", "))"))
    tstops = collect(t0:dt:t1)
    save_t = save_times(save_kind, save_value, t0, t1, dt)
    # A run takes at least as many steps as there are time steps; allow for the
    # rejected steps of adaptive solvers
    maxiters = max(1_000_000, 10 * length(tstops))
    return RunSettings(method, (t0, t1), dt, save_t, tstops, maxiters)
end

# The save times, as sdbuildR's settings save_by, save_times and save_length define
# them; with none of these, every time step
function save_times(kind::String, value::Vector{Float64}, t0::Float64, t1::Float64, dt::Float64)
    st = if kind == "all"
        collect(t0:dt:t1)
    elseif kind == "by"
        collect(t0:only(value):t1)
    elseif kind == "times"
        copy(value)
    elseif kind == "length"
        n = round(Int, only(value))
        n == 1 ? [t1] : collect(range(t0, t1, length = n))
    else
        throw(ArgumentError("unknown save schedule \"$(kind)\""))
    end
    return unique!(sort!(st))
end

function solve_model(@nospecialize(f), u0::Vector{Float64}, s::RunSettings)
    prob = ODEProblem{true,SciMLBase.FunctionWrapperSpecialize}(f, u0, s.times)
    alg = SOLVERS[s.method]
    # Without the solver's log messages: run_once!() reports why a run stopped
    return Logging.with_logger(Logging.NullLogger()) do
        if s.method in FIXED_STEP
            solve(prob, alg; dt = s.dt, saveat = s.save_t, tstops = s.tstops,
                adaptive = false, unstable_check = never_unstable, maxiters = s.maxiters)
        else
            # As deSolve with a time grid of spacing dt: steps of at most dt, which
            # land on every time step
            solve(prob, alg; dt = s.dt, saveat = s.save_t, tstops = s.tstops,
                dtmax = s.dt, reltol = 1e-6, abstol = 1e-6, maxiters = s.maxiters)
        end
    end
end

# A time for a message: 0.3, not 0.30000000000000004
show_time(t::Float64) = string(round(t; sigdigits = 6))

# Why the solver stopped before the end
function stop_reason(retcode)
    RC = SciMLBase.ReturnCode
    if retcode == RC.Unstable || retcode == RC.DtNaN
        return "a stock or its change became NaN or infinite"
    elseif retcode == RC.DtLessThanMin
        return "the steps became too small, which happens when stocks change very fast"
    elseif retcode == RC.MaxIters
        return "it took too many steps"
    else
        return string(retcode)
    end
end

"""
    Run

What the runs of a model share: the model, its setup function, the settings, the
number of stocks and the variables to keep. The setup function is held as `Any`,
so that the functions that take a Run are compiled once, not for every model.
"""
struct Run
    m::ModelCode
    setup::Any
    s::RunSettings
    nstock::Int
    keep::Vector{Int}
end

"""
    RunResult

The constants of a run (see constant_values()), its initial values, whether each
kept variable is a number, and the time and reason the solver stopped early (or
`nothing`).
"""
struct RunResult
    lens::Vector{Int}
    cvals::Vector{Float64}
    u0::Vector{Float64}
    numeric::Vector{Bool}
    stopped::Union{Nothing,Tuple{Float64,String}}
end

"""
    run_once!(out, run, values)

Run a model once, with `values` for the constants and stocks the setup function
reads from them. Fills `out` (save times x the stocks, then the kept variables).
"""
function run_once!(out::Matrix{Float64}, run::Run, values::Vector{Float64}, names::Vector{Symbol})
    s = run.s
    setup = run.setup(s.times[1], s.dt, s.times, values)
    constants = first_of(setup)
    u0 = initial_values(setup)
    length(u0) == run.nstock ||
        error("the model has $(length(u0)) initial values for $(run.nstock) stocks")
    rec = Recorder(s.save_t, !isempty(run.keep))
    f = ModelFunction(run.m.ode, constants, s.dt, s.times, rec)
    sol = solve_model(f, u0, s)
    fill_results!(out, sol.t, sol.u, rec, f, run.keep)
    numeric = isempty(rec.numeric) ? fill(true, length(run.keep)) : rec.numeric[run.keep]
    stopped = SciMLBase.successful_retcode(sol) ? nothing :
        (isempty(sol.t) ? s.times[1] : Float64(sol.t[end]), stop_reason(sol.retcode))
    lens, cvals = constant_values(constants, names)
    return RunResult(lens, cvals, u0, numeric, stopped)
end

# The constants and the initial values the setup function returns, without
# compiling for the types of each model. The initial values are a NamedTuple (from
# R) or a vector; a vector of one number is that number, as in R.
first_of(@nospecialize(setup)) = getfield(setup, 1)

function initial_values(@nospecialize(setup))
    init = getfield(setup, 2)
    u0 = Vector{Float64}(undef, length(init))
    for (i, (name, x)) in enumerate(pairs(init))
        x isa AbstractArray && length(x) == 1 && (x = only(x))
        x isa Real || error("the initial value of $(name isa Symbol ? name : "stock $(name)") is not a number but $(summary(x))")
        u0[i] = x
    end
    return u0
end

# The numbers in constants `names`: how many each has (0 for one that is not a
# number, e.g. a function), and all of them
function constant_values(@nospecialize(constants), names::Vector{Symbol})
    lens = zeros(Int, length(names))
    vals = Float64[]
    for (i, name) in enumerate(names)
        v = getfield(constants, name)
        if v isa Real
            lens[i] = 1
            push!(vals, Float64(v))
        elseif v isa AbstractArray{<:Real}
            lens[i] = length(v)
            append!(vals, Float64.(vec(v)))
        end
    end
    return lens, vals
end

# ============================================================================
# Results
# ============================================================================

"""
    write_block(io, x)

Write the number of values in `x`, then its values, as Float64 in the machine's
byte order (R's readBin() reads that by default).
"""
function write_block(io::IO, x::AbstractArray{<:Real})
    write(io, Float64(length(x)))
    write(io, x isa Array{Float64} ? x : Array{Float64}(x))
    return nothing
end

const STATISTICS = ("mean", "median", "sd", "min", "max", "missing_count")

"""
    summarise(X, stats, quantiles)

The statistics `stats` (of $(join(STATISTICS, ", "))) and the `quantiles` (as
R's `quantile(type = 7)`) of each row of `X`, without NaN, as R's `na.rm = TRUE`.
"""
function summarise(X::AbstractMatrix{Float64}, stats::Vector{String}, quantiles::Vector{Float64})
    nitems, nruns = size(X)
    out = Matrix{Float64}(undef, nitems, length(stats) + length(quantiles))
    buf = Vector{Float64}(undef, nruns)
    for i in 1:nitems
        m = 0
        for r in 1:nruns
            x = X[i, r]
            if !isnan(x)
                m += 1
                buf[m] = x
            end
        end
        v = sort!(view(buf, 1:m))
        for (j, name) in enumerate(stats)
            out[i, j] = statistic(name, v, nruns - m)
        end
        for (j, p) in enumerate(quantiles)
            out[i, length(stats) + j] = m == 0 ? NaN : Statistics.quantile(v, p; sorted = true)
        end
    end
    return out
end

# A statistic of the values `v`, sorted, without the `nmissing` that were NaN
function statistic(name::String, v::AbstractVector{Float64}, nmissing::Int)
    name == "missing_count" && return Float64(nmissing)
    isempty(v) && return NaN
    name == "mean" && return Statistics.mean(v)
    name == "median" && return Statistics.quantile(v, 0.5; sorted = true)
    name == "sd" && return length(v) > 1 ? Statistics.std(v) : NaN
    name == "min" && return first(v)
    name == "max" && return last(v)
    throw(ArgumentError("unknown statistic \"$(name)\"; use one of $(join(STATISTICS, ", "))"))
end

# ============================================================================
# Arguments from R
# ============================================================================

# JuliaConnectoR passes an R vector of length 1 as a scalar, and NULL as nothing
# R sends a matrix as a matrix: its values by column
floats(x::Nothing) = Float64[]
floats(x::Real) = [Float64(x)]
floats(x::AbstractArray) = Float64[v for v in vec(x)]
ints(x::Nothing) = Int[]
ints(x::Real) = [round(Int, x)]
ints(x::AbstractArray) = Int[round(Int, v) for v in vec(x)]
strings(x::Nothing) = String[]
strings(x::AbstractString) = [String(x)]
strings(x::AbstractArray) = String[string(v) for v in vec(x)]
symbols(x) = Symbol[Symbol(v) for v in strings(x)]
seed_value(x::Nothing) = nothing
seed_value(x::Real) = round(Int, x)

# Run `f` with the random numbers of `seed`, or of the session if there is none
with_seed(f, seed::Nothing) = f()
with_seed(f, seed::Integer) = with_rng(f, seed)

# ============================================================================
# Entry points
# ============================================================================

"""
    run_simulation(path, code_model, code_setup, values, nstock, keep, constant_names,
                   method, start, stop, dt, save_kind, save_value, seed)

Run a model once, as sdbuildR's `simulate()` does, and write the results to the
binary file `path`: the save times, the number of values of each constant in
`constant_names`, their values, the initial values, whether each kept variable is
a number, and the results (save times x the stocks, then the variables `keep`,
indices into those the model function records). Returns warnings.

`values` holds the values the setup function reads (see the top of this file).
`save_kind` is "all", "by", "times" or "length", with `save_value` the interval,
the times or the number of times. `seed` is `nothing` for the session's random
numbers.

The arguments are positional and of any type (R passes a vector of length 1 as a
number, and NULL as `nothing`), so that this function is compiled once, when the
package is precompiled.
"""
function run_simulation(path, code_model, code_setup, values, nstock, keep, constant_names,
                        method, start, stop, dt, save_kind, save_value, seed)
    @nospecialize
    run = prepare_run(String(code_model), String(code_setup), round(Int, nstock), ints(keep),
        String(method), Float64(start), Float64(stop), Float64(dt), String(save_kind),
        floats(save_value))
    return in_newest_world(simulate_to_file, String(path), run, floats(values),
        symbols(constant_names), seed_value(seed))::Vector{String}
end

# Evaluate the code of a model (if it is new) and collect what its runs share
function prepare_run(code_model::String, code_setup::String, nstock::Int, keep::Vector{Int},
                     method::String, start::Float64, stop::Float64, dt::Float64,
                     save_kind::String, save_value::Vector{Float64})
    s = run_settings(method, start, stop, dt, save_kind, save_value)
    m = model_code(code_model)
    setup = setup_function(m, code_setup)
    return Run(m, setup, s, nstock, keep)
end

function simulate_to_file(path::String, run::Run, values::Vector{Float64}, names::Vector{Symbol},
                          seed::Union{Nothing,Int})
    out = Matrix{Float64}(undef, length(run.s.save_t), run.nstock + length(run.keep))
    res = with_seed(() -> run_once!(out, run, values, names), seed)
    open(path, "w") do io
        write_block(io, run.s.save_t)
        write_block(io, res.lens)
        write_block(io, res.cvals)
        write_block(io, res.u0)
        write_block(io, res.numeric)
        write_block(io, out)
    end
    res.stopped === nothing && return String[]
    t, why = res.stopped
    return ["The solver stopped early, after t = $(show_time(t)): $(why)."]
end

"""
    run_ensemble(path, code_model, code_setup, values, n_conditions, n, nstock, keep,
                 constant_names, method, start, stop, dt, save_kind, save_value, seed,
                 save_sims, stats, quantiles)

Run a model `n` times per condition, as sdbuildR's `ensemble()` does. `values` is
a matrix of the values per condition (by column), flattened. Run `r` of all
`n * n_conditions` uses the random numbers of `seed + r - 1`, so that the first
run is the run of `simulate()`, and the results do not depend on the number of
threads. The other arguments are those of `run_simulation()`.

Writes to the binary file `path`: the save times, the number of values of each
constant, whether each kept variable is a number, then per condition the
statistics of the results (save times x columns, by statistic) and, with
`save_sims`, the results of its runs; then the constants and initial values per
run, their statistics per condition, and the runs that failed. Returns warnings.

A run that fails (throws an error) is NaN in the results and left out of the
statistics, as R's ensembles leave it out; only if every run fails is it an error.
"""
function run_ensemble(path, code_model, code_setup, values, n_conditions, n, nstock, keep,
                      constant_names, method, start, stop, dt, save_kind, save_value, seed,
                      save_sims, stats, quantiles)
    @nospecialize
    run = prepare_run(String(code_model), String(code_setup), round(Int, nstock), ints(keep),
        String(method), Float64(start), Float64(stop), Float64(dt), String(save_kind),
        floats(save_value))
    vals = floats(values)
    ncond = round(Int, n_conditions)
    vals = reshape(vals, length(vals) ÷ ncond, ncond)
    return in_newest_world(ensemble_to_file, String(path), run, vals, round(Int, n),
        symbols(constant_names), seed_value(seed), Bool(save_sims), strings(stats),
        floats(quantiles))::Vector{String}
end

# The runs of an ensemble, and what they have given so far. Run r of all is run i
# of condition c, r = (c - 1) * n + i, and its results go to runs[:, :, i] while
# condition c is run.
struct Ensemble
    run::Run
    vals::Matrix{Float64}
    n::Int
    names::Vector{Symbol}
    first_seed::Int
    lens::Vector{Int}
    runs::Array{Float64,3}
    consts::Matrix{Float64}
    inits::Matrix{Float64}
    stopped::Vector{Union{Nothing,Tuple{Float64,String}}}
    failed::Vector{Any}
end

# Run r, with the random numbers of first_seed + r - 1
function run_number(out::Matrix{Float64}, run::Run, vals::Matrix{Float64}, n::Int,
                    names::Vector{Symbol}, first_seed::Int, r::Int)
    values = vals[:, cld(r, n)]
    return with_seed(() -> run_once!(out, run, values, names), first_seed + r - 1)
end

# Keep the results of run r, run i of its condition
function keep!(e::Ensemble, r::Int, i::Int, out::Matrix{Float64}, res::RunResult)
    e.runs[:, :, i] = out
    e.consts[:, r] = res.cvals
    e.inits[:, r] = res.u0
    e.stopped[r] = res.stopped
    return nothing
end

# Run i of condition c
function run!(e::Ensemble, c::Int, i::Int)
    r = (c - 1) * e.n + i
    out = Matrix{Float64}(undef, size(e.runs, 1), size(e.runs, 2))
    try
        res = run_number(out, e.run, e.vals, e.n, e.names, e.first_seed, r)
        res.lens == e.lens || error("its constants have another number of values than in the other runs")
        keep!(e, r, i, out, res)
    catch err
        e.failed[r] = err
        e.runs[:, :, i] .= NaN
    end
    return nothing
end

# The message of the error of run r
failure(e::Ensemble, r::Int) = sprint(showerror, e.failed[r])

# Run r as R numbers it: simulation i of condition c
function which_sim(r::Int, n::Int, ncond::Int)
    i = (r - 1) % n + 1
    return ncond == 1 ? "simulation $(i)" : "simulation $(i) of condition $((r - 1) ÷ n + 1)"
end

function ensemble_to_file(path::String, run::Run, vals::Matrix{Float64}, n::Int,
                          names::Vector{Symbol}, seed::Union{Nothing,Int}, save_sims::Bool,
                          stats::Vector{String}, quantiles::Vector{Float64})
    ncond = size(vals, 2)
    nruns = n * ncond
    nt = length(run.s.save_t)
    ncol = run.nstock + length(run.keep)
    first_seed = seed === nothing ? Int(rand(UInt32)) : seed

    # Runs on their own until one succeeds: the first compiles the model's
    # functions, which is better not done on several threads at once, and gives the
    # number of values of the constants
    failed = Vector{Any}(nothing, nruns)
    first_out = Matrix{Float64}(undef, nt, ncol)
    r0 = 0
    res = nothing
    for r in 1:nruns
        try
            res = run_number(first_out, run, vals, n, names, first_seed, r)
            r0 = r
            break
        catch err
            failed[r] = err
        end
    end
    r0 == 0 && error("All $(nruns) simulations failed. First error: $(sprint(showerror, failed[1]))")

    e = Ensemble(run, vals, n, names, first_seed, res.lens, fill(NaN, nt, ncol, n),
        fill(NaN, length(res.cvals), nruns), fill(NaN, run.nstock, nruns),
        Vector{Union{Nothing,Tuple{Float64,String}}}(nothing, nruns), failed)

    open(path, "w") do io
        write_block(io, run.s.save_t)
        write_block(io, e.lens)
        write_block(io, res.numeric)
        for c in 1:ncond
            # The runs of this condition up to r0 have run already
            todo = Int[]
            for i in 1:n
                r = (c - 1) * n + i
                if r == r0
                    keep!(e, r, i, first_out, res)
                elseif r < r0
                    e.runs[:, :, i] .= NaN
                else
                    push!(todo, i)
                end
            end
            if Threads.nthreads() > 1
                Threads.@threads for i in todo
                    run!(e, c, i)
                end
            else
                for i in todo
                    run!(e, c, i)
                end
            end
            ok = [i for i in 1:n if isnothing(failed[(c - 1) * n + i])]
            write_block(io, summarise(reshape(e.runs, nt * ncol, n)[:, ok], stats, quantiles))
            save_sims && write_block(io, e.runs)
        end
        write_block(io, e.consts)
        write_block(io, e.inits)
        for c in 1:ncond
            ok = [r for r in (c - 1) * n + 1:c * n if isnothing(failed[r])]
            write_block(io, summarise(e.consts[:, ok], stats, quantiles))
            write_block(io, summarise(e.inits[:, ok], stats, quantiles))
        end
        write_block(io, Float64[r for r in 1:nruns if !isnothing(failed[r])])
    end

    warnings = String[]
    nfailed = count(!isnothing, failed)
    if nfailed > 0
        r = findfirst(!isnothing, failed)
        push!(warnings, "$(nfailed)/$(nruns) simulations failed.\nFirst error ($(which_sim(r, n, ncond))): $(failure(e, r))")
    end
    nstopped = count(!isnothing, e.stopped)
    if nstopped > 0
        r = findfirst(!isnothing, e.stopped)
        t, why = e.stopped[r]
        push!(warnings, "The solver stopped early in $(nstopped)/$(nruns) simulations.\nFirst ($(which_sim(r, n, ncond))): after t = $(show_time(t)): $(why).")
    end
    return warnings
end
