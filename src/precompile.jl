# precompile.jl
#
# PrecompileTools workload. Included last from SystemDynamicsBuildR.jl, so it runs in
# this package's namespace and the code it compiles is stored in this package's
# pkgimage.
#
# It runs a small model with every solver sdbuildR offers, through run_simulation()
# and run_ensemble(), with arguments as R passes them. Every model function is
# wrapped to the same type (see run.jl), so the solvers compiled here serve every
# model: without this workload, the first run of each solver in a session took
# seconds. Only the model's own functions are compiled when a model is first run.
#
# A solver left out here is compiled at its first use in every session, so every
# solver in SOLVERS (run.jl) is run.

using PrecompileTools

# A model as sdbuildR translates it (see the top of run.jl)
const _PC_CODE_MODEL = """
function sdbuildR_ode!(dSdt, current_state, sdbuildR_constants, t, dt, times, sdbuildR_recorder)
    (; birth_rate, death_rate) = sdbuildR_constants
    predator = current_state[1]
    prey = current_state[2]
    births = birth_rate * prey
    deaths = death_rate * prey * predator
    dSdt[1] = 0.1 * deaths - 0.4 * predator
    dSdt[2] = births - deaths
    SystemDynamicsBuildR.record!(sdbuildR_recorder, t, current_state, (births, deaths))
    return nothing
end
"""

const _PC_CODE_SETUP = """
(t, dt, times, sdbuildR_values) -> begin
    birth_rate = sdbuildR_values[1]
    death_rate = sdbuildR_values[2]
    predator = 5.0
    prey = 10.0
    return (birth_rate = birth_rate, death_rate = death_rate), Float64[predator, prey]
end
"""

"""
    _pc_workload()

Run the precompilation workload and return what it wrote, for the tests.

The body is a function rather than code inside `@compile_workload`, which only runs
while the package is being precompiled: the tests call it, so a workload that no
longer runs fails a test instead of silently compiling nothing.
"""
function _pc_workload()
    path = tempname()
    out = Dict{String,Any}()
    constant_names = ["birth_rate", "death_rate"]
    stats = collect(STATISTICS)
    WORKLOAD_MODULE[] = ccall(:jl_generating_output, Cint, ()) == 1 ? (@__MODULE__) : nothing
    try
        # Arguments as R passes them: numbers as Float64, a vector of length 1 as a
        # number, an integer vector as Vector{Int}, NULL as nothing
        for method in sort!(collect(keys(SOLVERS)))
            warnings = run_simulation(path, _PC_CODE_MODEL, _PC_CODE_SETUP, [1.1, 0.4], 2.0,
                [1, 2], constant_names, method, 0.0, 1.0, 0.1, "all", nothing, 1.0)
            out[method] = (warnings = warnings, file = read(path))
        end
        warnings = run_simulation(path, _PC_CODE_MODEL, _PC_CODE_SETUP, [1.1, 0.4], 2.0, 1,
            "birth_rate", "RK4()", 0.0, 1.0, 0.1, "by", 0.5, nothing)
        out["one variable"] = (warnings = warnings, file = read(path))
        warnings = run_simulation(path, _PC_CODE_MODEL, _PC_CODE_SETUP, [1.1, 0.4], 2.0, nothing,
            nothing, "RK4()", 0.0, 1.0, 0.1, "times", [0.0, 0.5], nothing)
        out["stocks only"] = (warnings = warnings, file = read(path))
        warnings = run_ensemble(path, _PC_CODE_MODEL, _PC_CODE_SETUP, [1.1, 0.4, 1.2, 0.4], 2.0,
            2.0, 2.0, [1, 2], constant_names, "RK4()", 0.0, 1.0, 0.1, "length", 3.0, 1.0, true,
            stats, [0.025, 0.975])
        out["ensemble"] = (warnings = warnings, file = read(path))
        warnings = run_ensemble(path, _PC_CODE_MODEL, _PC_CODE_SETUP, [1.1, 0.4], 1, 2, 2.0,
            Int[], constant_names, "Euler()", 0.0, 1.0, 0.1, "all", nothing, nothing, false,
            "mean", 0.5)
        out["ensemble, stocks only"] = (warnings = warnings, file = read(path))
    finally
        WORKLOAD_MODULE[] = nothing
        rm(path; force = true)
        empty!(MODELS)
    end
    return out
end

@compile_workload begin
    _pc_workload()
end
