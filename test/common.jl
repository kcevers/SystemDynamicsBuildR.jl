# What the tests of run.jl share: models in the code sdbuildR sends (see the top of
# src/run.jl), and a reader of the results file. A file of its own, so that a test
# in another Julia process can use them too.

# The blocks of a results file: the number of values, then the values (see
# write_block() in src/run.jl), as R reads them
function read_blocks(bytes::Vector{UInt8})
    x = collect(reinterpret(Float64, bytes))
    blocks = Vector{Vector{Float64}}()
    i = 1
    while i <= length(x)
        n = Int(x[i])
        push!(blocks, x[(i + 1):(i + n)])
        i += n + 1
    end
    return blocks
end

read_blocks(path::AbstractString) = read_blocks(read(path))

# Exponential decay: one stock, a flow and an auxiliary recorded, and constants of
# each kind (a number, a vector, a lookup). Its values are k and the initial S.
const DECAY_MODEL = """
function sdbuildR_ode!(dSdt, current_state, sdbuildR_constants, t, dt, times, sdbuildR_recorder)
    (; k, weights, lookup) = sdbuildR_constants
    S = current_state[1]
    outflow = k * S
    doubled = 2 * S
    dSdt[1] = -outflow
    SystemDynamicsBuildR.record!(sdbuildR_recorder, t, current_state, (outflow, doubled))
    return nothing
end
"""

const DECAY_SETUP = """
(t, dt, times, sdbuildR_values) -> begin
    k = sdbuildR_values[1]
    S = sdbuildR_values[2]
    weights = [1.0, 2.0, 3.0]
    lookup = itp([0.0, 1.0], [0.0, 1.0])
    return (k = k, weights = weights, lookup = lookup), Float64[S]
end
"""

const DECAY_NAMES = ["k", "weights", "lookup"]

# A stock that grows by a random number: tells which random numbers a step used
const NOISE_MODEL = """
function sdbuildR_ode!(dSdt, current_state, sdbuildR_constants, t, dt, times, sdbuildR_recorder)
    noise = rand()
    dSdt[1] = noise
    SystemDynamicsBuildR.record!(sdbuildR_recorder, t, current_state, (noise,))
    return nothing
end
"""

const NOISE_SETUP = "(t, dt, times, sdbuildR_values) -> (NamedTuple(), Float64[0.0])"

# dS/dt = S^2 from S = 1: S = 1 / (1 - t), infinite at t = 1. Records nothing, as
# a model without auxiliaries and flows.
const BLOWUP_MODEL = """
function sdbuildR_ode!(dSdt, current_state, sdbuildR_constants, t, dt, times, sdbuildR_recorder)
    S = current_state[1]
    dSdt[1] = S^2
    return nothing
end
"""

const BLOWUP_SETUP = "(t, dt, times, sdbuildR_values) -> (NamedTuple(), Float64[1.0])"

# The ensemble of the test that the results do not depend on the number of threads
run_noise_ensemble(path) = SystemDynamicsBuildR.run_ensemble(path, NOISE_MODEL, NOISE_SETUP,
    nothing, 2, 40, 1, 1, nothing, "RK4()", 0.0, 1.0, 0.1, "all", nothing, 3.0, true,
    ["mean", "sd"], [0.1, 0.9])
