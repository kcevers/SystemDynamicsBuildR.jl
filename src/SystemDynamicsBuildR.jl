"""
    SystemDynamicsBuildR

The Julia side of the R package sdbuildR: the functions that the Julia
translation of model equations calls, and the engine that runs the models R sends
(`run_simulation()` and `run_ensemble()` in run.jl). Not intended for standalone
use.
"""
module SystemDynamicsBuildR

# The translated equations name these modules (e.g. Distributions.Normal). Models
# are evaluated in modules that bind them (see model_module()).
import Distributions, LinearAlgebra, Random, SpecialFunctions, Statistics, StatsBase
import Logging

include("custom_func.jl")
using .custom_func

include("r_functions.jl")
include("run.jl")

export itp, make_ramp, make_step, make_pulse, make_seasonal
export round_IM, logit, expit, logistic, hill, ricker, r_min, r_max, r_diff
export r_as_logical, r_grep, r_rbind, r_upper_tri, r_lower_tri
export r_na_omit, r_range, r_match, r_sort
export r_rowsums, r_colsums, r_rowmeans, r_colmeans, r_cummax, r_cummin, r_rep
export nonnegative, rbool, rdist, with_rng
export indexof, contains_IM, round_
export is_function_or_interp, ⊕, ⊘
export r_nan, r_sqrt, r_log, r_log2, r_log10, r_log1p, r_asin, r_acos, r_acosh, r_atanh, r_pow
export r_gamma, r_lgamma, r_beta, r_lbeta, r_factorial, r_lfactorial, r_isint, r_choose
export r_na_lookup

"""
    bifurcations(...)

Bifurcations of a model, for `bifurcations()` in sdbuildR. The method is in
ext/BifurcationsExt.jl, which Julia loads once BifurcationKit is loaded.
"""
function bifurcations end

# Must come last: the workload runs the code above.
include("precompile.jl")

end
