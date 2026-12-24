# r_functions.jl
#
# R versions of functions that Julia defines differently. sdbuildR translates
# model equations from R to Julia and calls these in place of the Julia
# functions, so that a model gives the same results in Julia as in R.

# ============================================================================
# NaN outside the domain, as R gives, where Julia throws a DomainError
# ============================================================================

"""
    r_nan(x)

NaN of the floating-point type of `x`.
"""
r_nan(x) = oftype(float(x), NaN)

"""
    r_sqrt(x)

Square root, NaN for negative `x` as in R (Julia's `sqrt` throws a DomainError).
"""
r_sqrt(x::Real) = x < zero(x) ? r_nan(x) : sqrt(x)

"""
    r_log(x)
    r_log(x, base)

Logarithm, NaN for negative `x` as in R. As in R, the base comes second
(Julia's `log(b, x)` takes it first).
"""
r_log(x::Real) = x < zero(x) ? r_nan(x) : log(x)
r_log(x::Real, base::Real) = r_log(x) / r_log(base)

"""
    r_log2(x)

Base-2 logarithm, NaN for negative `x` as in R.
"""
r_log2(x::Real) = x < zero(x) ? r_nan(x) : log2(x)

"""
    r_log10(x)

Base-10 logarithm, NaN for negative `x` as in R.
"""
r_log10(x::Real) = x < zero(x) ? r_nan(x) : log10(x)

"""
    r_log1p(x)

`log(1 + x)`, NaN for `x < -1` as in R.
"""
r_log1p(x::Real) = x < -one(x) ? r_nan(x) : log1p(x)

"""
    r_asin(x)

Inverse sine, NaN outside [-1, 1] as in R.
"""
r_asin(x::Real) = abs(x) > one(x) ? r_nan(x) : asin(x)

"""
    r_acos(x)

Inverse cosine, NaN outside [-1, 1] as in R.
"""
r_acos(x::Real) = abs(x) > one(x) ? r_nan(x) : acos(x)

"""
    r_acosh(x)

Inverse hyperbolic cosine, NaN below 1 as in R.
"""
r_acosh(x::Real) = x < one(x) ? r_nan(x) : acosh(x)

"""
    r_atanh(x)

Inverse hyperbolic tangent, NaN outside [-1, 1] as in R.
"""
r_atanh(x::Real) = abs(x) > one(x) ? r_nan(x) : atanh(x)

"""
    r_pow(x, y)

`x^y`, NaN for a negative `x` to a power that is not a whole number (infinite
powers included), as in R.
"""
r_pow(x::Real, y::Real) = x < zero(x) && !isinteger(y) ? r_nan(x) : float(x)^y

# ============================================================================
# Gamma and beta functions, with R's values at the poles
# ============================================================================

# Zero and the negative whole numbers, where the gamma function has its poles
_gamma_pole(x::Real) = x <= zero(x) && isinteger(x)

"""
    r_gamma(x)

The gamma function as R's `gamma()`: NaN at zero and the negative whole numbers.
"""
r_gamma(x::Real) = _gamma_pole(x) || x == -Inf ? r_nan(x) : SpecialFunctions.gamma(float(x))

"""
    r_lgamma(x)

The logarithm of the absolute value of the gamma function, as R's `lgamma()`:
Inf at zero and the negative whole numbers.
"""
function r_lgamma(x::Real)
    (_gamma_pole(x) || isinf(x)) && return oftype(float(x), Inf)
    return first(SpecialFunctions.logabsgamma(float(x)))
end

"""
    r_beta(a, b)

The beta function as R's `beta()`: NaN for a negative `a` or `b`.
"""
r_beta(a::Real, b::Real) = a < zero(a) || b < zero(b) ? r_nan(a * b) : SpecialFunctions.beta(float(a), float(b))

"""
    r_lbeta(a, b)

The logarithm of the beta function as R's `lbeta()`: NaN for a negative `a` or `b`.
"""
r_lbeta(a::Real, b::Real) = a < zero(a) || b < zero(b) ? r_nan(a * b) : SpecialFunctions.logbeta(float(a), float(b))

"""
    r_factorial(x)

`gamma(x + 1)`, as R's `factorial()`: it takes any number, where Julia's
`factorial()` takes only whole numbers.
"""
r_factorial(x::Real) = r_gamma(x + one(x))

"""
    r_lfactorial(x)

`lgamma(x + 1)`, as R's `lfactorial()`.
"""
r_lfactorial(x::Real) = r_lgamma(x + one(x))

# ============================================================================
# Binomial coefficients
# ============================================================================

"""
    r_isint(x)

Whether `x` is a whole number up to R's tolerance in `choose()`.
"""
r_isint(x) = abs(x - round(x)) <= 1e-7 * max(1, abs(x))

"""
    r_choose(n, k)

Binomial coefficient as R's `choose()`: `n` can be any number, `k` is rounded,
and the result is a whole number when `n` is (Julia's `binomial()` takes only
integers).
"""
function r_choose(n::Real, k::Real)
    k = round(k)
    if n >= 0 && r_isint(n) && n - k < k
        k = round(n - k)
    end
    k < 0 && return zero(float(n))
    r = one(float(n))
    for j in 1:Int(k)
        r *= (n - j + 1) / j
    end
    return r_isint(n) ? round(r) : r
end

# ============================================================================
# Lookups
# ============================================================================

"""
    r_na_lookup(x, y; method = "linear")

A lookup that is NaN outside its points, where R's `approxfun(rule = 1)` gives
NA. (`itp()`'s own "NA" extrapolation gives `missing`, which the saved results
cannot hold, and none above the last point when the interpolation is constant.)
"""
function r_na_lookup(x, y; method = "linear")
    f = itp(x, y; method = method, extrapolation = "nearest")
    lo, hi = extrema(x)
    g(v::Number) = v < lo || v > hi ? oftype(float(v), NaN) : f(v)
    g(v::AbstractArray) = g.(v)
    return g
end
