using Test
using SystemDynamicsBuildR

@testset "SystemDynamicsBuildR tests" begin
    include("test_custom_func.jl")
    include("test_with_rng.jl")
    include("test_r_functions.jl")
    include("test_run.jl")
    include("test_dependencies.jl")
    include("test_precompile.jl")
    include("test_bifurcations.jl")
end;
