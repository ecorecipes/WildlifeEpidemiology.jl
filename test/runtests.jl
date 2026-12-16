using Test
using WildlifeEpidemiology
using Distributions
using ForwardDiff
using Graphs
using LinearAlgebra
using Random
using Statistics
using Tables

@testset "WildlifeEpidemiology" begin
    # Must run BEFORE loading weak-dependency packages so MissingEpidemiologyExtensionError
    # stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using DecisionAnalysis: DecisionAnalysis
    using EcologicalMonitoring: EcologicalMonitoring
    using JSON: JSON
    using ResilienceCore: ResilienceCore
    using SciMLBase: SciMLBase

    include("test_thermal.jl")
    include("test_ngm.jl")
    include("test_multihost_macro.jl")
    include("test_hardening.jl")
    include("test_vector_prion_coinf_net.jl")
    include("test_extensions.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_p2_gaps.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
