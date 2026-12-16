"""
    WildlifeEpidemiology

Wildlife disease ecology and epidemiological modelling package for the `ecorecipes`
Julia 1.13 ecosystem.

Provides:
- **Thermal Performance Curves (TPCs) & climate-driven \$R_0(T)\$** (Brière et al. 1999;
  Schoolfield et al. 1981; Mordecai et al. 2013, 2017): [`BriereTPC`](@ref),
  [`QuadraticTPC`](@ref), [`GaussianTPC`](@ref), [`SharpeSchoolfieldTPC`](@ref),
  [`evaluate_tpc`](@ref), [`tpc_optimum`](@ref), [`tpc_thermal_breadth`](@ref),
  [`tpc_derivative`](@ref), [`thermal_r0_curve`](@ref), [`thermal_mismatch`](@ref), and
  [`thermal_mismatch_curve`](@ref).
- **Next-Generation Matrix, Type-Reproduction & Seasonal Floquet \$R_0\$** (Diekmann,
  Heesterbeek & Roberts 2010; Roberts & Heesterbeek 2003; Bacaër & Guernaoui 2006; Wang &
  Zhao 2008): [`next_generation_matrix`](@ref), [`type_reproduction_number`](@ref),
  [`seasonal_floquet_r0`](@ref), [`critical_vaccination_fraction`](@ref), and
  [`critical_culling_threshold`](@ref).
- **Multi-host, environmental-pool & host–symbiont transmission** (Dobson 2004; Keesing et
  al. 2006; Tien & Earn 2010; Holt 1977): [`MultiHostEnvModel`](@ref) (supporting both
  `:constant` recruitment and `:logistic` + Allee host demography),
  [`MultiHostSimulation`](@ref), [`PulseEvent`](@ref), [`multihost_dfe`](@ref),
  [`multihost_rhs`](@ref), [`simulate_multihost`](@ref), [`multihost_ngm`](@ref),
  [`multihost_floquet_r0`](@ref), [`dilution_effect_sweep`](@ref),
  [`ApparentCompetitionDiagnostic`](@ref), [`apparent_competition_diagnostic`](@ref),
  [`SymbiontHostModel`](@ref), [`SymbiontHostSimulation`](@ref),
  [`simulate_symbiont_host`](@ref), and [`symbiont_invasion_r0`](@ref).
- **Anderson & May (1978) macroparasite host–parasite dynamics**:
  [`AndersonMayMacroparasiteModel`](@ref), [`macroparasite_r0`](@ref),
  [`macroparasite_thresholds`](@ref), [`macroparasite_burden_distribution`](@ref),
  [`macroparasite_prevalence`](@ref), [`macroparasite_rhs`](@ref), and
  [`simulate_macroparasite`](@ref).
- **Vector-borne & CWD environmental-prion dynamics** (Ross 1911; Macdonald 1957; Miller et
  al. 2006; Almberg et al. 2011): [`RossMacdonaldModel`](@ref),
  [`ross_macdonald_at_temperature`](@ref), [`vectorial_capacity`](@ref),
  [`ross_macdonald_r0`](@ref), [`ross_macdonald_ngm`](@ref), [`ross_macdonald_rhs`](@ref),
  [`simulate_ross_macdonald`](@ref), [`CWDPrionModel`](@ref), [`cwd_dfe`](@ref),
  [`cwd_ngm`](@ref), [`cwd_rhs`](@ref), and [`simulate_cwd`](@ref).
- **Two-pathogen coinfection & contact-network epidemics**: [`CoinfectionModel`](@ref),
  [`coinfection_r0`](@ref), [`coinfection_resident_equilibrium`](@ref),
  [`coinfection_invasion_r0`](@ref), [`coinfection_rhs`](@ref),
  [`simulate_coinfection`](@ref), [`NetworkEpidemicModel`](@ref),
  [`network_epidemic_threshold`](@ref), [`network_ode_rhs`](@ref),
  [`simulate_network_ode`](@ref), [`simulate_network_ssa`](@ref), and
  [`simulate_network_ssa_ensemble`](@ref).
- **Disease management interventions & ecosystem extensions**: [`VaccinationAction`](@ref),
  [`CullingAction`](@ref), [`BiosecurityAction`](@ref), [`TreatmentAction`](@ref),
  [`CompositeDiseaseAction`](@ref), [`DiseaseManagementProblem`](@ref),
  [`sentinel_detection_probabilities`](@ref), plus weak-dependency extension entry points
  [`epidemic_ode_problem`](@ref) (`SciMLBase`), [`disease_decision_problem`](@ref)
  (`DecisionAnalysis`), [`sentinel_surveillance_channel`](@ref) (`EcologicalMonitoring`),
  and `ResilienceCore.linearise` / `derivation_events` / `derivation_ledger`
  (`ResilienceCore`).
"""
module WildlifeEpidemiology

using Distributions: NegativeBinomial
using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction, NoIntervention, no_intervention
import EcologicalInterfaces: apply_action, draw_weights, final_abundance, outcome,
    parameter_draws, simulate, species_trajectory, with_parameters
using ForwardDiff: ForwardDiff
using Graphs: AbstractGraph, SimpleGraph, add_edge!, dst, edges, ne, neighbors, nv, src
using LinearAlgebra: Diagonal, I, Symmetric, dot, eigen, eigvals, inv, issuccess, lu, mul!,
    norm
using Logging: @warn
using Random: AbstractRNG, Xoshiro, randexp
using SpecialFunctions: loggamma
using Statistics: mean, std
using Tables: Tables

# Domain exceptions
export EpidemiologyError, ThermalDomainError, TransmissionDomainError,
    MissingEpidemiologyExtensionError

# Thermal performance curves, climate-driven R0(T) & thermal mismatch
export AbstractTPC, BriereTPC, QuadraticTPC, GaussianTPC, SharpeSchoolfieldTPC,
    ThermalR0Curve, evaluate_tpc, tpc_optimum, tpc_thermal_breadth, tpc_derivative,
    thermal_r0_curve, thermal_mismatch, thermal_mismatch_curve

# Next-generation matrix, type-reproduction & seasonal Floquet R0
export NextGenerationMatrix, TypeReproductionResult, SeasonalFloquetResult,
    next_generation_matrix, type_reproduction_number, seasonal_floquet_r0,
    critical_vaccination_fraction, critical_culling_threshold

# Multi-host, environmental-pool, pulsed interventions & host-symbiont transmission
export PulseEvent, MultiHostEnvModel, MultiHostSimulation, DilutionSweepResult,
    ApparentCompetitionDiagnostic,
    multihost_dfe, multihost_rhs, simulate_multihost, multihost_ngm,
    multihost_floquet_r0, dilution_effect_sweep, apparent_competition_diagnostic
export SymbiontHostModel, SymbiontHostSimulation, simulate_symbiont_host,
    symbiont_invasion_r0

# Anderson & May macroparasite dynamics
export AndersonMayMacroparasiteModel, MacroparasiteSimulation,
    macroparasite_r0, macroparasite_thresholds, macroparasite_burden_distribution,
    macroparasite_prevalence, macroparasite_rhs, simulate_macroparasite

# Vector-borne & CWD environmental-prion dynamics
export RossMacdonaldModel, RossMacdonaldSimulation,
    ross_macdonald_at_temperature, vectorial_capacity, ross_macdonald_r0,
    ross_macdonald_ngm, ross_macdonald_rhs, simulate_ross_macdonald
export CWDPrionModel, CWDSimulation, cwd_dfe, cwd_ngm, cwd_rhs, simulate_cwd

# Coinfection & contact-network epidemics
export CoinfectionModel, CoinfectionSimulation,
    coinfection_r0, coinfection_resident_equilibrium, coinfection_invasion_r0,
    coinfection_rhs, simulate_coinfection
export NetworkEpidemicModel, NetworkODESimulation, NetworkSSASimulation,
    network_epidemic_threshold, network_ode_rhs, simulate_network_ode,
    simulate_network_ssa, simulate_network_ssa_ensemble

# Disease management actions, surveillance helper, EcologicalInterfaces & extension entry points
export VaccinationAction, CullingAction, BiosecurityAction, TreatmentAction,
    CompositeDiseaseAction, DiseaseManagementProblem,
    sentinel_detection_probabilities,
    epidemic_ode_problem, disease_decision_problem, sentinel_surveillance_channel
export AbstractEcologicalAction, NoIntervention, no_intervention,
    with_parameters, apply_action, simulate, outcome, parameter_draws, draw_weights,
    species_trajectory, final_abundance

include("errors.jl")
include("rk4.jl")
include("thermal.jl")
include("ngm.jl")
include("multihost.jl")
include("symbiont.jl")
include("macroparasite.jl")
include("vector_prion.jl")
include("coinfection_network.jl")
include("interfaces.jl")

end # module WildlifeEpidemiology
