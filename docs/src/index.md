# WildlifeEpidemiology.jl

**`WildlifeEpidemiology.jl`** is a wildlife disease ecology and epidemiological modelling
package in the `ecorecipes` Julia 1.13 ecosystem.

## Overview

- **Thermal Performance Curves (TPCs), thermal mismatch & climate-driven $R_0(T)$**
  (Brière et al. 1999; Schoolfield et al. 1981; Mordecai et al. 2013, 2017):
  [`BriereTPC`](@ref), [`QuadraticTPC`](@ref), [`GaussianTPC`](@ref),
  [`SharpeSchoolfieldTPC`](@ref), [`evaluate_tpc`](@ref), [`tpc_optimum`](@ref),
  [`tpc_thermal_breadth`](@ref), [`tpc_derivative`](@ref), [`thermal_r0_curve`](@ref),
  [`thermal_mismatch`](@ref), and [`thermal_mismatch_curve`](@ref).
- **Next-Generation Matrix, Type-Reproduction & Seasonal Floquet $R_0$** (Diekmann,
  Heesterbeek & Metz 1990; van den Driessche & Watmough 2002; Diekmann, Heesterbeek &
  Roberts 2010; Roberts & Heesterbeek 2003; Bacaër & Guernaoui 2006; Wang & Zhao 2008):
  [`next_generation_matrix`](@ref), [`type_reproduction_number`](@ref),
  [`seasonal_floquet_r0`](@ref), [`critical_vaccination_fraction`](@ref), and
  [`critical_culling_threshold`](@ref).
- **Multi-host, environmental-pool & host–symbiont transmission** (Dobson 2004; Keesing et
  al. 2006; Tien & Earn 2010): [`MultiHostEnvModel`](@ref), [`PulseEvent`](@ref),
  [`multihost_dfe`](@ref), [`multihost_rhs`](@ref), [`simulate_multihost`](@ref),
  [`multihost_ngm`](@ref), [`multihost_floquet_r0`](@ref), [`dilution_effect_sweep`](@ref),
  [`SymbiontHostModel`](@ref), [`symbiont_invasion_r0`](@ref), and
  [`simulate_symbiont_host`](@ref).
- **Macroparasite host–parasite dynamics** (Anderson & May 1978; Dobson & Hudson 1992):
  [`AndersonMayMacroparasiteModel`](@ref), [`macroparasite_r0`](@ref),
  [`macroparasite_thresholds`](@ref), [`macroparasite_burden_distribution`](@ref),
  [`macroparasite_prevalence`](@ref), [`macroparasite_rhs`](@ref), and
  [`simulate_macroparasite`](@ref).
- **Vector-borne & CWD environmental-prion models** (Ross 1911; Macdonald 1957; Miller et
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

## Architecture and ecosystem integration

`WildlifeEpidemiology.jl` includes a built-in fixed-step RK4 integrator for deterministic
compartmental ODEs and an exact seeded continuous-time Gillespie stochastic simulation
algorithm (SSA) for network epidemics. Optional weak-dependency extensions integrate
seamlessly with:

- `ResilienceCore.jl`: `ResilienceCore.linearise` via `ForwardDiff.jacobian` (or optional
  central finite differences `fd_eps` on [`MultiHostEnvModel`](@ref)) on
  [`MultiHostEnvModel`](@ref), [`AndersonMayMacroparasiteModel`](@ref),
  [`RossMacdonaldModel`](@ref), [`CWDPrionModel`](@ref), and [`CoinfectionModel`](@ref),
  plus `derivation_events` and `derivation_ledger`.
- `SciMLBase.jl`: [`epidemic_ode_problem`](@ref) converting all six dynamical models into
  `SciMLBase.ODEProblem`.
- `DecisionAnalysis.jl`: [`disease_decision_problem`](@ref) wrapping
  [`DiseaseManagementProblem`](@ref) into a `DecisionAnalysis.DecisionProblem`.
- `EcologicalMonitoring.jl`: [`sentinel_surveillance_channel`](@ref) constructing an exact
  `EcologicalMonitoring.ObservationChannel` for imperfect-diagnostic sentinel surveillance,
  freedom-from-disease inference, and EVSI.

```@docs
WildlifeEpidemiology
```
