# WildlifeEpidemiology.jl

Wildlife disease ecology and epidemiological modelling in Julia 1.13: thermal performance
curves, thermal mismatch, and climate-driven $R_0(T)$, Next-Generation Matrix /
type-reproduction / seasonal Floquet $R_0$, multi-host, environmental-pool, and
host–symbiont probiotic biocontrol transmission, Anderson–May macroparasite dynamics,
Ross–Macdonald vector-borne and Chronic Wasting Disease (CWD) environmental-prion models,
two-pathogen coinfection, contact-network ODE & Gillespie SSA epidemics, and a SciML ODE
bridge.

## Features

- **Thermal Performance Curves (TPCs), thermal mismatch & climate-driven $R_0(T)$**
  (Brière et al. 1999; Schoolfield et al. 1981; Mordecai et al. 2013, 2017): `BriereTPC`,
  `QuadraticTPC`, `GaussianTPC`, `SharpeSchoolfieldTPC`, exact analytical `tpc_optimum`,
  `tpc_thermal_breadth`, `ForwardDiff`-based `tpc_derivative`, `thermal_r0_curve`,
  `thermal_mismatch`, and `thermal_mismatch_curve`.
- **Next-Generation Matrix, Type-Reproduction & Seasonal Floquet $R_0$** (Diekmann,
  Heesterbeek & Metz 1990; van den Driessche & Watmough 2002; Diekmann, Heesterbeek &
  Roberts 2010; Roberts & Heesterbeek 2003; Bacaër & Guernaoui 2006; Wang & Zhao 2008):
  `next_generation_matrix`, `type_reproduction_number`, `seasonal_floquet_r0`,
  `critical_vaccination_fraction`, and `critical_culling_threshold`.
- **Multi-host, environmental-pool & host–symbiont transmission** (Dobson 2004; Keesing et
  al. 2006; Tien & Earn 2010): `MultiHostEnvModel` (arbitrary $m$ host species,
  `:SIR`/`:SEIR`/`:SIRS`, density- vs. frequency-dependent transmission, environmental
  shedding/decay pool $W$, `PulseEvent` interventions), `simulate_multihost`,
  `multihost_ngm`, `multihost_floquet_r0`, `dilution_effect_sweep`, plus protective
  microbiome / probiotic biocontrol via `SymbiontHostModel`, `symbiont_invasion_r0`, and
  `simulate_symbiont_host`.
- **Macroparasite dynamics** (Anderson & May 1978; Dobson & Hudson 1992):
  `AndersonMayMacroparasiteModel` (2D `(H, M)` and 3D `(H, M, L)` negative-binomial
  aggregation $k$, parasite-induced mortality $\alpha$, fecundity reduction $\delta$),
  exact `macroparasite_r0`, `macroparasite_thresholds`, `macroparasite_burden_distribution`,
  and `simulate_macroparasite`.
- **Vector-borne & CWD environmental-prion dynamics** (Ross 1911; Macdonald 1957; Miller et
  al. 2006; Almberg et al. 2011): single/multi-host `RossMacdonaldModel`
  (`vectorial_capacity`, `ross_macdonald_r0`, `ross_macdonald_ngm`,
  `ross_macdonald_at_temperature`, `simulate_ross_macdonald`) and `CWDPrionModel`
  (`cwd_dfe`, `cwd_ngm`, `simulate_cwd`).
- **Two-pathogen coinfection & contact-network epidemics**: `CoinfectionModel` (`:SIS` and
  `:SIR` with cross-immunity/facilitation $\sigma_{12}, \sigma_{21}$, mortality synergy,
  `coinfection_r0`, `coinfection_resident_equilibrium`, exact `coinfection_invasion_r0`,
  and `simulate_coinfection`) and `NetworkEpidemicModel` (`Graphs.jl` contact graphs,
  spectral threshold `network_epidemic_threshold`, NIMFA ODEs `simulate_network_ode`, and
  exact seeded continuous-time Gillespie SSA `simulate_network_ssa`).
- **Disease management interventions & ecosystem extensions (weak dependencies)**:
  `VaccinationAction`, `CullingAction`, `BiosecurityAction`, `TreatmentAction`,
  `CompositeDiseaseAction`, `DiseaseManagementProblem`, and optional extensions for
  `ResilienceCore.jl` (`linearise`, `derivation_events`, `derivation_ledger`),
  `SciMLBase.jl` (`epidemic_ode_problem` lowering all six compartmental/network models to
  `SciMLBase.ODEProblem`), `DecisionAnalysis.jl` (`disease_decision_problem`), and
  `EcologicalMonitoring.jl` (`sentinel_surveillance_channel`).

## Quick start

```julia
using WildlifeEpidemiology

# Multi-host NGM, Roberts-Heesterbeek type-reproduction & dilution effect
mh = MultiHostEnvModel(;
    species_names=[:mouse, :opossum],
    transmission_mode=:frequency,
    beta=[0.95 0.04; 0.12 0.02],
    gamma=[0.30, 0.30],
    N0=[50.0, 40.0],
)
ngm = multihost_ngm(mh)
tr_mouse = type_reproduction_number(ngm, :mouse)
sweep = dilution_effect_sweep(mh, :opossum, 0.0:20.0:160.0)

# Anderson & May (1978) macroparasite regulation
am = AndersonMayMacroparasiteModel(;
    a=1.5, b=0.5, alpha=0.02, lambda=8.0, mu=0.8, gamma=5.0, beta=0.05, k=0.8
)
th = macroparasite_thresholds(am)
sim_am = simulate_macroparasite(am; tspan=(0.0, 50.0), dt=0.01)

# Mordecai climate-driven thermal R_0(T)
curve = thermal_r0_curve(
    12.0:0.5:38.0;
    a=BriereTPC(2.02e-4, 13.35, 40.08),
    bc=QuadraticTPC(8.49e-4, 17.05, 35.83),
    pdr=BriereTPC(6.65e-5, 10.68, 45.90),
    lifespan=QuadraticTPC(1.48e-1, 9.16, 37.73),
    EFD=BriereTPC(8.56e-3, 14.58, 34.61),
    pEA=QuadraticTPC(5.99e-3, 13.56, 38.29),
    MDR=BriereTPC(7.86e-5, 11.36, 39.17),
    density_scale=0.02,
    r_h=0.14,
)
```

## Case studies and validation

Four rendered Quarto case studies live under `vignettes/` and are synced into the
Documenter manual (`docs/src/tutorials/`):

1. `01_ecology_multihost_ngm_and_dilution_effect`: Roberts & Heesterbeek (2003)
   type-reproduction targeting, Keesing et al. (2006) dilution vs. amplification sweep, and
   Bacaër & Guernaoui (2006) seasonal Floquet $R_0$ vs. time averaging.
2. `02_ecology_anderson_may_macroparasite_and_mordecai_thermal`: Anderson & May (1978) /
   Dobson & Hudson (1992) negative-binomial macroparasite regulation and Mordecai et al.
   (2013, 2017) climate-driven thermal $R_0(T)$ curves across +2 °C / +4 °C warming.
3. `03_ecology_cwd_prion_network_and_management_decisions`: Almberg et al. (2011) CWD
   environmental-prion persistence and contact-network Gillespie SSA outbreaks wired live
   into `ResilienceCore.linearise`, `EcologicalMonitoring.ObservationChannel` sentinel
   surveillance, and `DecisionAnalysis.DecisionProblem` EVSI management evaluation.
4. `04_coinfection_vector_symbiont_and_thermal`: two-pathogen coinfection invasion
   thresholds, multi-host Ross–Macdonald vector-borne NGM and elasticities, host–symbiont
   probiotic biocontrol under pathogen–probiotic thermal mismatch, and the `SciMLBase`
   `epidemic_ode_problem` bridge.

Cross-language validation against R `rTPC 1.1.0`, R `deSolve 1.42`, R `igraph 2.3.4`, and
Python `numpy 2.0.2` / `scipy 1.13.1` is documented in
[validation/README.md](validation/README.md).
