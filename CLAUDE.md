# WildlifeEpidemiology.jl

Wildlife disease ecology and epidemiological modelling in Julia 1.13: thermal performance
curves and climate-driven $R_0(T)$, Next-Generation Matrix / Roberts–Heesterbeek
type-reproduction / Bacaër–Guernaoui seasonal Floquet $R_0$, multi-host & environmental-pool
compartmental models, Anderson & May (1978) macroparasite dynamics, Ross–Macdonald
vector-borne and Chronic Wasting Disease (CWD) environmental-prion dynamics, two-pathogen
coinfection, and contact-network NIMFA ODE / Gillespie SSA epidemics.

## Place in the ecosystem

`WildlifeEpidemiology.jl` is the Catlab-free core wildlife epidemiology layer of the
`ecorecipes` ecosystem (ADR 0009):

- **Hard `[deps]`**: `Distributions`, `EcologicalInterfaces` (via `[sources]` GitHub URL),
  `ForwardDiff`, `Graphs`, `SpecialFunctions`, `Tables`, and Julia standard libraries
  (`LinearAlgebra`, `Logging`, `Random`, `Statistics`).
- **Solver-free core**: built-in fixed-step RK4 integrates all ODE models and direct-method
  continuous-time Gillespie SSA simulates contact-network outbreaks without requiring
  `OrdinaryDiffEq` or `JumpProcesses` in `[deps]`.
- **Weak-dependency extensions (`ext/`)**:
  - `ResilienceCore` → `WildlifeEpidemiologyResilienceCoreExt` (`ResilienceCore.linearise`
    via `ForwardDiff.jacobian` on `MultiHostEnvModel`, `AndersonMayMacroparasiteModel`,
    `RossMacdonaldModel`, `CWDPrionModel`, and `CoinfectionModel`, plus
    `derivation_events` / `derivation_ledger`).
  - `SciMLBase` → `WildlifeEpidemiologySciMLBaseExt` (`epidemic_ode_problem` converting all
    six dynamical models into `SciMLBase.ODEProblem`).
  - `DecisionAnalysis` → `WildlifeEpidemiologyDecisionAnalysisExt`
    (`disease_decision_problem` wrapping `DiseaseManagementProblem` into
    `DecisionAnalysis.DecisionProblem`).
  - `EcologicalMonitoring` → `WildlifeEpidemiologyEcologicalMonitoringExt`
    (`sentinel_surveillance_channel` constructing exact `ObservationChannel`s for imperfect
    diagnostic surveillance, freedom-from-disease inference, and EVSI).
- **Zero precompilation method overwrites**: public extension stubs dispatch via
  `Base.get_extension(WildlifeEpidemiology, ...)` and throw
  `MissingEpidemiologyExtensionError` when the weakdep is unloaded.

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: zero `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`. Never define or export `:compose`,
  `:otimes`, `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, `:regrets`,
  or `:ConvergenceError` (enforced by `test/test_docstrings.jl`).
- **Keep every `[sources]` entry a GitHub URL** (except `{path = ".."}` in `docs/` and
  `vignettes/` for the package itself).
- **Immutability**: every model, NGM, simulation result, and action struct is immutable and
  defensively copies caller arrays on construction.
- **Exact epidemiological invariants (`test/test_algebraic_laws.jl`)**:
  - Positive-cone NGM splitting: `F >= 0`, `V⁻¹ >= 0`, exact Perron–Frobenius threshold
    equivalence `R_0 < 1 ⟺ s(F - V) < 0`, monotonicity in `F` and inverse monotonicity in
    `V`, and Roberts–Heesterbeek equivalence `T_i > 1 ⟺ R_0 > 1` when untargeted `R_0 < 1`.
  - Exact `ForwardDiff.jacobian` agreement with `F - V` on infected compartments (`< 1e-13`).
  - Exact stoichiometric population conservation (`< 1e-13`) on closed multi-host
    SIR/SEIR/SIRS and closed SIS/SIR coinfection models.
  - Exact autonomous reduction of `seasonal_floquet_r0` to static `next_generation_matrix`
    `R_0` (`< 1e-10`).
  - Compact support and unique interior optimum of `BriereTPC` and `QuadraticTPC`.
- **No `Core.Box` closures**: enforced by `test/test_docstrings.jl`.
- **Typed exceptions (ADR 0013)**: concrete subtypes of `EpidemiologyError`
  (`ThermalDomainError`, `TransmissionDomainError`, `MissingEpidemiologyExtensionError`);
  never define `ConvergenceError` or call bare `error(...)`.

## Cross-language validation

- `validation/epidemiology_reference.R` (R `rTPC 1.1.0`, `deSolve 1.42`, `igraph 2.3.4`,
  `jsonlite 2.0.0`) and `validation/scipy_epidemiology_reference.py` (Python `numpy 2.0.2`,
  `scipy 1.13.1`) write provenance-stamped JSON fixtures to `test/fixtures/validation/`.
- `test/test_validation.jl` reads only those JSON fixtures, keeping `Pkg.test()` 100% pure
  Julia with zero R or Python runtime dependency. Never copy GPL R source code into the
  package (see `validation/README.md`).

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl [--check]
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

`Runic.jl` formatting (`julia +1.13 --project=@runic -m Runic --inplace .`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
Every exported name owned by `WildlifeEpidemiology` has a docstring
(`test/test_docstrings.jl`) and appears in `docs/src/api/*.md` (strict Documenter build).
