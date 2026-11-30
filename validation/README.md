# Cross-language validation against R (`rTPC`, `deSolve`, `igraph`) and Python (`numpy`, `scipy`)

Independent numerical cross-validation of `WildlifeEpidemiology.jl` against:

1. **R `rTPC` 1.1.0** (`briere2_1999`, `sharpeschoolhigh_1981`, `gaussian_1987`,
   `quadratic_2008`) across 38 temperatures (`5..42 °C`).
2. **R `deSolve` 1.42** (`ode`, LSODA `rtol = 1e-11, atol = 1e-13`) on eight independent
   dynamical trajectories: 2-host + environmental pool SIRW, Anderson & May (1978) 2D
   stable regulation, Dobson & Hudson (1992) 2D fecundity-reduced oscillations, 3D explicit
   free-living larval macroparasite dynamics, Ross–Macdonald with exponential EIP, Almberg
   et al. (2011) CWD soil-prion baseline and controlled trajectories, and 2-pathogen
   coinfection (`:SIS` facilitation and `:SIR` closed cross-immunity).
3. **R `igraph` 2.3.4** (`make_graph`, `as_adjacency_matrix`, `degree`, `eigen`) on a
   12-node bridged wildlife contact network.
4. **Python `numpy` 2.0.2 / `scipy` 1.13.1** (independent equation-level implementations)
   for Next-Generation Matrices (`K = F V⁻¹`, $R_0$, Perron eigenvectors, elasticities),
   Roberts & Heesterbeek (2003) type-reproduction numbers $T_i$ and $p_c$, Bacaër &
   Guernaoui (2006) seasonal Floquet $R_0$ (`solve_ivp` DOP853 `rtol=1e-12, atol=1e-14` +
   `brentq`), Mordecai et al. (2017) thermal $R_0(T)$ (`minimize_scalar` + `brentq`),
   multi-host Ross–Macdonald vectorial capacity, 2-pathogen coinfection invasion
   $R_{0, 2 \mid 1}$, and Rogan–Gladen (1978) sentinel surveillance likelihoods and Bayesian
   freedom-from-disease posteriors.

The scripts in this directory write provenance-stamped JSON fixtures into
`test/fixtures/validation/`; `test/test_validation.jl` reads only those JSON fixtures so
`Pkg.test()` remains 100% pure Julia with zero R or Python runtime dependency.

**Licence boundary:** R `rTPC`, `deSolve`, and `igraph` are licensed under the GPL, whereas
`WildlifeEpidemiology.jl` is licensed under the MIT licence. Zero R source code is copied
or translated into this repository; only public API numerical outputs are compared through
the fixture JSON files.

## Versions used

- **R**: `R version 4.6.0 (2026-04-24)`, `rTPC` 1.1.0, `deSolve` 1.42, `igraph` 2.3.4,
  `jsonlite` 2.0.0.
- **Python**: Python 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1 (`validation/requirements.txt`).
- **Julia**: Julia 1.13.4, `WildlifeEpidemiology.jl` 0.1.0.

## How to reproduce

From the package root:

```sh
Rscript validation/epidemiology_reference.R
python3 validation/scipy_epidemiology_reference.py
julia +1.13 --project -e 'using Pkg; Pkg.test()'
```

## Results

### 1. R `rTPC 1.1.0` & `igraph 2.3.4` versus `WildlifeEpidemiology.jl`

| Benchmark | Reference package | Max abs. diff | Notes |
|:--|:--|--:|:--|
| Brière-1 (`briere2_1999`, `b = 2`) | R `rTPC 1.1.0` | `5.0e-16` | Mordecai (2017) *Ae. aegypti* biting rate (`5..42 °C`) |
| Brière-2 (`briere2_1999`, `b = 3`) | R `rTPC 1.1.0` | `4.7e-16` | General exponent `m = 3.0` |
| Sharpe–Schoolfield (`sharpeschoolhigh_1981`) | R `rTPC 1.1.0` | `4.9e-15` | `k_B = 8.62e-5 eV K⁻¹` |
| Gaussian (`gaussian_1987`) | R `rTPC 1.1.0` | `4.4e-16` | Lynch & Gabriel (1987) |
| Concave quadratic (`quadratic_2008`) | R `rTPC 1.1.0` | `2.8e-16` | Compact support `[17.05, 35.83] °C` |
| 12-node contact network `λ_max(A)` & `R_0` | R `igraph 2.3.4` | `6.2e-15` | Degrees, `⟨k²⟩/⟨k⟩`, and `R_0` |

### 2. R `deSolve 1.42` (LSODA) versus `WildlifeEpidemiology.jl` (built-in RK4)

| Benchmark | Integrator step `dt` | Max abs. diff | Notes |
|:--|--:|--:|:--|
| Multi-host + environmental pool SIRW (`t ∈ [0, 60]`, 7 states) | `0.01` | `3.7e-10` | Direct + environmental shedding `W` |
| Anderson–May (1978) 2D stable (`t ∈ [0, 40]`) | `0.005` | `1.0e-9` | `k = 0.8, δ = 0` |
| Dobson–Hudson (1992) 2D oscillating (`t ∈ [0, 30]`) | `0.005` | `8.9e-9` | `k = 1.0, δ = 0.015, K = 500` |
| Anderson–May 3D explicit larvae (`t ∈ [0, 30]`, `L ~ 3000`) | `0.005` | `1.0e-6` | `~3e-10` relative error on `L` |
| Ross–Macdonald with exponential EIP (`t ∈ [0, 120]`) | `0.02` | `3.6e-12` | Host `x` and vector `(e_v, z)` |
| CWD Prion baseline (`t ∈ [0, 40]`, 4 states) | `0.01` | `1.2e-8` | Almberg et al. (2011) `τ_E = 0.15` |
| CWD Prion controlled (`h_I = 0.35, φ = 0.70, ν = 0.08`) | `0.01` | `3.0e-9` | Selective culling + carcass removal + vacc. |
| Coinfection `:SIS` facilitation (`t ∈ [0, 60]`) | `0.01` | `8.4e-12` | `σ_12 = 2.2`, coinfection mortality synergy |
| Coinfection `:SIR` closed (`t ∈ [0, 60]`, 9 states) | `0.01` | `3.0e-12` | Population conserved to `< 1e-13` |

### 3. Python `numpy 2.0.2` / `scipy 1.13.1` versus `WildlifeEpidemiology.jl`

| Benchmark | Max abs. diff | Notes |
|:--|--:|:--|
| 3-host NGM `R_0` and elasticity matrix `E` | `2.2e-16` / `1.1e-16` | Exact `K = F V⁻¹` and Perron vectors |
| Roberts–Heesterbeek `T_1` and critical effort `p_c` | `4.4e-16` / `1.1e-16` | Both controllable and uncontrollable cases |
| 2-host + environmental pool SIRW NGM `R_0` | `0.0` | Bit-identical |
| Seasonal Floquet `R_0` (vector-borne, `ε = 0.0 / 0.5 / 0.85`) | `5.7e-13` / `1.5e-11` / `4.7e-11` | `DOP853` + `brentq` vs. RK4 + bisection |
| Seasonal Floquet `R_0` (periodic SEIR, `ε = 0.7`) | `9.6e-10` | `n_steps = 200` |
| Mordecai (2017) thermal `R_0(T)` (`T_opt`, `R_0,max`, `T_min/T_max`) | `3.4e-8` / `0.0` / `4.8e-11` | Golden-section & bisection refinement |
| Multi-host Ross–Macdonald `V_c` & `R_0` (`:fixed` & `:exponential`) | `0.0` | Exact closed form and NGM match |
| Coinfection invasion `R_{0, 2|1}` (`:SIS` & `:SIR`) | `0.0` | Exact resident-equilibrium NGM |
| Rogan–Gladen sentinel channel `L` & Bayesian posterior | `1.8e-15` / `3.9e-16` | `EcologicalMonitoring.ObservationChannel` |

## Convention differences and findings

1. **Boltzmann constant in Sharpe–Schoolfield (`rTPC 1.1.0`)**:
   `rTPC::sharpeschoolhigh_1981` uses the Schoolfield (1981) rounded Boltzmann constant
   `k_B = 8.62e-5 eV K⁻¹` (rather than CODATA `8.617333262e-5 eV K⁻¹`), and does not
   normalise the high-temperature inactivation denominator at `Tref`. `SharpeSchoolfieldTPC`
   matches `rTPC 1.1.0` by default (`boltzmann = 8.62e-5`, agreeing to `4.9e-15`) while
   exposing `boltzmann` as an optional keyword for users preferring CODATA precision.
2. **Smooth `(H, M)` coordinates for Anderson & May (1978) macroparasite ODEs**:
   Formulating the dynamics in `(H, M)` (and `(H, M, L)` in 3D) eliminates the `P² / H`
   singularity at low host density, guaranteeing smooth `ForwardDiff.jacobian` evaluation at
   both disease-free and endemic equilibria while producing trajectories identical to the
   `(H, P)` system. Furthermore, in the 2D linear-fecundity model without larval delay,
   setting `δ > α / k` induces a positive `+M²` Riccati blow-up rather than a bounded limit
   cycle (caught immediately by R `deSolve` during fixture validation), whereas `δ < α / k`
   produces bounded damped/oscillatory regulation matching Dobson & Hudson (1992).
3. **Environmental NGM splitting for indirect transmission**:
   Placing pathogen shedding (`I -> W`, `I -> E`) in the transition matrix `V` (negative
   off-diagonal) and environmental uptake (`W -> S`, `E -> S`) in `F` preserves `F >= 0`,
   `V⁻¹ >= 0`, exact Jacobian identity `J_inf = F - V`, and additive decomposition
   `R_0 = R_{0,direct} + R_{0,env}` (Tien & Earn 2010).
