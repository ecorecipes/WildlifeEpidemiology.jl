# Coinfection, Ross–Macdonald vector-borne dynamics, symbiont biocontrol, thermal mismatch, and the SciML bridge
Simon Frost

- [Overview](#overview)
- [1. Two-pathogen coinfection: cross-immunity
  vs. facilitation](#1-two-pathogen-coinfection-cross-immunity-vs-facilitation)
- [2. Multi-host Ross–Macdonald vector-borne dynamics & NGM
  elasticities](#2-multi-host-rossmacdonald-vector-borne-dynamics--ngm-elasticities)
- [3. Thermal mismatch and host–symbiont probiotic
  biocontrol](#3-thermal-mismatch-and-hostsymbiont-probiotic-biocontrol)
- [4. SciML ODE bridge
  (`epidemic_ode_problem`)](#4-sciml-ode-bridge-epidemic_ode_problem)
- [References](#references)

## Overview

Case studies 01–03 covered multi-host NGMs, macroparasite regulation,
thermal $R_0(T)$ curves, CWD prions, and contact-network epidemics. This
tutorial exercises the remaining core model families and ecosystem
bridges in `WildlifeEpidemiology.jl`:

1.  **Two-pathogen coinfection (`CoinfectionModel`)** — how
    cross-immunity ($\sigma < 1$) versus facilitation ($\sigma > 1$)
    determines whether a second pathogen can invade an endemic resident
    (`coinfection_r0`, `coinfection_resident_equilibrium`,
    `coinfection_invasion_r0`, `simulate_coinfection`);
2.  **Ross–Macdonald vector-borne dynamics (`RossMacdonaldModel`)** —
    multi-host vectorial capacity, exact $R_0$, bipartite
    Next-Generation Matrix elasticities (`vectorial_capacity`,
    `ross_macdonald_r0`, `ross_macdonald_ngm`,
    `simulate_ross_macdonald`);
3.  **Thermal mismatch & host–symbiont probiotic biocontrol** —
    `thermal_mismatch`, `thermal_mismatch_curve`, `SymbiontHostModel`,
    `symbiont_invasion_r0`, and `simulate_symbiont_host` across a
    temperature gradient where a cold-adapted pathogen escapes a
    mesophilic probiotic;
4.  **SciML ODE bridge (`epidemic_ode_problem`)** — lowering models to
    `SciMLBase.ODEProblem` and integrating with
    `OrdinaryDiffEqTsit5.Tsit5()`, verified against the built-in RK4
    integrator.

``` julia
using WildlifeEpidemiology
using OrdinaryDiffEqTsit5
using SciMLBase
using Plots
using Printf

include(joinpath("..", "_common.jl"))
```

## 1. Two-pathogen coinfection: cross-immunity vs. facilitation

Consider an SIS host population ($\beta_1 = 0.50$, $\gamma_1 = 0.25$, so
$R_{0,1} = 2.0$) challenged by a weaker second pathogen
($\beta_2 = 0.30$, $\gamma_2 = 0.25$, so $R_{0,2} = 1.2$). We compare
cross-immunity ($\sigma_{12} = 0.2$), neutral independence
($\sigma_{12} = 1.0$), and immune-suppression facilitation
($\sigma_{12} = 2.2$):

``` julia
sigmas = [0.2, 1.0, 2.2]
rows_co = Any[]
sims_co = Dict{Float64, CoinfectionSimulation}()

for s12 in sigmas
    m = CoinfectionModel(;
        variant = :SIS,
        transmission_mode = :frequency,
        beta1 = 0.50, beta2 = 0.30,
        gamma1 = 0.25, gamma2 = 0.25,
        sigma12 = s12, sigma21 = 1.0,
        N0 = 1.0, I1_0 = 0.45, I2_0 = 0.02, I12_0 = 0.0,
    )
    inv2 = coinfection_invasion_r0(m; resident = 1)
    sim  = simulate_coinfection(m; tspan = (0.0, 80.0), dt = 0.05)
    sims_co[s12] = sim
    push!(rows_co, [s12, inv2.r0_resident, inv2.r0_invader_alone,
                    inv2.invasion_r0, inv2.can_invade, sim.I2_total[end]])
end

md_table(["σ₁₂", "R₀,₁ (resident)", "R₀,₂ (alone)", "Invasion R₀", "Invades?", "Final I₂"], rows_co)
```

| σ₁₂ | R₀,₁ (resident) | R₀,₂ (alone) | Invasion R₀ | Invades? | Final I₂ |
|:----|----------------:|-------------:|------------:|---------:|---------:|
| 0.2 |               2 |          1.2 |        0.72 |        0 |        0 |
| 1   |               2 |          1.2 |         1.2 |        1 |    0.147 |
| 2.2 |               2 |          1.2 |        1.92 |        1 |    0.462 |

``` julia
p_co = plot(; xlabel = "Time", ylabel = "Pathogen-2 prevalence (I₂ + I₁₂)",
            title = "Coinfection invasion under cross-immunity vs. facilitation")
for (s12, lbl, col) in [(0.2, "Cross-immunity (σ₁₂ = 0.2)", :crimson),
                        (1.0, "Neutral (σ₁₂ = 1.0)", :gray40),
                        (2.2, "Facilitation (σ₁₂ = 2.2)", :steelblue)]
    s = sims_co[s12]
    plot!(p_co, s.times, s.I2_total; label = lbl, color = col, lw = 2.2)
end
png_figure(p_co)
```

![](04_coinfection_vector_symbiont_and_thermal_files/figure-commonmark/cell-4-output-1.png)

Cross-immunity drives $R_{0,2|1} < 1$ and excludes pathogen 2 even
though $R_{0,2} = 1.2 > 1$ in isolation, whereas facilitation boosts
invasion and sustains a much larger coinfected fraction.

## 2. Multi-host Ross–Macdonald vector-borne dynamics & NGM elasticities

Consider a mosquito vector with extrinsic incubation period
$\text{EIP} = 10$ days ($\nu_v = 0.1\,\text{d}^{-1}$) feeding on a
competent wildlife reservoir (`:bird`) and a less competent
dead-end-like host (`:mammal`):

``` julia
rm_mod = RossMacdonaldModel(;
    host_names = [:bird, :mammal],
    a = 0.35,
    b = [0.60, 0.25],
    c = [0.45, 0.05],
    r = [0.10, 0.14],
    mu_v = 0.12,
    nu_v = 0.10,
    M = 900.0,
    H = [100.0, 150.0],
    x0 = [0.02, 0.0],
    z0 = 0.01,
)

rm_r0 = ross_macdonald_r0(rm_mod; eip_mode = :exponential)
rm_ngm = ross_macdonald_ngm(rm_mod)
rm_sim = simulate_ross_macdonald(rm_mod; tspan = (0.0, 150.0), dt = 0.1)

@printf "Vectorial capacity V_c (exponential EIP): %.3f\n" rm_r0.vectorial_capacity
@printf "R₀ (cycle) = %.4f,  R₀ (NGM) = %.4f,  NGM spectral radius = %.4f\n" rm_r0.r0_cycle rm_r0.r0_ngm rm_ngm.r0
@printf "Perron eigenvector min = %.4f (>= 0),  sum(elasticities) = %.6f\n" minimum(rm_ngm.dominant_eigenvector) sum(rm_ngm.elasticity)
```

    Vectorial capacity V_c (exponential EIP): 1.670
    R₀ (cycle) = 1.8936,  R₀ (NGM) = 1.3761,  NGM spectral radius = 1.3761
    Perron eigenvector min = 0.0000 (>= 0),  sum(elasticities) = 1.000000

Notice that the bipartite Ross–Macdonald Next-Generation Matrix (which
has a symmetric $\pm R_0$ eigenvalue pair) returns a nonnegative Perron
right eigenvector and elasticities summing to $1.0$, with host
contributions directly quantifying the bird reservoir’s dominance.

``` julia
p_rm = plot(rm_sim.times, rm_sim.host_prevalence[:, 1]; label = "Bird prevalence",
            color = :steelblue, lw = 2.2, xlabel = "Days", ylabel = "Prevalence",
            title = "Multi-host Ross–Macdonald dynamics with EIP")
plot!(p_rm, rm_sim.times, rm_sim.host_prevalence[:, 2]; label = "Mammal prevalence",
      color = :darkorange, lw = 2.2)
plot!(p_rm, rm_sim.times, rm_sim.vector_infectious; label = "Infectious vector z(t)",
      color = :crimson, ls = :dash, lw = 2.0)
png_figure(p_rm)
```

![](04_coinfection_vector_symbiont_and_thermal_files/figure-commonmark/cell-6-output-1.png)

## 3. Thermal mismatch and host–symbiont probiotic biocontrol

In amphibian chytridiomycosis (*Batrachochytrium salamandrivorans*), a
cold-adapted pathogen can persist in a **cold thermal refuge** where a
warm-adapted protective skin probiotic loses efficacy.
`thermal_mismatch_curve` identifies the pathogen refuge window and
crossover temperature directly, and `SymbiontHostModel` couples both
TPCs into the epidemiological ODEs:

``` julia
# Cold-adapted pathogen (Bsal-like, Topt = 12.4 °C) vs. mesophilic protective probiotic (Topt = 24.0 °C)
path_tpc = GaussianTPC(1.0, 12.4, 4.2)
prob_tpc = GaussianTPC(1.0, 24.0, 4.8)

Ts = collect(4.0:0.5:34.0)
tm = thermal_mismatch_curve(path_tpc, prob_tpc, Ts)
tm_12 = thermal_mismatch(path_tpc, prob_tpc, 12.0)

@printf "Pathogen Topt = %.1f °C, Probiotic Topt = %.1f °C (shift = %+.1f °C)\n" tm.pathogen_Topt tm.probiotic_Topt tm.topt_shift
@printf "Crossover temperature: %.2f °C; cold refuge: %s\n" tm.crossover_temperatures[1] string(tm.cold_refuge)
@printf "At 12 °C: mismatch_index = %+.3f, pathogen_refuge = %s\n" tm_12.mismatch_index tm_12.pathogen_refuge

# Couple both TPCs into a SymbiontHostModel and evaluate invasion R₀ across temperatures
sym_base = SymbiontHostModel(;
    beta = 0.008, gamma = 0.12,
    dosing_rate = 0.08, beta_p = 0.004, delta_p = 0.03,
    efficacy = 0.90,
    transmission_mode = :density,
    pathogen_tpc = path_tpc, probiotic_tpc = prob_tpc,
    temperature = 18.0,
    N0 = 100.0, P0 = 60.0, I0 = 2.0,
)

T_eval = collect(6.0:2.0:30.0)
r0_naive = Float64[]
r0_prot  = Float64[]
for T in T_eval
    res = symbiont_invasion_r0(sym_base; temperature = T)
    push!(r0_naive, res.r0_naive)
    push!(r0_prot, res.r0)
end

sim_cold = simulate_symbiont_host(sym_base; tspan = (0.0, 60.0), dt = 0.05, temperature = 12.0)
sim_warm = simulate_symbiont_host(sym_base; tspan = (0.0, 60.0), dt = 0.05, temperature = 22.0)
@printf "Peak infected hosts at 12 °C (cold refuge): %.1f vs. at 22 °C (probiotic active): %.1f\n" maximum(sim_cold.I) maximum(sim_warm.I)
```

    Pathogen Topt = 12.4 °C, Probiotic Topt = 24.0 °C (shift = +11.6 °C)
    Crossover temperature: 17.81 °C; cold refuge: (4.0, 17.813333333295304)
    At 12 °C: mismatch_index = -0.915, pathogen_refuge = true
    Peak infected hosts at 12 °C (cold refuge): 84.9 vs. at 22 °C (probiotic active): 2.0

``` julia
p_tm1 = plot(Ts, tm.relative_pathogen; label = "Pathogen TPC", color = :crimson, lw = 2.2,
             xlabel = "Temperature (°C)", ylabel = "Relative performance",
             title = "Thermal mismatch (cold refuge < $(round(tm.crossover_temperatures[1]; digits = 1)) °C)")
plot!(p_tm1, Ts, tm.relative_probiotic; label = "Probiotic TPC", color = :steelblue, lw = 2.2)
vline!(p_tm1, tm.crossover_temperatures; color = :gray40, ls = :dash, label = "Crossover")

p_tm2 = plot(T_eval, r0_naive; label = "Naive R₀(T)", color = :gray50, ls = :dash, lw = 2.0,
             xlabel = "Temperature (°C)", ylabel = "Pathogen invasion R₀",
             title = "Probiotic suppression of invasion R₀")
plot!(p_tm2, T_eval, r0_prot; label = "With probiotic", color = :forestgreen, lw = 2.4)
hline!(p_tm2, [1.0]; color = :black, ls = :dot, label = "R₀ = 1")

png_figure(plot(p_tm1, p_tm2; layout = (1, 2), size = (920, 360)))
```

![](04_coinfection_vector_symbiont_and_thermal_files/figure-commonmark/cell-8-output-1.png)

At 12 °C the cold-adapted pathogen outpaces the mesophilic probiotic and
causes an outbreak; at 22 °C probiotic colonisation suppresses invasion
$R_0 < 1$.

## 4. SciML ODE bridge (`epidemic_ode_problem`)

Loading `SciMLBase.jl` activates `WildlifeEpidemiologySciMLBaseExt`,
exposing `epidemic_ode_problem` across all six compartmental and network
ODE models so any SciML solver (e.g. `OrdinaryDiffEqTsit5.Tsit5()`) can
integrate them directly. We verify exact agreement against the built-in
RK4 integrator:

``` julia
ode_rm = epidemic_ode_problem(rm_mod; tspan = (0.0, 150.0))
sol_rm = solve(ode_rm, Tsit5(); reltol = 1e-9, abstol = 1e-11, saveat = rm_sim.times)
max_diff_rm = maximum(abs.(reduce(hcat, sol_rm.u)' .- rm_sim.states))

co_facil = CoinfectionModel(;
    variant = :SIS, transmission_mode = :frequency,
    beta1 = 0.50, beta2 = 0.30, gamma1 = 0.25, gamma2 = 0.25,
    sigma12 = 2.2, sigma21 = 1.0, N0 = 1.0, I1_0 = 0.45, I2_0 = 0.02,
)
ode_co = epidemic_ode_problem(co_facil; tspan = (0.0, 80.0))
sol_co = solve(ode_co, Tsit5(); reltol = 1e-9, abstol = 1e-11, saveat = sims_co[2.2].times)
max_diff_co = maximum(abs.(reduce(hcat, sol_co.u)' .- sims_co[2.2].states))

@printf "Max |Tsit5 − built-in RK4| (Ross–Macdonald): %.2e\n" max_diff_rm
@printf "Max |Tsit5 − built-in RK4| (Coinfection):    %.2e\n" max_diff_co
```

    Max |Tsit5 − built-in RK4| (Ross–Macdonald): 2.90e-11
    Max |Tsit5 − built-in RK4| (Coinfection):    6.36e-11

## References

- Cohen, J. M., et al. (2017). The thermal mismatch hypothesis explains
  host susceptibility to an emerging infectious disease. *Ecology
  Letters*, 20(2), 184–193.
- Macdonald, G. (1957). *The Epidemiology and Control of Malaria*.
  Oxford University Press.
- Ross, R. (1911). *The Prevention of Malaria*. John Murray.
- Vasco, D. A., Wearing, H. J., & Rohani, P. (2007). Tracking the
  dynamics of pathogen interactions: modeling ecological and
  immune-mediated processes in a two-pathogen single-host system.
  *Journal of Theoretical Biology*, 245(1), 9–25.
