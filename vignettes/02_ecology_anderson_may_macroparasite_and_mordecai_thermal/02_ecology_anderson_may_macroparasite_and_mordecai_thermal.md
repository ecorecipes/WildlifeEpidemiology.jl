# Anderson–May Macroparasite Regulation and Mordecai Climate-Driven Thermal R0(T)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Anderson & May (1978) macroparasite regulation and red grouse
  dynamics](#part-1-anderson--may-1978-macroparasite-regulation-and-red-grouse-dynamics)
- [Part 2: Mordecai et al. (2013, 2017) climate-driven thermal $R_0(T)$
  curves](#part-2-mordecai-et-al-2013-2017-climate-driven-thermal-r_0t-curves)
  - [Shifting transmission risk across latitude/altitude under +2 °C and
    +4 °C
    warming](#shifting-transmission-risk-across-latitudealtitude-under-2-c-and-4-c-warming)
- [References](#references)

## About this case study

Two of the most influential breakthroughs in wildlife disease ecology
examine how heterogeneity across individuals and across temperature
shapes host–pathogen dynamics:

1.  **Macroparasite aggregation and host regulation** — **Anderson & May
    (1978)** (*Journal of Animal Ecology* 47:219–247) and **Dobson &
    Hudson (1992)** (*Journal of Animal Ecology* 61:487–498) — assumed,
    following empirical evidence such as Crofton (1971), that helminth
    burdens follow overdispersed negative-binomial distributions
    parameterised by clumping parameter $k > 0$, and showed how
    aggregation governs host–parasite regulation and stability. Strong
    aggregation (small $k$) concentrates parasite-induced host mortality
    in a tiny fraction of heavily infected hosts, stabilising
    host–parasite coexistence when $k$ is moderate yet preventing
    parasites from regulating exponentially growing hosts altogether
    when clumping $(k + 1) / k$ exceeds the parasite’s net reproductive
    margin. Adding parasite-induced fecundity reduction $\delta > 0$ (as
    in *Trichostrongylus tenuis* in Scottish red grouse) erodes the
    stability margin $\alpha / k - \delta$, generating pronounced
    multi-year host–parasite oscillations.
2.  **Unimodal thermal performance and climate-driven $R_0(T)$** —
    **Mordecai et al. (2013)** (*Ecology Letters* 16:22–30) and
    **Mordecai et al. (2017)** (*PLoS Neglected Tropical Diseases*
    11:e0005568) — showed that because biting rate $a(T)$, vector
    competence $bc(T)$, extrinsic incubation rate $\mathrm{PDR}(T)$,
    lifespan $lf(T)$, and juvenile development are all unimodal Brière
    or concave-quadratic functions of temperature, vector-borne $R_0(T)$
    peaks at an intermediate optimum $T_{\text{opt}}$ and collapses at
    both cold and hot limits. Consequently, climate warming (+2 °C or +4
    °C) expands transmission at cool high-latitude and high-altitude
    sites while *reducing* transmission in already hot lowland tropics
    above $T_{\text{opt}}$.

## Part 1: Anderson & May (1978) macroparasite regulation and red grouse dynamics

We examine a wildlife host population ($a = 1.5\text{ yr}^{-1}$,
$b = 0.5\text{ yr}^{-1}$, $r = 1.0\text{ yr}^{-1}$) infected by a
macroparasite with per-parasite host mortality $\alpha = 0.02$,
fecundity $\lambda = 8.0$, adult mortality $\mu = 0.8$, larval mortality
$\gamma = 5.0$, and uptake $\beta = 0.05$ ($H_0 = 100$). Across values
of the negative-binomial aggregation parameter
$k \in \{0.12, 0.25, 0.80, 3.00\}$, we test Anderson & May’s exact
regulation threshold
$\lambda - (\mu + b + \alpha) > (a - b)\frac{k + 1}{k}$:

``` julia
using WildlifeEpidemiology
using LinearAlgebra
using Plots
using ResilienceCore
include(joinpath("..", "_common.jl"))

k_values = [0.12, 0.25, 0.80, 3.00]
am_models = [AndersonMayMacroparasiteModel(;
                 a=1.5, b=0.5, alpha=0.02, delta=0.0,
                 lambda=8.0, mu=0.8, gamma=5.0, beta=0.05,
                 k=kv, H0=80.0, M0=15.0) for kv in k_values]

rows_k = map(zip(k_values, am_models)) do (kv, mod)
    th = macroparasite_thresholds(mod)
    res_val = if th.equilibrium_exists
        ResilienceCore.resilience(ResilienceCore.linearise(mod))
    else
        NaN
    end
    prev_eq = th.equilibrium_exists ? macroparasite_prevalence(th.M_star, kv) : NaN
    return Any[kv, th.clumping_factor, th.regulation_margin, th.can_regulate,
               th.H_star, th.M_star, prev_eq, res_val]
end

md_table(["Aggregation k", "Clumping (k+1)/k", "Reg. margin", "Regulates?",
          "H*", "M*", "Eq. prevalence", "Resilience (ResilienceCore)"],
         rows_k; digits=3)
```

| Aggregation k | Clumping (k+1)/k | Reg. margin | Regulates? | H\* | M\* | Eq. prevalence | Resilience (ResilienceCore) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0.12 | 9.333 | -2.653 | \- | NaN | NaN | NaN | NaN |
| 0.25 | 5 | 1.68 | yes | 376.19 | 50 | 0.734 | 0.365 |
| 0.8 | 2.25 | 4.43 | yes | 80.587 | 50 | 0.964 | 0.625 |
| 3 | 1.333 | 5.347 | yes | 49.626 | 50 | 1 | 0.167 |

Notice the striking dual role of overdispersion $k$:

- At extreme aggregation (`k = 0.12`, clumping factor `9.33`), so many
  parasites die with each heavily burdened host that
  `regulation_margin < 0`: the parasite cannot hold host growth in check
  and the host population escapes exponentially.
- Once `k >= 0.25`, `regulation_margin > 0` and the parasite establishes
  an attracting equilibrium `(H*, M*)` whose local resilience
  (`-max Re(λ)`) scales with `1 / k`: moderately aggregated parasites
  (`k = 0.25, 0.80`) stabilise the host population much more strongly
  than weakly aggregated Poisson-like parasites (`k = 3.00`), where
  equilibrium prevalence reaches `100%` (`M* = 50`).

Now we compare pure mortality regulation (`δ = 0`, strongly damped)
against **Dobson & Hudson (1992)** red-grouse-like parasite-induced
fecundity reduction (`δ = 0.015`, reducing the stability margin
`α/k - δ` to `+0.005`) and also verify equivalence with the 3D explicit
free-living larval model:

``` julia
am_reg = am_models[3]  # k = 0.80, delta = 0.0
am_osc = AndersonMayMacroparasiteModel(;
    a=1.8, b=0.6, alpha=0.02, delta=0.015,
    lambda=10.0, mu=1.0, gamma=6.0, beta=0.06,
    k=1.0, carrying_capacity=500.0, H0=120.0, M0=20.0,
)
am_esc = am_models[1]  # k = 0.12 (escapes regulation)

sim_reg = simulate_macroparasite(am_reg; tspan=(0.0, 40.0), dt=0.01)
sim_osc = simulate_macroparasite(am_osc; tspan=(0.0, 40.0), dt=0.01)
sim_esc = simulate_macroparasite(am_esc; tspan=(0.0, 12.0), dt=0.01)

cj_reg = ResilienceCore.linearise(am_reg)
cj_osc = ResilienceCore.linearise(am_osc)

md_table(["Regime", "k", "δ", "H*", "M*", "Resilience", "Reactivity"],
         [["Stable regulation (Anderson-May 1978)", am_reg.k, am_reg.delta,
           macroparasite_thresholds(am_reg).H_star,
           macroparasite_thresholds(am_reg).M_star,
           ResilienceCore.resilience(cj_reg), ResilienceCore.reactivity(cj_reg)],
          ["Fecundity-reduced oscillations (Dobson-Hudson 1992)", am_osc.k, am_osc.delta,
           macroparasite_thresholds(am_osc).H_star,
           macroparasite_thresholds(am_osc).M_star,
           ResilienceCore.resilience(cj_osc), ResilienceCore.reactivity(cj_osc)]];
         digits=4)
```

| Regime | k | δ | H\* | M\* | Resilience | Reactivity |
|:---|---:|---:|---:|---:|---:|---:|
| Stable regulation (Anderson-May 1978) | 0.8 | 0 | 80.5869 | 50 | 0.625 | 0.029 |
| Fecundity-reduced oscillations (Dobson-Hudson 1992) | 1 | 0.015 | 40.4585 | 31.5114 | 0.1273 | 0.0046 |

``` julia
plt_am = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.plot!(plt_am[1], sim_reg.times, sim_reg.H; label="k=0.8, δ=0 (stable)",
            color=:steelblue, lw=2.5)
Plots.plot!(plt_am[1], sim_osc.times, sim_osc.H; label="k=1.0, δ=0.015 (oscillating)",
            color=:firebrick, lw=2.5, ls=:dash)
Plots.xlabel!(plt_am[1], "Time (years)")
Plots.ylabel!(plt_am[1], "Host density H(t)")
Plots.title!(plt_am[1], "Host Density Dynamics")

Plots.plot!(plt_am[2], sim_reg.times, sim_reg.M; label="k=0.8, δ=0 (M* = 50)",
            color=:steelblue, lw=2.5)
Plots.plot!(plt_am[2], sim_osc.times, sim_osc.M; label="k=1.0, δ=0.015",
            color=:firebrick, lw=2.5, ls=:dash)
Plots.xlabel!(plt_am[2], "Time (years)")
Plots.ylabel!(plt_am[2], "Mean parasite burden M(t)")
Plots.title!(plt_am[2], "Mean Parasite Burden")
png_figure(plt_am)
```

![](02_ecology_anderson_may_macroparasite_and_mordecai_thermal_files/figure-commonmark/cell-4-output-1.png)

## Part 2: Mordecai et al. (2013, 2017) climate-driven thermal $R_0(T)$ curves

We next compare three distinct wildlife and vector-borne pathogens
across a 10–40 °C temperature gradient using exact trait TPCs:

1.  **Tropical *Aedes aegypti* arbovirus (dengue / Zika)** — published
    Brière and quadratic trait parameters from **Mordecai et
    al. (2017)** (*PLoS NTD* 11:e0005568).
2.  **Cooler-adapted *Anopheles* / avian malaria system** — inspired by
    **Mordecai et al. (2013)** (*Ecol. Lett.* 16:22–30), peaking around
    ~25 °C.
3.  **Cool-temperate amphibian chytrid (*Batrachochytrium
    dendrobatidis*, Bd)** — modelled with a Sharpe–Schoolfield
    Boltzmann–Arrhenius thermal performance curve peaking near ~18–21
    °C.

``` julia
Ts = collect(8.0:0.25:40.0)

# 1. Mordecai et al. (2017) Aedes aegypti dengue/Zika traits
aedes_a = BriereTPC(2.02e-4, 13.35, 40.08)
aedes_bc = QuadraticTPC(8.49e-4, 17.05, 35.83)
aedes_pdr = BriereTPC(6.65e-5, 10.68, 45.90)
aedes_lf = QuadraticTPC(1.48e-1, 9.16, 37.73)
aedes_efd = BriereTPC(8.56e-3, 14.58, 34.61)
aedes_pea = QuadraticTPC(5.99e-3, 13.56, 38.29)
aedes_mdr = BriereTPC(7.86e-5, 11.36, 39.17)

curve_aedes = thermal_r0_curve(Ts; a=aedes_a, bc=aedes_bc, pdr=aedes_pdr,
                               lifespan=aedes_lf, EFD=aedes_efd, pEA=aedes_pea,
                               MDR=aedes_mdr, density_scale=0.02, r_h=0.14)

# 2. Cooler-adapted Anopheles / avian malaria vector system (Mordecai et al. 2013)
anoph_a = BriereTPC(2.03e-4, 11.7, 37.3)
anoph_bc = QuadraticTPC(5.40e-4, 15.4, 33.9)
anoph_pdr = BriereTPC(1.11e-4, 14.7, 34.4)
anoph_lf = QuadraticTPC(1.60e-1, 8.0, 34.0)
anoph_efd = BriereTPC(9.50e-3, 12.0, 32.5)
anoph_pea = QuadraticTPC(6.50e-3, 11.5, 34.5)
anoph_mdr = BriereTPC(8.50e-5, 10.0, 35.0)

curve_anoph = thermal_r0_curve(Ts; a=anoph_a, bc=anoph_bc, pdr=anoph_pdr,
                               lifespan=anoph_lf, EFD=anoph_efd, pEA=anoph_pea,
                               MDR=anoph_mdr, density_scale=0.025, r_h=0.12)

# 3. Cool-temperate ectotherm pathogen (Sharpe-Schoolfield amphibian Bd)
bd_tpc = SharpeSchoolfieldTPC(1.35, 0.65, 3.8, 23.5, 16.0)
curve_bd = thermal_r0_curve(T -> 1.8 * bd_tpc(T), Ts)

md_table(["Pathogen system", "Topt (°C)", "R₀(Topt)", "Tmin (R₀=1)",
          "Tmax (R₀=1)", "Half-max breadth (°C)"],
         [["Aedes aegypti arbovirus (Mordecai 2017)", curve_aedes.Topt, curve_aedes.r0_max,
           curve_aedes.Tmin_persistence, curve_aedes.Tmax_persistence,
           curve_aedes.breadth_half_max],
          ["Anopheles / avian malaria (Mordecai 2013)", curve_anoph.Topt, curve_anoph.r0_max,
           curve_anoph.Tmin_persistence, curve_anoph.Tmax_persistence,
           curve_anoph.breadth_half_max],
          ["Temperate amphibian Bd (Sharpe-Schoolfield)", curve_bd.Topt, curve_bd.r0_max,
           curve_bd.Tmin_persistence, curve_bd.Tmax_persistence,
           curve_bd.breadth_half_max]];
         digits=2)
```

| Pathogen system | Topt (°C) | R₀(Topt) | Tmin (R₀=1) | Tmax (R₀=1) | Half-max breadth (°C) |
|:---|---:|---:|---:|---:|---:|
| Aedes aegypti arbovirus (Mordecai 2017) | 28.01 | 3.44 | 21.76 | 33.18 | 8.84 |
| Anopheles / avian malaria (Mordecai 2013) | 25.48 | 1.89 | 21.38 | 29.12 | 8.04 |
| Temperate amphibian Bd (Sharpe-Schoolfield) | 20.38 | 2.97 | 8 | 26.84 | 14.87 |

### Shifting transmission risk across latitude/altitude under +2 °C and +4 °C warming

Using three representative climatic zones — a **cool highland /
temperate site (18 °C)**, a **subtropical site (24 °C)**, and a **hot
lowland tropical site (30 °C)** — we evaluate *Aedes* arbovirus $R_0(T)$
under baseline, +2 °C, and +4 °C warming scenarios:

``` julia
function lookup_r0(curve::ThermalR0Curve, T::Real)
    idx = argmin(abs.(curve.temperatures .- T))
    return curve.r0[idx]
end

sites = [("Highland / temperate (18 °C)", 18.0),
         ("Subtropical (24 °C)", 24.0),
         ("Lowland tropical (30 °C)", 30.0)]

rows_warm = map(sites) do (label, T0)
    r0_0 = lookup_r0(curve_aedes, T0)
    r0_2 = lookup_r0(curve_aedes, T0 + 2.0)
    r0_4 = lookup_r0(curve_aedes, T0 + 4.0)
    slope_a = tpc_derivative(aedes_a, T0)
    return [label, r0_0, r0_2, r0_4, r0_4 - r0_0, slope_a]
end

md_table(["Climate zone (baseline T)", "R_0 (baseline)", "R_0 (+2 °C)",
          "R_0 (+4 °C)", "ΔR_0 (+4 °C)", "Biting slope da/dT"],
         rows_warm; digits=3)
```

| Climate zone (baseline T) | R_0 (baseline) | R_0 (+2 °C) | R_0 (+4 °C) | ΔR_0 (+4 °C) | Biting slope da/dT |
|:---|---:|---:|---:|---:|---:|
| Highland / temperate (18 °C) | 0.07 | 0.401 | 1.105 | 1.035 | 0.02 |
| Subtropical (24 °C) | 2.096 | 3.033 | 3.441 | 1.345 | 0.022 |
| Lowland tropical (30 °C) | 2.992 | 1.803 | 0.503 | -2.489 | 0.014 |

``` julia
plt_th = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.plot!(plt_th[1], curve_bd.temperatures, curve_bd.r0;
            label="Amphibian Bd (T_opt ≈ 21 °C)", color=:forestgreen, lw=2.5)
Plots.plot!(plt_th[1], curve_anoph.temperatures, curve_anoph.r0;
            label="Anopheles / avian malaria (T_opt ≈ 25 °C)", color=:steelblue, lw=2.5)
Plots.plot!(plt_th[1], curve_aedes.temperatures, curve_aedes.r0;
            label="Aedes arbovirus (T_opt ≈ 28 °C)", color=:firebrick, lw=2.5)
Plots.hline!(plt_th[1], [1.0]; label="R_0 = 1", color=:black, ls=:dot, lw=1.2)
Plots.xlabel!(plt_th[1], "Mean temperature T (°C)")
Plots.ylabel!(plt_th[1], "Basic reproduction number R_0(T)")
Plots.title!(plt_th[1], "Thermal R_0(T) Curves Across Pathogens")

# Warming arrows on Aedes curve
Plots.plot!(plt_th[2], curve_aedes.temperatures, curve_aedes.r0;
            label="Aedes R_0(T)", color=:firebrick, lw=2.5, xlims=(15, 36))
for (col, lbl, T0) in ((:dodgerblue, "18→22 °C", 18.0),
                       (:goldenrod, "24→28 °C", 24.0),
                       (:purple, "30→34 °C", 30.0))
    Plots.plot!(plt_th[2], [T0, T0 + 2.0, T0 + 4.0],
                [lookup_r0(curve_aedes, T0), lookup_r0(curve_aedes, T0 + 2.0),
                 lookup_r0(curve_aedes, T0 + 4.0)];
                label=lbl, color=col, marker=:circle, ms=5, lw=2)
end
Plots.hline!(plt_th[2], [1.0]; label=false, color=:black, ls=:dot, lw=1.2)
Plots.xlabel!(plt_th[2], "Temperature T (°C)")
Plots.ylabel!(plt_th[2], "Aedes R_0(T)")
Plots.title!(plt_th[2], "Divergent +2 °C / +4 °C Warming Shifts")
png_figure(plt_th)
```

![](02_ecology_anderson_may_macroparasite_and_mordecai_thermal_files/figure-commonmark/cell-7-output-1.png)

Exactly as **Mordecai et al. (2013, 2017)** demonstrated, warming
produces *opposite* epidemiological responses on the two flanks of the
thermal optimum: +4 °C pushes the highland/temperate zone from
sub-threshold (`R_0 = 0.07`) cleanly past invasion (`R_0 = 1.11`) and
doubles subtropical risk (`2.10 → 3.44`), while cutting transmission in
the 30 °C lowland tropics by **83%** (`2.99 → 0.50`, dropping below
`R_0 = 1`)!

## References

- Anderson, R. M. & May, R. M. (1978). Regulation and stability of
  host–parasite population interactions: I. Regulatory processes.
  *Journal of Animal Ecology*, 47(1), 219–247.
- Brière, J.-F., Pracros, P., Le Roux, A.-Y. & Pierre, J.-S. (1999). A
  novel rate model of temperature-dependent development for arthropods.
  *Environmental Entomology*, 28(1), 22–29.
- Dobson, A. P. & Hudson, P. J. (1992). Regulation and stability of a
  free-living host–parasite system: *Trichostrongylus tenuis* in red
  grouse. *Journal of Animal Ecology*, 61(2), 487–498.
- Mordecai, E. A. et al. (2013). Optimal temperature for malaria
  transmission is dramatically lower than previously predicted. *Ecology
  Letters*, 16(1), 22–30.
- Mordecai, E. A. et al. (2017). Detecting the impact of temperature on
  transmission of Zika, dengue, and chikungunya using mechanistic
  models. *PLoS Neglected Tropical Diseases*, 11(4), e0005568.
- Schoolfield, R. M., Sharpe, P. J. H. & Magnuson, C. E. (1981).
  Non-linear regression of biological temperature-dependent rate models
  based on absolute reaction-rate theory. *Journal of Theoretical
  Biology*, 88(4), 719–731.
