# Multi-Host Next-Generation Matrices, Dilution vs. Amplification, and Seasonal Floquet R0
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Roberts & Heesterbeek (2003) type-reproduction
  targeting](#part-1-roberts--heesterbeek-2003-type-reproduction-targeting)
- [Part 2: Keesing et al. (2006) dilution versus amplification
  effect](#part-2-keesing-et-al-2006-dilution-versus-amplification-effect)
- [Part 3: Bacaër & Guernaoui (2006) seasonal Floquet $R_0$ vs. time
  averaging](#part-3-bacaër--guernaoui-2006-seasonal-floquet-r_0-vs-time-averaging)
- [References](#references)

## About this case study

Most wildlife pathogens infect multiple host species whose transmission
competences, abundances, and contact structures differ dramatically, and
many experience strong seasonal forcing in vector abundance or host
aggregation. Three foundational mathematical frameworks govern invasion
and control in such communities:

1.  **Next-Generation Matrix (NGM) and Type-Reproduction Numbers** —
    introduced by **Diekmann, Heesterbeek & Metz (1990)**, with the
    $F$–$V$ decomposition of **van den Driessche & Watmough (2002)**,
    **Diekmann, Heesterbeek & Roberts (2010)**, and type-reproduction
    numbers of **Roberts & Heesterbeek (2003)** — separate new
    infections (`F`) from transitions and removals (`V`) to compute
    community $R_0 = \rho(F V^{-1})$ and the targeted type-reproduction
    number $T_i = \rho(P K (I - (I - P) K)^{-1})$, which gives the exact
    critical control coverage $p_c = 1 - 1 / T_i$ required when
    interventions can reach only a single reservoir host.
2.  **Dilution versus Amplification Effects** — synthesised by **Dobson
    (2004)** and **Keesing, Holt & Ostfeld (2006)** (*Ecol. Lett.*
    9:485–498) — explain why adding low-competence species to a host
    assemblage reduces community $R_0$ under frequency-dependent
    (vector- or contact-saturated) transmission, yet can amplify $R_0$
    under density-dependent transmission.
3.  **Seasonal Floquet $R_0$** — proved by **Bacaër & Guernaoui (2006)**
    (*J. Math. Biol.* 53:421–436) and **Wang & Zhao (2008)** (*J. Dyn.
    Diff. Eq.* 20:699–717) — replaces the naive time-averaged matrix
    $\bar{F}\bar{V}^{-1}$ with the exact periodic monodromy spectral
    radius solving $\rho(\Phi(T; R_0)) = 1$, revealing regimes where
    seasonal forcing sustains an epidemic even though the time-averaged
    $R_0$ lies below $1$.

## Part 1: Roberts & Heesterbeek (2003) type-reproduction targeting

Consider a three-host wildlife community comprising a primary
maintenance reservoir (`:white_footed_mouse`), a moderately competent
secondary host (`:eastern_chipmunk`), and a low-competence spillover
host (`:virginia_opossum`) sharing an infectious pathogen with an
environmental shedding pool `W`. First we inspect the exact NGM, its
Perron eigenvectors, NGM elasticities, and Roberts & Heesterbeek
type-reproduction numbers.

``` julia
using WildlifeEpidemiology
using LinearAlgebra
using Plots
using ResilienceCore
include(joinpath("..", "_common.jl"))

# Three-host wildlife reservoir community (density-dependent direct + environmental pool)
species = [:mouse, :chipmunk, :opossum]
beta_3 = Float64[
    0.0055 0.0020 0.0003;
    0.0025 0.0022 0.0004;
    0.0012 0.0008 0.0002
]
gamma_3 = [0.25, 0.25, 0.30]
mu_3 = [0.02, 0.015, 0.01]
alpha_3 = [0.03, 0.02, 0.01]
N0_3 = [80.0, 50.0, 40.0]

mh_comm = MultiHostEnvModel(;
    species_names=species,
    transmission_mode=:density,
    beta=beta_3,
    gamma=gamma_3,
    mu=mu_3,
    alpha=alpha_3,
    N0=N0_3,
    I0=[2.0, 0.0, 0.0],
    shedding=[0.40, 0.15, 0.02],
    env_transmission=[0.00025, 0.00015, 0.00005],
    env_decay=0.20,
)

ngm_comm = multihost_ngm(mh_comm)
tr_mouse = type_reproduction_number(ngm_comm, :mouse)
tr_chip = type_reproduction_number(ngm_comm, :chipmunk)
tr_opos = type_reproduction_number(ngm_comm, :opossum)
tr_mc = type_reproduction_number(ngm_comm, [:mouse, :chipmunk])
```

    TypeReproductionResult(targets=[:mouse, :chipmunk], T=1.8257, R0=1.8162, controllable=true, p_c=0.45227)

Look closely at the contrast between community-wide uniform vaccination
(`1 - 1 / R_0`) and targeted single-host vaccination (`1 - 1 / T_i`):

``` julia
rows_tr = [
    ["Uniform (all hosts)", ngm_comm.r0, 0.0, true,
     critical_vaccination_fraction(ngm_comm)],
    ["Mouse only (:mouse)", tr_mouse.T_type, tr_mouse.untargeted_r0,
     tr_mouse.controllable, tr_mouse.critical_control_effort],
    ["Chipmunk only (:chipmunk)", tr_chip.T_type, tr_chip.untargeted_r0,
     tr_chip.controllable, tr_chip.critical_control_effort],
    ["Opossum only (:opossum)", tr_opos.T_type, tr_opos.untargeted_r0,
     tr_opos.controllable, tr_opos.critical_control_effort],
    ["Mouse + Chipmunk", tr_mc.T_type, tr_mc.untargeted_r0,
     tr_mc.controllable, tr_mc.critical_control_effort],
]
md_table(["Target subset", "R0 or T", "Untargeted R0", "Controllable?",
          "Critical effort pc"], rows_tr; digits=4)
```

| Target subset | R0 or T | Untargeted R0 | Controllable? | Critical effort pc |
|:---|---:|---:|---:|---:|
| Uniform (all hosts) | 1.8162 | 0 | yes | 0.4494 |
| Mouse only (:mouse) | 2.1231 | 0.4248 | yes | 0.529 |
| Chipmunk only (:chipmunk) | Inf | 1.6089 | \- | Inf |
| Opossum only (:opossum) | Inf | 1.8048 | \- | Inf |
| Mouse + Chipmunk | 1.8257 | 0.0256 | yes | 0.4523 |

Because the white-footed mouse alone sustains
$R_0^{\text{untargeted}} > 1$ whenever only chipmunks or opossums are
targeted, neither chipmunk-only nor opossum-only control can eradicate
the pathogen (`T_target = Inf`). Targeting mice alone *can* eradicate
the pathogen (`untargeted R_0 < 1`), but requires a markedly higher
coverage (`p_c = 1 - 1 / T_mouse`) than the naive uniform threshold
`1 - 1 / R_0` — precisely the warning highlighted by Roberts &
Heesterbeek (2003).

We can verify the exact threshold directly by scaling the mouse row of
`K` by `1 - p_c` and by linearising the full dynamical ODE at its
disease-free equilibrium via `ResilienceCore`:

``` julia
K_verify = copy(ngm_comm.K)
K_verify[1, :] .*= (1.0 - tr_mouse.critical_control_effort)
r0_after_target = maximum(abs, eigvals(K_verify))
cj_dfe = ResilienceCore.linearise(mh_comm)

md_table(["Diagnostic", "Value"],
         [["Community R_0 = ρ(K)", ngm_comm.r0],
          ["ρ(K) after exact mouse control p_c", r0_after_target],
          ["DFE spectral abscissa s(J) (ResilienceCore)", -ResilienceCore.resilience(cj_dfe)],
          ["DFE locally stable?", ResilienceCore.isstable(cj_dfe)],
          ["Sum of NGM elasticities Σ E_ij", sum(ngm_comm.elasticity)]];
         digits=5)
```

| Diagnostic                                  |   Value |
|:--------------------------------------------|--------:|
| Community R_0 = ρ(K)                        | 1.81617 |
| ρ(K) after exact mouse control p_c          |       1 |
| DFE spectral abscissa s(J) (ResilienceCore) | 0.21935 |
| DFE locally stable?                         |      \- |
| Sum of NGM elasticities Σ E_ij              |       1 |

## Part 2: Keesing et al. (2006) dilution versus amplification effect

Why does biodiversity protect against Lyme disease and West Nile virus
in some empirical assemblages yet amplify wildlife pathogens in others?
Dobson (2004) and Keesing et al. (2006) showed that transmission mode is
decisive:

- Under **frequency-dependent** transmission (such as tick- or
  mosquito-borne pathogens where vector bites are distributed
  proportionally across available hosts), adding low-competence hosts
  (`:opossum`, `:squirrel`) diverts infectious contacts away from the
  competent reservoir (`:mouse`), **diluting** community $R_0$.
- Under **density-dependent** transmission (such as directly transmitted
  respiratory or faecal–oral pathogens where total contact rate scales
  with host density), adding a partially competent host (`:chipmunk`)
  increases total contacts, **amplifying** $R_0$.

We quantify both regimes directly using `dilution_effect_sweep`:

``` julia
dens_grid = collect(0.0:10.0:160.0)

# Frequency-dependent Lyme-like community: high-competence mouse + dead-end/low-comp opossum
lyme_freq = MultiHostEnvModel(;
    species_names=[:mouse, :opossum],
    transmission_mode=:frequency,
    beta=[0.95 0.04; 0.12 0.02],
    gamma=[0.30, 0.30],
    mu=[0.02, 0.01],
    N0=[50.0, 10.0],
    I0=[1.0, 0.0],
)
sweep_dil = dilution_effect_sweep(lyme_freq, :opossum, dens_grid; focal_species=:mouse)

# Density-dependent directly transmitted community: mouse + moderately competent chipmunk
direct_dens = MultiHostEnvModel(;
    species_names=[:mouse, :chipmunk],
    transmission_mode=:density,
    beta=[0.0085 0.0040; 0.0045 0.0035],
    gamma=[0.30, 0.30],
    mu=[0.02, 0.015],
    N0=[50.0, 10.0],
    I0=[1.0, 0.0],
)
sweep_amp = dilution_effect_sweep(direct_dens, :chipmunk, dens_grid; focal_species=:mouse)

# Also sweep an assembling species-richness gradient (1 -> 4 species, frequency-dependent)
comm_1 = MultiHostEnvModel(; species_names=[:mouse], transmission_mode=:frequency,
                           beta=fill(0.95, 1, 1), gamma=[0.30], N0=[50.0], I0=[1.0])
comm_2 = MultiHostEnvModel(; species_names=[:mouse, :chipmunk], transmission_mode=:frequency,
                           beta=[0.95 0.35; 0.40 0.25], gamma=[0.30, 0.30],
                           N0=[50.0, 35.0], I0=[1.0, 0.0])
comm_3 = MultiHostEnvModel(; species_names=[:mouse, :chipmunk, :squirrel],
                           transmission_mode=:frequency,
                           beta=[0.95 0.35 0.08; 0.40 0.25 0.06; 0.15 0.10 0.04],
                           gamma=[0.30, 0.30, 0.30], N0=[50.0, 35.0, 45.0],
                           I0=[1.0, 0.0, 0.0])
comm_4 = MultiHostEnvModel(; species_names=[:mouse, :chipmunk, :squirrel, :opossum],
                           transmission_mode=:frequency,
                           beta=[0.95 0.35 0.08 0.02;
                                 0.40 0.25 0.06 0.01;
                                 0.15 0.10 0.04 0.01;
                                 0.05 0.03 0.01 0.01],
                           gamma=[0.30, 0.30, 0.30, 0.30],
                           N0=[50.0, 35.0, 45.0, 40.0], I0=[1.0, 0.0, 0.0, 0.0])
sweep_rich = dilution_effect_sweep([comm_1, comm_2, comm_3, comm_4];
                                   labels=["Mouse only", "+ Chipmunk", "+ Squirrel", "+ Opossum"],
                                   gradient=[1.0, 2.0, 3.0, 4.0],
                                   focal_species=:mouse)

md_table(["Community richness step", "Species richness", "Community R_0",
          "Mouse T_1", "Trend"],
         [[sweep_rich.labels[k], Int(sweep_rich.gradient[k]), sweep_rich.r0[k],
           sweep_rich.focal_type_reproduction[k],
           k == 1 ? :baseline : sweep_rich.classification] for k in 1:4];
         digits=4)
```

| Community richness step | Species richness | Community R_0 | Mouse T_1 |      Trend |
|:------------------------|-----------------:|--------------:|----------:|-----------:|
| Mouse only              |                1 |        3.1667 |    3.1667 | `baseline` |
| \+ Chipmunk             |                2 |        2.0797 |    2.4363 | `dilution` |
| \+ Squirrel             |                3 |        1.3772 |    1.4576 | `dilution` |
| \+ Opossum              |                4 |         1.054 |    1.0623 | `dilution` |

``` julia
plt_dil = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.plot!(plt_dil[1], sweep_dil.gradient, sweep_dil.r0;
            label="Frequency-dep. (:dilution)", color=:steelblue, lw=2.5)
Plots.plot!(plt_dil[1], sweep_amp.gradient, sweep_amp.r0;
            label="Density-dep. (:amplification)", color=:firebrick, lw=2.5, ls=:dash)
Plots.hline!(plt_dil[1], [1.0]; label="Threshold R_0 = 1", color=:black, ls=:dot, lw=1.2)
Plots.xlabel!(plt_dil[1], "Added non-reservoir host density")
Plots.ylabel!(plt_dil[1], "Community R_0")
Plots.title!(plt_dil[1], "Dilution vs. Amplification")

Plots.bar!(plt_dil[2], sweep_rich.labels, sweep_rich.r0;
           color=[:firebrick, :darkorange, :goldenrod, :steelblue], legend=false,
           xrotation=20, ylabel="Community R_0",
           title="Lyme Assemblage Richness Gradient")
Plots.hline!(plt_dil[2], [1.0]; color=:black, ls=:dot, lw=1.2)
png_figure(plt_dil)
```

![](01_ecology_multihost_ngm_and_dilution_effect_files/figure-commonmark/cell-6-output-1.png)

Under frequency-dependent transmission, expanding the mammal assemblage
from 1 to 4 species cuts $R_0$ from `3.17` down to `1.05` (`-66.7%`,
`:dilution`), and adding sufficient opossum density pushes the pathogen
cleanly below the invasion threshold $R_0 = 1$. Under density-dependent
transmission, adding chipmunks steadily drives $R_0$ upward
(`:amplification`).

## Part 3: Bacaër & Guernaoui (2006) seasonal Floquet $R_0$ vs. time averaging

When vector abundance or host–vector contact rate oscillates seasonally
with amplitude $\epsilon \in [0, 1)$,
$$F(t) = \begin{pmatrix} 0 & \beta_{vh,0}(1 + \epsilon \cos 2\pi t) \\ \beta_{hv,0}(1 + \epsilon \cos 2\pi t) & 0 \end{pmatrix}, \qquad V = \operatorname{diag}(r_h, \mu_v),$$
the time-averaged matrix $\bar{F}$ is completely independent of
seasonality $\epsilon$! Yet **Bacaër & Guernaoui (2006)** proved that
when generation times are shorter than one year (such as
mosquito/sandfly mortality $\mu_v = 36\text{ yr}^{-1}$, lifespan ~10
days, and host recovery $r_h = 12\text{ yr}^{-1}$, mean infectious
period ~1 month), the true periodic basic reproduction number
$R_0^{\text{Floquet}}$ exceeds $\bar{R}_0$ (by up to ~8% here at
$\epsilon = 0.95$) — and crosses the invasion threshold $R_0 = 1$ even
when $\bar{R}_0 < 1$!

We sweep seasonal amplitude $\epsilon \in [0, 0.95]$ in a sub-threshold
time-averaged system ($\bar{R}_0 = 0.96 < 1$):

``` julia
eps_grid = collect(0.0:0.1:0.9)
push!(eps_grid, 0.95)
V_seas = [12.0 0.0; 0.0 36.0]
# Choose beta_vh0 * beta_hv0 / (12 * 36) = 0.96^2 => time-averaged R_0 = 0.96 < 1!
b_vh0 = 24.0
b_hv0 = (0.96^2 * 12.0 * 36.0) / b_vh0

r0_floquet = Float64[]
r0_avg = Float64[]
rho_one = Float64[]
for eps in eps_grid
    sf = seasonal_floquet_r0(t -> [0.0 b_vh0 * (1.0 + eps * cos(2π * t));
                                   b_hv0 * (1.0 + eps * cos(2π * t)) 0.0],
                             t -> V_seas, 1.0; n_steps=200)
    push!(r0_floquet, sf.r0)
    push!(r0_avg, sf.time_averaged_r0)
    push!(rho_one, maximum(abs, eigvals(sf.monodromy_at_one)))
end

md_table(["Seasonal amplitude ε", "Time-averaged R̄0", "Exact Floquet R0",
          "Relative bias (%)", "ρ(Φ(T; 1))", "Invasion?"],
         [Any[eps_grid[k], r0_avg[k], r0_floquet[k],
              100.0 * (r0_floquet[k] - r0_avg[k]) / r0_avg[k],
              rho_one[k], r0_floquet[k] > 1.0] for k in [1, 3, 5, 7, 9, 11]];
         digits=4)
```

| Seasonal amplitude ε | Time-averaged R̄0 | Exact Floquet R0 | Relative bias (%) | ρ(Φ(T; 1)) | Invasion? |
|:---|---:|---:|---:|---:|---:|
| 0 | 0.96 | 0.96 | 0 | 0.4886 | \- |
| 0.2 | 0.96 | 0.9624 | 0.2502 | 0.5112 | \- |
| 0.4 | 0.96 | 0.9701 | 1.0557 | 0.5899 | \- |
| 0.6 | 0.96 | 0.9849 | 2.5949 | 0.7691 | \- |
| 0.8 | 0.96 | 1.0098 | 5.1892 | 1.1824 | yes |
| 0.95 | 0.96 | 1.0375 | 8.0766 | 1.8824 | yes |

``` julia
plt_fl = Plots.plot(eps_grid, r0_floquet; label="Exact Floquet R_0", color=:firebrick,
                    lw=2.5, marker=:circle, ms=4)
Plots.plot!(plt_fl, eps_grid, r0_avg; label="Time-averaged R̄_0 = 0.96",
            color=:steelblue, lw=2, ls=:dash)
Plots.hline!(plt_fl, [1.0]; label="Threshold R_0 = 1", color=:black, ls=:dot, lw=1.2)
Plots.xlabel!(plt_fl, "Seasonal forcing amplitude ε")
Plots.ylabel!(plt_fl, "Basic reproduction number")
Plots.title!(plt_fl, "Bacaër & Guernaoui (2006): Seasonal Forcing Drives Invasion Above R_0 = 1")
png_figure(plt_fl)
```

![](01_ecology_multihost_ngm_and_dilution_effect_files/figure-commonmark/cell-8-output-1.png)

Look at that transition: although the time-averaged reproduction number
sits safely below unity at $\bar{R}_0 = 0.96$ across the entire
amplitude range, once seasonal forcing exceeds $\epsilon \approx 0.7$,
the exact Floquet $R_0$ crosses above $1.0$ (time-averaging
underestimates $R_0$ by up to ~8% here, enough to hide an outbreak when
$\bar{R}_0 = 0.96$ is just below $1$) (with disease-free monodromy
spectral radius $\rho(\Phi(T; 1)) > 1$), demonstrating why naive
time-averaging severely underestimates seasonal outbreak risk.

## References

- Bacaër, N. & Guernaoui, S. (2006). The epidemic threshold of
  vector-borne diseases with seasonality. *Journal of Mathematical
  Biology*, 53(3), 421–436.
- Diekmann, O., Heesterbeek, J. A. P. & Roberts, M. G. (2010). The
  construction of next-generation matrices for compartmental epidemic
  models. *Journal of the Royal Society Interface*, 7(47), 873–885.
- Dobson, A. (2004). Population dynamics of pathogens with multiple host
  species. *The American Naturalist*, 164(S5), S64–S78.
- Keesing, F., Holt, R. D. & Ostfeld, R. S. (2006). Effects of species
  diversity on disease risk. *Ecology Letters*, 9(4), 485–498.
- Roberts, M. G. & Heesterbeek, J. A. P. (2003). A new method for
  estimating the effort required to control an infectious disease.
  *Proceedings of the Royal Society B*, 270(1522), 1359–1363.
- Wang, W. & Zhao, X.-Q. (2008). Threshold dynamics for compartmental
  epidemic models in periodic environments. *Journal of Dynamics and
  Differential Equations*, 20(3), 699–717.
