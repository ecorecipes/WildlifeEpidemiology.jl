# Chronic Wasting Disease Prion Persistence, Contact-Network Outbreaks, Sentinel Surveillance, and Management Decisions
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Almberg et al. (2011) CWD environmental-prion dynamics &
  `ResilienceCore`](#part-1-almberg-et-al-2011-cwd-environmental-prion-dynamics--resiliencecore)
- [Part 2: Contact-network Gillespie SSA outbreaks
  (`Graphs.jl`)](#part-2-contact-network-gillespie-ssa-outbreaks-graphsjl)
- [Part 3: Sentinel surveillance (`EcologicalMonitoring`) & management
  decisions
  (`DecisionAnalysis`)](#part-3-sentinel-surveillance-ecologicalmonitoring--management-decisions-decisionanalysis)
- [References](#references)

## About this case study

**Chronic Wasting Disease (CWD)** is a fatal, always-lethal
transmissible spongiform encephalopathy of North American and European
cervids (mule deer, white-tailed deer, elk, and moose). **Miller et
al. (2006)** (*PLoS ONE* 1:e11) and **Almberg et al. (2011)** (*PLoS
ONE* 6:e19896) demonstrated why CWD is notoriously difficult to
eradicate: infected deer shed infectious prions throughout life *and*
deposit a massive pulse of long-lived soil prions upon death
(`τ_E ≈ 0.1–0.25 yr⁻¹`, half-life 3–7 years).

In this integrated case study we wire `WildlifeEpidemiology.jl` live
into three companion packages of the `ecorecipes` ecosystem:

1.  **CWD prion persistence & `ResilienceCore.jl`**: compare rapid
    vs. slow soil-prion decay (`CWDPrionModel`), decompose
    $R_0 = R_{0,\text{direct}} + R_{0,\text{env}}$, and linearise
    baseline vs. controlled equilibria via `ResilienceCore.linearise`
    and `derivation_ledger`.
2.  **Contact-network Gillespie SSA outbreaks (`Graphs.jl`)**: contrast
    deterministic NIMFA mean-field ODEs against seeded stochastic
    Gillespie SSA ensembles across clustered cervid social networks,
    quantifying the spectral epidemic threshold
    $R_0^{\text{net}} = (\beta / \gamma) \lambda_{\max}(A)$.
3.  **Sentinel surveillance (`EcologicalMonitoring.jl`) & management
    decisions (`DecisionAnalysis.jl`)**: build a Rogan–Gladen
    imperfect-diagnostic hunter-harvest `ObservationChannel`
    (`sentinel_surveillance_channel`), compute Bayesian
    freedom-from-disease posteriors, and wrap `DiseaseManagementProblem`
    into a `DecisionAnalysis.DecisionProblem` comparing non-selective
    harvest, selective culling, carcass-removal biosecurity,
    vaccination, and integrated management — together with exact
    **Expected Value of Sample Information (EVSI)** for sentinel
    testing!

## Part 1: Almberg et al. (2011) CWD environmental-prion dynamics & `ResilienceCore`

We construct a cervid herd (`K = 1000`, `a = 0.45 yr⁻¹`,
`μ = 0.15 yr⁻¹`, disease-free density `S* = 666.7`, CWD mortality
`α = 0.55 yr⁻¹`) and compare three soil-prion persistence regimes
(`τ_E ∈ {0.50, 0.15, 0.08} yr⁻¹`, corresponding to environmental prion
half-lives of `1.4`, `4.6`, and `8.7` years):

``` julia
using WildlifeEpidemiology
using DecisionAnalysis
using EcologicalMonitoring
using Graphs
using LinearAlgebra
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))

tau_grid = [0.50, 0.15, 0.08]
tau_labels = ["Fast decay (t1/2 = 1.4 yr)", "Intermediate (t1/2 = 4.6 yr)",
              "Persistent soil prions (t1/2 = 8.7 yr)"]
cwd_models = [CWDPrionModel(; tau_E=te) for te in tau_grid]
cwd_sims = [simulate_cwd(m; tspan=(0.0, 40.0), dt=0.02) for m in cwd_models]

rows_cwd = map(zip(tau_labels, tau_grid, cwd_models, cwd_sims)) do (lbl, te, m, sim)
    ngm = cwd_ngm(m)
    S_star = cwd_dfe(m)[1]
    r0_dir = (m.beta_direct * S_star) / (m.mu + m.alpha)
    r0_env = ngm.r0 - r0_dir
    cj = ResilienceCore.linearise(m)
    return [lbl, te, r0_dir, r0_env, ngm.r0, -ResilienceCore.resilience(cj),
            sim.N[end], 100.0 * sim.prevalence[end]]
end

md_table(["Soil-prion regime", "τ_E (yr⁻¹)", "R_0 direct", "R_0 env", "Total R_0",
          "DFE growth s(J)", "Deer at yr 40", "Prev. yr 40 (%)"],
         rows_cwd; digits=3)
```

| Soil-prion regime | τ_E (yr⁻¹) | R_0 direct | R_0 env | Total R_0 | DFE growth s(J) | Deer at yr 40 | Prev. yr 40 (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Fast decay (t1/2 = 1.4 yr) | 0.5 | 0.476 | 2.133 | 2.61 | 0.433 | 353.809 | 26.619 |
| Intermediate (t1/2 = 4.6 yr) | 0.15 | 0.476 | 7.111 | 7.587 | 0.613 | 160.449 | 35.66 |
| Persistent soil prions (t1/2 = 8.7 yr) | 0.08 | 0.476 | 13.333 | 13.81 | 0.653 | 49.605 | 41.919 |

Notice the stark Almberg et al. (2011) mechanism: direct deer-to-deer
transmission alone has `R_0,direct = 0.476 < 1` (unable to sustain CWD
by itself!). It is the long-lived environmental soil-prion reservoir
(`R_0,env = 2.13` to `13.33`) that drives total `R_0` far above unity
and depresses deer abundance over decades.

We can also attach a provenance audit ledger to our intermediate CWD
model via `ResilienceCore.derivation_ledger`:

``` julia
cwd_base = cwd_models[2]  # tau_E = 0.15 yr^-1 (t1/2 = 4.6 yr)
led_cwd = ResilienceCore.derivation_ledger(cwd_base; name=:cwd_almberg_baseline)
md_table(["Ledger property", "Value"],
         [["Ledger name", led_cwd.model_name],
          ["Events recorded", length(led_cwd.events)],
          ["DFE residual error bound", ResilienceCore.total_error_bound(led_cwd)],
          ["Baseline R_0", cwd_ngm(cwd_base).r0]];
         digits=5)
```

| Ledger property          |                  Value |
|:-------------------------|-----------------------:|
| Ledger name              | `cwd_almberg_baseline` |
| Events recorded          |                      1 |
| DFE residual error bound |                      0 |
| Baseline R_0             |                 7.5873 |

``` julia
plt_cwd = Plots.plot(layout=(1, 2), size=(760, 340))
cols = [:steelblue, :darkorange, :firebrick]
for k in 1:3
    Plots.plot!(plt_cwd[1], cwd_sims[k].times, cwd_sims[k].N; label=tau_labels[k],
                color=cols[k], lw=2.5)
    Plots.plot!(plt_cwd[2], cwd_sims[k].times, 100.0 .* cwd_sims[k].prevalence;
                label=tau_labels[k], color=cols[k], lw=2.5)
end
Plots.xlabel!(plt_cwd[1], "Time (years)")
Plots.ylabel!(plt_cwd[1], "Total deer density N(t)")
Plots.title!(plt_cwd[1], "Herd Decline Under Prion Persistence")
Plots.xlabel!(plt_cwd[2], "Time (years)")
Plots.ylabel!(plt_cwd[2], "CWD prevalence (%)")
Plots.title!(plt_cwd[2], "Endemic CWD Prevalence")
png_figure(plt_cwd)
```

![](03_ecology_cwd_prion_network_and_management_decisions_files/figure-commonmark/cell-4-output-1.png)

## Part 2: Contact-network Gillespie SSA outbreaks (`Graphs.jl`)

Cervid social structure consists of tightly connected matrilineal family
groups linked by dispersing males. We build a 24-node clustered cervid
contact network (three 8-deer social groups joined by dispersal
bridges), compute its exact spectral threshold
$R_0^{\text{net}} = (\beta / \gamma) \lambda_{\max}(A)$, and compare
deterministic NIMFA ODE trajectories against 80 seeded continuous-time
Gillespie SSA realisations:

``` julia
# Construct 24-node cervid social network: 3 dense 8-node family groups + dispersal bridges
g_deer = SimpleGraph(24)
for grp in 0:2
    base = 8 * grp
    for i in 1:8, j in (i + 1):8
        if (i <= 4 && j <= 4) || (abs(i - j) <= 2) || (i == 1 && j == 8)
            add_edge!(g_deer, base + i, base + j)
        end
    end
end
# Dispersal bridges connecting the three social groups
for (u, v) in ((4, 9), (8, 17), (12, 20), (16, 21))
    add_edge!(g_deer, u, v)
end

net_base = NetworkEpidemicModel(g_deer; model_type=:SIR, beta=0.075, gamma=0.25,
                                initial_infected=[1])
net_bio = apply_action(net_base, BiosecurityAction(0.55))  # 55% contact reduction (fencing)

thr_base = network_epidemic_threshold(net_base)
thr_bio = network_epidemic_threshold(net_bio)

ode_base = simulate_network_ode(net_base; tspan=(0.0, 25.0), dt=0.05)
ode_bio = simulate_network_ode(net_bio; tspan=(0.0, 25.0), dt=0.05)

ens_base = simulate_network_ssa_ensemble(net_base; n_replicates=80, tmax=25.0,
                                         outbreak_fraction=0.2, rng=Xoshiro(2026))
ens_bio = simulate_network_ssa_ensemble(net_bio; n_replicates=80, tmax=25.0,
                                        outbreak_fraction=0.2, rng=Xoshiro(2026))

md_table(["Network scenario", "λ_max(A)", "⟨k²⟩ / ⟨k⟩", "Spectral R_0",
          "SSA mean final size", "Major outbreak prob."],
         [["Baseline cervid social network", thr_base.spectral_radius,
           thr_base.heterogeneity_ratio, thr_base.r0_spectral,
           ens_base.mean_final_size, ens_base.outbreak_probability],
          ["Contact biosecurity (-55% β)", thr_bio.spectral_radius,
           thr_bio.heterogeneity_ratio, thr_bio.r0_spectral,
           ens_bio.mean_final_size, ens_bio.outbreak_probability]];
         digits=3)
```

| Network scenario | λ_max(A) | ⟨k²⟩ / ⟨k⟩ | Spectral R_0 | SSA mean final size | Major outbreak prob. |
|:---|---:|---:|---:|---:|---:|
| Baseline cervid social network | 4.332 | 4.306 | 1.299 | 2.775 | 0.188 |
| Contact biosecurity (-55% β) | 4.332 | 4.306 | 0.585 | 1.575 | 0.025 |

``` julia
plt_net = Plots.plot(layout=(1, 2), size=(760, 340))
for r in 1:15
    rep = ens_base.replicates[r]
    Plots.plot!(plt_net[1], rep.times, rep.I_count; label=r == 1 ? "SSA trajectories (n=15)" : false,
                color=:firebrick, alpha=0.28, lw=1.2)
end
Plots.plot!(plt_net[1], ode_base.times, ode_base.expected_infected;
            label="NIMFA ODE E[I(t)]", color=:black, lw=2.5)
Plots.xlabel!(plt_net[1], "Time")
Plots.ylabel!(plt_net[1], "Infected deer")
Plots.title!(plt_net[1], "Baseline Network: SSA vs. NIMFA ODE")

Plots.histogram!(plt_net[2], [r.final_size for r in ens_base.replicates];
                 bins=0:2:24, alpha=0.65, color=:firebrick, label="Baseline (R_0=$(round(thr_base.r0_spectral; digits=2)))")
Plots.histogram!(plt_net[2], [r.final_size for r in ens_bio.replicates];
                 bins=0:2:24, alpha=0.65, color=:steelblue, label="Biosecurity (R_0=$(round(thr_bio.r0_spectral; digits=2)))")
Plots.xlabel!(plt_net[2], "Outbreak final size (deer out of 24)")
Plots.ylabel!(plt_net[2], "Replicates (out of 80)")
Plots.title!(plt_net[2], "Final-Size Distribution (80 SSA Runs)")
png_figure(plt_net)
```

![](03_ecology_cwd_prion_network_and_management_decisions_files/figure-commonmark/cell-6-output-1.png)

Notice the classic stochastic network epidemiology phenomenon: even with
$R_0^{\text{net}} > 1$, early stochastic fade-out produces a bimodal
final-size distribution (minor sparks vs. major multi-group epidemics),
whereas NIMFA ODEs provide an analytical upper bound on expected
prevalence; reducing contact transmission by 55% collapses the
major-outbreak probability sharply.

## Part 3: Sentinel surveillance (`EcologicalMonitoring`) & management decisions (`DecisionAnalysis`)

A wildlife agency faces three uncertain CWD states of nature in a
management unit:

- `:absent` (0% prevalence, prior `0.50`),
- `:early_incursion` (2.5% prevalence, `I0 = 16`, `E0 = 4`, prior
  `0.30`), and
- `:endemic` (15% prevalence, `I0 = 100`, `E0 = 45`, prior `0.20`).

Before committing to a 25-year control programme, the agency can run
hunter-harvest sentinel testing (`sensitivity = 0.85`,
`specificity = 0.995`) on `n ∈ {10, 25, 50, 100}` deer. We build the
exact `EcologicalMonitoring.ObservationChannel` via
`sentinel_surveillance_channel`, evaluate Bayesian freedom-from-disease
posteriors, and solve the full `DecisionAnalysis.DecisionProblem`
(including exact EVPI and EVSI):

``` julia
prior_cwd = [0.50, 0.30, 0.20]
prev_states = (; absent=0.0, early_incursion=0.025, endemic=0.15)

# Evaluate sentinel channels across sample sizes
n_grid = [10, 25, 50, 100]
channels = [sentinel_surveillance_channel(prev_states; n_sampled=n,
                                          sensitivity=0.85, specificity=0.995)
            for n in n_grid]

# Build CWD DiseaseManagementProblem -> DecisionAnalysis.DecisionProblem
cwd_actions = [
    :bau => no_intervention,
    :nonselective_harvest => CullingAction(0.20; selective=false),
    :selective_cull => CullingAction(0.50; selective=true, bycatch_rate=0.02),
    :carcass_biosecurity => BiosecurityAction(0.85),
    :vaccination => VaccinationAction(0.18),
    :integrated => CompositeDiseaseAction(:integrated,
                                          [CullingAction(0.40; selective=true, bycatch_rate=0.01),
                                           BiosecurityAction(0.85)]),
]
cwd_scenarios = [
    :absent => (; I0=0.0, E0=0.0),
    :early_incursion => (; I0=16.0, E0=4.0),
    :endemic => (; I0=100.0, E0=45.0),
]
# Programme costs measured in equivalent healthy-deer units over the 25-year horizon
action_costs = Dict(
    :bau => 0.0,
    :nonselective_harvest => 15.0,
    :selective_cull => 55.0,
    :carcass_biosecurity => 35.0,
    :vaccination => 70.0,
    :integrated => 85.0,
)

mgmt_prob = DiseaseManagementProblem(cwd_base, cwd_actions, cwd_scenarios;
                                     weights=prior_cwd, tspan=(0.0, 25.0), dt=0.05,
                                     action_costs=action_costs,
                                     utility=:final_healthy)
dp = disease_decision_problem(mgmt_prob; baseline=:bau)

labelled_table("Action / Scenario", DecisionAnalysis.action_labels(dp.payoff),
               DecisionAnalysis.state_labels(dp.payoff), dp.payoff.Q; digits=1)
```

| Action / Scenario      | `absent` | `early_incursion` | `endemic` |
|:-----------------------|---------:|------------------:|----------:|
| `bau`                  |    666.7 |              55.1 |      65.4 |
| `nonselective_harvest` |      220 |              49.6 |      23.3 |
| `selective_cull`       |    567.3 |              39.7 |      64.2 |
| `carcass_biosecurity`  |    631.7 |             174.2 |     165.3 |
| `vaccination`          |    596.7 |             161.2 |     119.7 |
| `integrated`           |    559.5 |               355 |     248.8 |

``` julia
res_eu = DecisionAnalysis.decide(dp, DecisionAnalysis.MaxExpectedUtility())
res_mm = DecisionAnalysis.decide(dp, DecisionAnalysis.Maximin())
res_mr = DecisionAnalysis.decide(dp, DecisionAnalysis.MinimaxRegret())
v_evpi = DecisionAnalysis.evpi(dp)

chosen_score(res) = res.scores[findfirst(==(DecisionAnalysis.first_choice(res)), res.actions)]

md_table(["Decision rule", "Recommended action", "Rule value / score"],
         [["MaxExpectedUtility", DecisionAnalysis.first_choice(res_eu), chosen_score(res_eu)],
          ["Maximin (worst-case)", DecisionAnalysis.first_choice(res_mm), chosen_score(res_mm)],
          ["MinimaxRegret", DecisionAnalysis.first_choice(res_mr), chosen_score(res_mr)],
          ["EVPI (upper bound on info)", :perfect_info, v_evpi]];
         digits=2)
```

| Decision rule              | Recommended action | Rule value / score |
|:---------------------------|-------------------:|-------------------:|
| MaxExpectedUtility         |       `integrated` |             435.98 |
| Maximin (worst-case)       |       `integrated` |              248.8 |
| MinimaxRegret              |       `integrated` |             107.21 |
| EVPI (upper bound on info) |     `perfect_info` |               53.6 |

Now we wire each sentinel `ObservationChannel` directly into
`DecisionAnalysis.Experiment` (at a per-sample laboratory testing cost
of `0.35` healthy-deer-equivalent units per deer) to compute exact
Bayesian freedom-from-disease posteriors, Shannon mutual information,
**EVSI**, and **Expected Net Benefit of Sampling (ENBS = EVSI − cost)**:

``` julia
cost_per_sample = 0.35
rows_surv = map(zip(n_grid, channels)) do (n, ch)
    post_neg = EcologicalMonitoring.posterior_belief(prior_cwd, ch, :none_detected)
    mi_bits = EcologicalMonitoring.shannon_mutual_information(prior_cwd, ch)
    exp_n = DecisionAnalysis.Experiment(ch; cost=cost_per_sample * n)
    v_evsi = DecisionAnalysis.evsi(dp, exp_n)
    v_enbs = DecisionAnalysis.enbs(dp, exp_n)
    return [n, ch.likelihood[2, 2], post_neg[1], mi_bits, v_evsi, cost_per_sample * n, v_enbs]
end

md_table(["Sentinel n", "P(det given early)", "P(absent given 0 pos.)", "I(Θ; Y) bits",
          "EVSI", "Survey cost", "ENBS"],
         rows_surv; digits=3)
```

| Sentinel n | P(det given early) | P(absent given 0 pos.) | I(Θ; Y) bits | EVSI | Survey cost | ENBS |
|:---|---:|---:|---:|---:|---:|---:|
| 10 | 0.233 | 0.63 | 0.268 | 0 | 3.5 | -3.5 |
| 25 | 0.484 | 0.733 | 0.371 | 3.393 | 8.75 | -5.357 |
| 50 | 0.734 | 0.829 | 0.363 | 17.743 | 17.5 | 0.243 |
| 100 | 0.929 | 0.934 | 0.314 | 26.098 | 35 | -8.902 |

``` julia
n_fine = collect(5:5:120)
evsi_vals = Float64[]
enbs_vals = Float64[]
pfree_vals = Float64[]
for n in n_fine
    ch_n = sentinel_surveillance_channel(prev_states; n_sampled=n,
                                         sensitivity=0.85, specificity=0.995)
    exp_n = DecisionAnalysis.Experiment(ch_n; cost=cost_per_sample * n)
    push!(evsi_vals, DecisionAnalysis.evsi(dp, exp_n))
    push!(enbs_vals, DecisionAnalysis.enbs(dp, exp_n))
    push!(pfree_vals, EcologicalMonitoring.posterior_belief(prior_cwd, ch_n, :none_detected)[1])
end

plt_voi = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.plot!(plt_voi[1], n_fine, evsi_vals; label="EVSI(n)", color=:steelblue, lw=2.5)
Plots.plot!(plt_voi[1], n_fine, enbs_vals; label="ENBS(n) = EVSI - cost",
            color=:forestgreen, lw=2.5)
Plots.hline!(plt_voi[1], [v_evpi]; label="EVPI = $(round(v_evpi; digits=1))",
             color=:black, ls=:dot, lw=1.2)
Plots.hline!(plt_voi[1], [0.0]; label=false, color=:gray, ls=:dash, lw=1.0)
Plots.xlabel!(plt_voi[1], "Hunter-harvest sentinel sample size n")
Plots.ylabel!(plt_voi[1], "Value (healthy-deer equivalents)")
Plots.title!(plt_voi[1], "Surveillance Value of Information")

Plots.plot!(plt_voi[2], n_fine, pfree_vals; label="P(absent | 0 positive)",
            color=:darkorange, lw=2.5)
Plots.hline!(plt_voi[2], [prior_cwd[1]]; label="Prior P(absent) = 0.50",
             color=:gray, ls=:dash, lw=1.2)
Plots.xlabel!(plt_voi[2], "Hunter-harvest sentinel sample size n")
Plots.ylabel!(plt_voi[2], "Posterior probability of freedom")
Plots.title!(plt_voi[2], "Bayesian Freedom-from-Disease")
png_figure(plt_voi)
```

![](03_ecology_cwd_prion_network_and_management_decisions_files/figure-commonmark/cell-10-output-1.png)

This end-to-end pipeline demonstrates the complete wildlife disease
management loop: mechanistic CWD prion dynamics (`WildlifeEpidemiology`)
→ equilibrium stability & audit (`ResilienceCore`) →
imperfect-diagnostic sentinel observation channel
(`EcologicalMonitoring`) → value-of-information optimal sample sizing
and intervention selection (`DecisionAnalysis`), showing that an
intermediate sentinel survey achieves a strictly positive ENBS before
deploying costly integrated culling and carcass biosecurity.

## References

- Almberg, E. S., Cross, P. C., Johnson, C. J., Heisey, D. M. &
  Richards, B. J. (2011). Modeling routes of chronic wasting disease
  transmission: environmental prion persistence promotes deer population
  decline and extinction. *PLoS ONE*, 6(5), e19896.
- Martin, P. A. J., Cameron, A. R. & Greiner, M. (2007). Demonstrating
  freedom from disease using multiple complex data sources 1: a new
  methodology based on scenario trees. *Preventive Veterinary Medicine*,
  79(2–4), 71–97.
- Miller, M. W., Hobbs, N. T. & Tavener, S. J. (2006). Dynamics of prion
  disease transmission in mule deer. *Ecological Applications*, 16(6),
  2208–2214.
- Rogan, W. J. & Gladen, B. (1978). Estimating prevalence from the
  results of a screening test. *American Journal of Epidemiology*,
  107(1), 71–76.
