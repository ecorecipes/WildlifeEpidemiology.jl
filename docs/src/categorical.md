# Categorical Blueprint (`CategoricalWildlifeEpidemiology.jl`)

`WildlifeEpidemiology.jl` follows **ADR 0009**: the core package is strictly Catlab-free
(zero `Catlab`, `GATlab`, or `ACSets` dependencies, and zero use of reserved categorical
names such as `compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`, `dom`, `codom`,
`regret`, `regrets`, or `ConvergenceError`), while exposing exact positive-cone splitting
laws, stoichiometric conservation invariants, and surveillance-channel morphisms that lift
cleanly into a thin companion package **`CategoricalWildlifeEpidemiology.jl`**.

This page documents the mathematical structures verified directly by algebraic law tests in
`test/test_algebraic_laws.jl`.

---

## 1. Next-Generation Decomposition as a Positive-Cone Splitting

At any disease-free equilibrium (DFE) of a compartmental wildlife disease model
([`MultiHostEnvModel`](@ref), [`RossMacdonaldModel`](@ref), [`CWDPrionModel`](@ref), or
the invading subsystem of [`CoinfectionModel`](@ref)), the infected-compartment Jacobian
admits a canonical **regular splitting** on the nonnegative orthant $\mathbb{R}_{\ge 0}^n$
(Diekmann, Heesterbeek & Roberts 2010; van den Driessche & Watmough 2002):

```math
J_{\mathrm{inf}} \;=\; F - V, \qquad F \ge 0, \qquad V^{-1} \ge 0.
```

Here $F$ is a positive linear endomorphism encoding **new infections** and $V$ is a
nonsingular M-matrix whose inverse $V^{-1} = \int_0^\infty e^{-V t}\,dt \ge 0$ maps an
initial infected pulse to total expected residence times across infected compartments. The
**Next-Generation Matrix** $K = F V^{-1}$ is a nonnegative linear endomorphism on the
infected cone whose Perron–Frobenius spectral radius $R_0 = \rho(K)$ satisfies four exact
order-theoretic laws verified in `test/test_algebraic_laws.jl`:

1. **Perron–Frobenius threshold equivalence**:
   ```math
   R_0 < 1 \iff s(F - V) < 0, \qquad R_0 = 1 \iff s(F - V) = 0, \qquad R_0 > 1 \iff s(F - V) > 0,
   ```
   where $s(A) = \max_i \operatorname{Re}(\lambda_i(A))$ is the spectral abscissa.
2. **Cone monotonicity and scaling homogeneity**:
   ```math
   0 \le F_1 \le F_2 \;\Longrightarrow\; R_0(F_1, V) \le R_0(F_2, V), \qquad
   V_1 \le V_2 \;\Longrightarrow\; R_0(F, V_1) \ge R_0(F, V_2),
   ```
   and $R_0(\alpha F, \beta V) = (\alpha / \beta) R_0(F, V)$ for all $\alpha \ge 0, \beta > 0$.
3. **Elasticity normalisation**: for $R_0 > 0$ with left/right Perron eigenvectors $v, w \ge 0$,
   the elasticity matrix $E_{ij} = \frac{K_{ij}}{R_0} \frac{v_i w_j}{v^\top w}$ satisfies
   $\sum_{i, j} E_{ij} = 1$.
4. **Roberts–Heesterbeek (2003) Schur-complement targeting (`type_reproduction_number`)**:
   for a diagonal projection $P$ onto targeted hosts, whenever the complementary
   subcommunity satisfies $\rho((I - P) K) < 1$, the targeted operator
   $M_P = P K (I - (I - P) K)^{-1}$ is nonnegative, obeys the exact threshold equivalence
   $T_P = \rho(M_P) > 1 \iff R_0 > 1$, and scaling targeted rows of $K$ by $1 / T_P$ moves
   the community spectral radius identically to $1$.

---

## 2. Periodic Floquet Monodromy Functor (`seasonal_floquet_r0`)

For a $T$-periodic linearised infected subsystem $\dot{x} = (F(t) - V(t)) x$, the evolution
family $\Phi(t; \lambda)$ solving $\dot{\Phi} = (\frac{1}{\lambda} F(t) - V(t)) \Phi$ with
$\Phi(0; \lambda) = I$ defines a positive-cone monodromy operator on $\mathbb{R}_{\ge 0}^n$
(Bacaër & Guernaoui 2006; Wang & Zhao 2008).

- **Threshold equivalence**: $\rho(\Phi(T; 1)) < 1 \iff R_0^{\mathrm{Floquet}} < 1$.
- **Autonomous reduction**: whenever $F(t) \equiv F_0$ and $V(t) \equiv V_0$ are constant,
  $\Phi(T; \lambda) = \exp(T (\frac{1}{\lambda} F_0 - V_0))$, so
  [`seasonal_floquet_r0`](@ref) recovers static [`next_generation_matrix`](@ref)
  $R_0 = \rho(F_0 V_0^{-1})$ identically (`< 1e-10`).

---

## 3. Open Reaction / Stock-and-Flow Conservation & Positivity

Closed compartmental epidemic systems ([`MultiHostEnvModel`](@ref) with $\mu = \alpha = c = 0$
and [`CoinfectionModel`](@ref) with $\mu = \alpha_1 = \alpha_2 = \alpha_{12} = 0$) are
instances of **open stock-and-flow / Petri-net mass-action diagrams** whose internal
stoichiometry matrix $S$ obeys the exact species-conservation cokernel invariant
$c_i^\top S = \mathbf{0}^\top$ for every host species $i$:

- Closed `:SIR`, `:SEIR`, and `:SIRS` multi-host models conserve each species' population
  $S_i(t) + E_i(t) + I_i(t) + R_i(t) = N_{0,i}$ to `< 1e-13` under fixed-step RK4.
- Closed 4-compartment `:SIS` and 9-compartment `:SIR` coinfection models conserve total
  host population to `< 1e-13`.
- Non-negativity of all compartments is preserved along every trajectory.

---

## 4. Compact-Support Thermal Performance Functors & Surveillance Channels

- **Thermal performance curves** ([`BriereTPC`](@ref), [`QuadraticTPC`](@ref)) are
  nonnegative continuous functions supported strictly on $(T_{\min}, T_{\max})$, vanishing
  identically outside $[T_{\min}, T_{\max}]$ and attaining a unique interior maximum at
  [`tpc_optimum`](@ref) where [`tpc_derivative`](@ref) vanishes to `< 1e-12`.
- **Sentinel surveillance channels** ([`sentinel_surveillance_channel`](@ref)) lift
  imperfect diagnostic testing ($\mathrm{Se}, \mathrm{Sp}$) into exact column-stochastic
  Markov kernels (`EcologicalMonitoring.ObservationChannel`), preserving exact `Rational`
  arithmetic and composing directly with Bayesian inversion and `DecisionAnalysis` EVSI.

---

## 5. Mapping Core Primitives to `CategoricalWildlifeEpidemiology.jl`

| `WildlifeEpidemiology.jl` (Catlab-free core) | `CategoricalWildlifeEpidemiology.jl` (Catlab layer) |
|---|---|
| [`MultiHostEnvModel`](@ref) / [`CoinfectionModel`](@ref) | Open Petri-net / Stock-and-Flow `DecoratedCospan` with cokernel conservation witness |
| [`NextGenerationMatrix`](@ref) (`F`, `V`, `K = F V⁻¹`) | Regular positive-cone splitting morphism on $\mathbf{Cone}_+$ |
| [`type_reproduction_number`](@ref) | Feedback / traced Schur-complement operator $P K (I - (I - P) K)^{-1}$ |
| [`seasonal_floquet_r0`](@ref) | Periodic monodromy functor on $S^1$-indexed positive cones |
| [`sentinel_surveillance_channel`](@ref) | Exact stochastic kernel morphism in $\mathbf{FinStoch}$ / `MarkovCategories` |
| [`disease_decision_problem`](@ref) | Decision-pipeline morphism into `CategoricalDecisionAnalysis` |
| `ResilienceCore.linearise` / `derivation_ledger` | Tangent-bundle linearisation & provenance audit functor |
