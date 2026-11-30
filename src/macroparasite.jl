# Anderson & May (1978) / May & Anderson (1978) / Dobson & Hudson (1992)
# host–macroparasite dynamics with negative-binomial overdispersion k,
# parasite-induced host mortality alpha, fecundity reduction delta, and optional
# explicit free-living infective stage L(t).

"""
    AndersonMayMacroparasiteModel(; a, b, alpha, delta = 0.0, lambda, mu, gamma, beta,
                                  k, carrying_capacity = Inf, include_larvae = false,
                                  H0 = 10.0, M0 = 5.0, L0 = nothing)

Immutable **Anderson & May (1978)** (*J. Anim. Ecol.* 47:219–247) / **Dobson & Hudson
(1992)** wildlife host–macroparasite ODE model tracking host density `H(t)` and mean
parasite burden `M(t) = P(t) / H(t)` (plus explicit free-living infective larvae `L(t)` when
`include_larvae = true`).

With negative-binomial overdispersion `k > 0` (clumping factor `(k + 1) / k`), host growth
rate `r = a - b`, transmission half-saturation density `H_0 = gamma / beta`, and optional
logistic host carrying capacity `K = carrying_capacity`:

- **2D quasi-steady-state (`include_larvae = false`, state `[H, M]`)**:
  ```math
  \\frac{dH}{dt} = \\left(r\\left(1 - \\frac{H}{K}\\right) - (\\alpha + \\delta) M\\right) H,
  ```
  ```math
  \\frac{dM}{dt} = M \\left(\\frac{\\lambda H}{H_0 + H} - (\\mu + a + \\alpha) + r\\frac{H}{K} - \\left(\\frac{\\alpha}{k} - \\delta\\right) M\\right).
  ```
- **3D explicit free-living infective stage (`include_larvae = true`, state `[H, M, L]`)**:
  ```math
  \\frac{dM}{dt} = \\beta L - \\left(\\mu + a + \\alpha - r\\frac{H}{K}\\right) M - \\left(\\frac{\\alpha}{k} - \\delta\\right) M^2,
  ```
  ```math
  \\frac{dL}{dt} = \\lambda H M - (\\gamma + \\beta H) L.
  ```
"""
struct AndersonMayMacroparasiteModel
    a::Float64
    b::Float64
    alpha::Float64
    delta::Float64
    lambda::Float64
    mu::Float64
    gamma::Float64
    beta::Float64
    k::Float64
    carrying_capacity::Float64
    include_larvae::Bool
    initial_state::Vector{Float64}
end

function AndersonMayMacroparasiteModel(;
                                       a::Real,
                                       b::Real,
                                       alpha::Real,
                                       delta::Real=0.0,
                                       lambda::Real,
                                       mu::Real,
                                       gamma::Real,
                                       beta::Real,
                                       k::Real,
                                       carrying_capacity::Real=Inf,
                                       include_larvae::Bool=false,
                                       H0::Real=10.0,
                                       M0::Real=5.0,
                                       L0::Union{Nothing,Real}=nothing)
    af, bf, alf, delf = Float64(a), Float64(b), Float64(alpha), Float64(delta)
    lamf, muf, gamf, betf = Float64(lambda), Float64(mu), Float64(gamma), Float64(beta)
    kf, Kf = Float64(k), Float64(carrying_capacity)
    h0f, m0f = Float64(H0), Float64(M0)

    (isfinite(af) && af > 0.0) ||
        throw(TransmissionDomainError("host birth rate a must be finite and positive, got $a";
                                      parameter=:a))
    (isfinite(bf) && bf >= 0.0) ||
        throw(TransmissionDomainError("host mortality b must be finite and nonnegative, got $b";
                                      parameter=:b))
    (isfinite(alf) && alf >= 0.0) ||
        throw(TransmissionDomainError("parasite-induced mortality alpha must be nonnegative, got $alpha";
                                      parameter=:alpha))
    (isfinite(delf) && delf >= 0.0) ||
        throw(TransmissionDomainError("fecundity reduction delta must be nonnegative, got $delta";
                                      parameter=:delta))
    (alf + delf > 0.0) ||
        throw(TransmissionDomainError("require alpha + delta > 0"; parameter=:alpha))
    (isfinite(lamf) && lamf > 0.0) ||
        throw(TransmissionDomainError("parasite egg/larva production lambda must be positive, got $lambda";
                                      parameter=:lambda))
    (isfinite(muf) && muf >= 0.0) ||
        throw(TransmissionDomainError("adult parasite mortality mu must be nonnegative, got $mu";
                                      parameter=:mu))
    (muf + bf + alf > 0.0) ||
        throw(TransmissionDomainError("total parasite mortality mu + b + alpha must be positive";
                                      parameter=:mu))
    (isfinite(gamf) && gamf > 0.0) ||
        throw(TransmissionDomainError("infective-stage mortality gamma must be positive, got $gamma";
                                      parameter=:gamma))
    (isfinite(betf) && betf > 0.0) ||
        throw(TransmissionDomainError("transmission rate beta must be positive, got $beta";
                                      parameter=:beta))
    (isfinite(kf) && kf > 0.0) ||
        throw(TransmissionDomainError("negative-binomial aggregation k must be positive, got $k";
                                      parameter=:k))
    (Kf > 0.0 && !isnan(Kf)) ||
        throw(TransmissionDomainError("carrying_capacity must be positive or Inf, got $carrying_capacity";
                                      parameter=:carrying_capacity))
    (isfinite(h0f) && h0f > 0.0) ||
        throw(TransmissionDomainError("initial host density H0 must be positive, got $H0";
                                      parameter=:H0))
    (isfinite(m0f) && m0f >= 0.0) ||
        throw(TransmissionDomainError("initial mean burden M0 must be nonnegative, got $M0";
                                      parameter=:M0))

    u0 = if include_larvae
        l0f = L0 === nothing ? (lamf * h0f * m0f / (gamf + betf * h0f)) : Float64(L0)
        (isfinite(l0f) && l0f >= 0.0) ||
            throw(TransmissionDomainError("initial free-living larvae L0 must be nonnegative, got $l0f";
                                          parameter=:L0))
        Float64[h0f, m0f, l0f]
    else
        Float64[h0f, m0f]
    end
    return AndersonMayMacroparasiteModel(af, bf, alf, delf, lamf, muf, gamf, betf, kf, Kf,
                                         include_larvae, u0)
end

"""
    macroparasite_r0(model::AndersonMayMacroparasiteModel; H = nothing) -> Float64

Exact basic reproduction number of a macroparasite at host density `H`:

```math
R_0(H) = \\frac{\\lambda}{\\mu + b + \\alpha} \\cdot \\frac{\\beta H}{\\gamma + \\beta H}.
```

Defaults to `H = carrying_capacity` when finite, else `H = model.initial_state[1]`.
"""
function macroparasite_r0(model::AndersonMayMacroparasiteModel;
                          H::Union{Nothing,Real}=nothing)
    Hf = if H !== nothing
        Float64(H)
    elseif isfinite(model.carrying_capacity)
        model.carrying_capacity
    else
        model.initial_state[1]
    end
    (isfinite(Hf) && Hf >= 0.0) ||
        throw(TransmissionDomainError("host density H must be finite and nonnegative, got $Hf";
                                      parameter=:H))
    return (model.lambda / (model.mu + model.b + model.alpha)) *
           (model.beta * Hf / (model.gamma + model.beta * Hf))
end

"""
    macroparasite_thresholds(model::AndersonMayMacroparasiteModel) -> NamedTuple

Compute exact Anderson & May (1978) and Dobson & Hudson (1992) analytical persistence,
regulation, and stability thresholds and equilibria for `model`:

- `r0`: `R_0` at `carrying_capacity` (if finite) or `H0`.
- `r0_max`: asymptotic `R_0(∞) = lambda / (mu + b + alpha)`.
- `H_half`: transmission half-saturation density `H_0 = gamma / beta`.
- `H_threshold`: minimum host density `H_T` required for parasite persistence (`R_0(H) > 1`),
  or `Inf` if `r0_max <= 1`.
- `clumping_factor`: `(k + 1) / k`.
- `can_persist`: whether `r0_max > 1` (and `R_0(K) > 1` when `K < ∞`).
- `can_regulate`: whether parasites can regulate an exponentially growing host population
  (`lambda - (mu + b + alpha) > (a - b) * (alpha / (alpha + delta)) * (k + 1) / k` when `a > b`).
- `regulation_margin`: `(lambda - (mu + b + alpha)) - (a - b) * (alpha / (alpha + delta)) * (k + 1) / k`.
- `stability_margin`: `alpha / k - delta` (positive implies local stability in the 2D
  unregulated model; negative triggers Dobson–Hudson host–parasite limit cycles!).
- `equilibrium_exists`: whether an interior endemic equilibrium `(H*, M*, P*, L*)` exists.
- `H_star`, `M_star`, `P_star`, `L_star`: exact interior equilibrium values (`NaN` if none).
"""
function macroparasite_thresholds(model::AndersonMayMacroparasiteModel)
    r = model.a - model.b
    c0 = model.mu + model.b + model.alpha
    H_half = model.gamma / model.beta
    r0_max = model.lambda / c0
    r0 = macroparasite_r0(model)
    H_threshold = r0_max > 1.0 ? (H_half / (r0_max - 1.0)) : Inf
    clump = (model.k + 1.0) / model.k

    mort_share = model.alpha / (model.alpha + model.delta)
    reg_margin = (model.lambda - c0) - max(0.0, r) * mort_share * clump
    stab_margin = model.alpha / model.k - model.delta

    can_persist = isfinite(model.carrying_capacity) ? (r0 > 1.0) : (r0_max > 1.0)
    can_regulate = (r > 0.0) && (reg_margin > 0.0)

    H_star = NaN
    M_star = NaN
    P_star = NaN
    L_star = NaN
    eq_exists = false

    if r > 0.0
        if isinf(model.carrying_capacity)
            if can_regulate
                c1 = r * mort_share * clump
                H_star = ((c0 + c1) * H_half) / (model.lambda - c0 - c1)
                M_star = r / (model.alpha + model.delta)
                P_star = H_star * M_star
                L_star = model.lambda * P_star / (model.gamma + model.beta * H_star)
                eq_exists = true
            end
        else
            K = model.carrying_capacity
            if r0 > 1.0
                c1 = r * mort_share * clump
                # Solve (c1/K) H^2 + (lambda - c0 - c1 + c1*H_half/K) H - (c0 + c1)*H_half = 0
                qa = c1 / K
                qb = model.lambda - c0 - c1 + c1 * H_half / K
                qc = -(c0 + c1) * H_half
                if qa > 1e-15
                    disc = max(0.0, qb * qb - 4.0 * qa * qc)
                    H_star = (-qb + sqrt(disc)) / (2.0 * qa)
                else
                    H_star = -qc / qb
                end
                if 0.0 < H_star < K
                    M_star = r * (1.0 - H_star / K) / (model.alpha + model.delta)
                    P_star = H_star * M_star
                    L_star = model.lambda * P_star / (model.gamma + model.beta * H_star)
                    eq_exists = true
                else
                    H_star = NaN
                end
            end
        end
    end

    return (; r0, r0_max, H_half, H_threshold, clumping_factor=clump, can_persist,
            can_regulate, regulation_margin=reg_margin, stability_margin=stab_margin,
            equilibrium_exists=eq_exists, H_star, M_star, P_star, L_star)
end

"""
    macroparasite_burden_distribution(mean_burden::Real, k::Real) -> NegativeBinomial{Float64}

Return the `Distributions.NegativeBinomial` individual-host parasite burden distribution
with mean `mean_burden > 0` and overdispersion parameter `k > 0` (variance
`mean_burden + mean_burden^2 / k`, prevalence `1 - (1 + mean_burden / k)^(-k)`).
"""
function macroparasite_burden_distribution(mean_burden::Real, k::Real)
    m = Float64(mean_burden)
    kf = Float64(k)
    (isfinite(m) && m > 0.0) ||
        throw(TransmissionDomainError("mean_burden must be positive, got $mean_burden";
                                      parameter=:mean_burden))
    (isfinite(kf) && kf > 0.0) ||
        throw(TransmissionDomainError("aggregation parameter k must be positive, got $k";
                                      parameter=:k))
    p_nb = kf / (kf + m)
    return NegativeBinomial(kf, p_nb)
end

"""
    macroparasite_prevalence(mean_burden::Real, k::Real) -> Float64

Exact proportion of hosts harbouring at least one parasite under a negative-binomial burden
distribution with mean `mean_burden >= 0` and clumping parameter `k > 0`:
`1 - (1 + mean_burden / k)^(-k)` (computed stably via `expm1` / `log1p`).
"""
function macroparasite_prevalence(mean_burden::Real, k::Real)
    m = Float64(mean_burden)
    kf = Float64(k)
    (isfinite(m) && m >= 0.0) ||
        throw(TransmissionDomainError("mean_burden must be nonnegative, got $mean_burden";
                                      parameter=:mean_burden))
    (isfinite(kf) && kf > 0.0) ||
        throw(TransmissionDomainError("aggregation parameter k must be positive, got $k";
                                      parameter=:k))
    m == 0.0 && return 0.0
    return -expm1(-kf * log1p(m / kf))
end

"""
    macroparasite_rhs(model::AndersonMayMacroparasiteModel, u::AbstractVector,
                      t::Real = 0.0) -> Vector

Right-hand side `du/dt` of [`AndersonMayMacroparasiteModel`](@ref) in smooth `(H, M)` or
`(H, M, L)` coordinates, compatible with `ForwardDiff` automatic differentiation.
"""
function macroparasite_rhs(model::AndersonMayMacroparasiteModel, u::AbstractVector,
                           t::Real=0.0)
    _ = t
    expected = model.include_larvae ? 3 : 2
    length(u) == expected ||
        throw(DimensionMismatch("state length $(length(u)) != expected $expected"))
    H = u[1]
    M = u[2]
    r = model.a - model.b
    dd = isinf(model.carrying_capacity) ? zero(H) : (H / model.carrying_capacity)
    dH = (r * (one(H) - dd) - (model.alpha + model.delta) * M) * H
    quad_coeff = model.alpha / model.k - model.delta
    if model.include_larvae
        L = u[3]
        dM = model.beta * L - (model.mu + model.a + model.alpha - r * dd) * M -
             quad_coeff * M * M
        dL = model.lambda * H * M - (model.gamma + model.beta * H) * L
        return [dH, dM, dL]
    end
    H_half = model.gamma / model.beta
    uptake = model.lambda * H / (H_half + H)
    dM = M * (uptake - (model.mu + model.a + model.alpha - r * dd) - quad_coeff * M)
    return [dH, dM]
end

"""
    MacroparasiteSimulation

Immutable output of [`simulate_macroparasite`](@ref).

Fields:
- `times::Vector{Float64}`: time grid.
- `H::Vector{Float64}`: host density trajectory.
- `M::Vector{Float64}`: mean parasite burden trajectory.
- `P::Vector{Float64}`: total parasite population `P = H .* M`.
- `L::Vector{Float64}`: free-living infective stage trajectory (explicit in 3D, or
  quasi-steady-state `lambda * P / (gamma + beta * H)` in 2D).
- `prevalence::Vector{Float64}`: negative-binomial infection prevalence `1 - (1 + M/k)^(-k)`.
- `states::Matrix{Float64}`: raw state trajectory matrix (`n_times × dim`).
- `model::AndersonMayMacroparasiteModel`: immutable model specification.
"""
struct MacroparasiteSimulation
    times::Vector{Float64}
    H::Vector{Float64}
    M::Vector{Float64}
    P::Vector{Float64}
    L::Vector{Float64}
    prevalence::Vector{Float64}
    states::Matrix{Float64}
    model::AndersonMayMacroparasiteModel
end

struct _MacroparasiteRHSWrap
    model::AndersonMayMacroparasiteModel
end
(w::_MacroparasiteRHSWrap)(u, t) = macroparasite_rhs(w.model, u, t)

"""
    simulate_macroparasite(model::AndersonMayMacroparasiteModel;
                           tspan = (0.0, 50.0), dt = 0.01,
                           u0 = nothing, clamp_nonnegative = false) -> MacroparasiteSimulation

Integrate [`AndersonMayMacroparasiteModel`](@ref) with the built-in fixed-step RK4 solver.
"""
function simulate_macroparasite(model::AndersonMayMacroparasiteModel;
                                tspan::Tuple{Real,Real}=(0.0, 50.0),
                                dt::Real=0.01,
                                u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                clamp_nonnegative::Bool=false)
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    length(init) == length(model.initial_state) ||
        throw(DimensionMismatch("u0 length $(length(init)) != state dimension $(length(model.initial_state))"))
    times, states = _rk4_integrate(_MacroparasiteRHSWrap(model), init, tspan, dt;
                                   clamp_nonnegative)
    H = copy(states[:, 1])
    M = copy(states[:, 2])
    P = H .* M
    L = if model.include_larvae
        copy(states[:, 3])
    else
        Float64[(model.lambda * P[i]) / (model.gamma + model.beta * max(H[i], 0.0))
                for i in eachindex(times)]
    end
    prev = Float64[macroparasite_prevalence(max(M[i], 0.0), model.k)
                   for i in eachindex(times)]
    return MacroparasiteSimulation(times, H, M, P, L, prev, states, model)
end
