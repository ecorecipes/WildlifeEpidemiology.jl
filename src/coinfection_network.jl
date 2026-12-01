# Two-pathogen coinfection dynamics (SIR / SIS with cross-immunity or facilitation and
# coinfection mortality synergy) and contact-network epidemics (deterministic NIMFA ODEs
# and exact seeded continuous-time Gillespie SSA via Graphs.jl).

# ==============================================================================
# 1. Two-Pathogen Coinfection Model (SIR / SIS)
# ==============================================================================

"""
    CoinfectionModel(; variant = :SIS, transmission_mode = :frequency,
                     beta1, beta2, gamma1, gamma2,
                     sigma12 = 1.0, sigma21 = 1.0,
                     kappa1 = 1.0, kappa2 = 1.0,
                     mu = 0.0, recruitment = nothing,
                     alpha1 = 0.0, alpha2 = 0.0, alpha12 = nothing,
                     N0 = 1.0, I1_0 = 0.01, I2_0 = 0.01, I12_0 = 0.0,
                     initial_state = nothing)

Immutable 2-pathogen wildlife coinfection model supporting `:SIS` (4 compartments:
`[S, I1, I2, I12]`) and `:SIR` (9 compartments: `[S, I1, I2, I12, R1, R2, J12, J21, R12]`)
with:
- Susceptibility interaction modifiers `sigma12` (pathogen-1 exposed/infected hosts'
  susceptibility to pathogen 2) and `sigma21` (pathogen-2 hosts' susceptibility to
  pathogen 1): `< 1` encodes cross-immunity, `= 1` neutral independence, `> 1` facilitation.
- Coinfected infectiousness multipliers `kappa1, kappa2 >= 0` (default `1.0`).
- Disease-induced mortality rates `alpha1`, `alpha2`, and coinfection mortality `alpha12`
  (default `alpha1 + alpha2`; values `> alpha1 + alpha2` encode mortality synergy).

Closed models (`mu == 0`, `recruitment == 0`, `alpha1 == alpha2 == alpha12 == 0`) conserve
total host population to machine precision (`< 1e-13`).
"""
struct CoinfectionModel
    variant::Symbol
    transmission_mode::Symbol
    beta1::Float64
    beta2::Float64
    gamma1::Float64
    gamma2::Float64
    sigma12::Float64
    sigma21::Float64
    kappa1::Float64
    kappa2::Float64
    mu::Float64
    recruitment::Float64
    alpha1::Float64
    alpha2::Float64
    alpha12::Float64
    N0::Float64
    initial_state::Vector{Float64}
end

function CoinfectionModel(;
                          variant::Symbol=:SIS,
                          transmission_mode::Symbol=:frequency,
                          beta1::Real,
                          beta2::Real,
                          gamma1::Real,
                          gamma2::Real,
                          sigma12::Real=1.0,
                          sigma21::Real=1.0,
                          kappa1::Real=1.0,
                          kappa2::Real=1.0,
                          mu::Real=0.0,
                          recruitment::Union{Nothing,Real}=nothing,
                          alpha1::Real=0.0,
                          alpha2::Real=0.0,
                          alpha12::Union{Nothing,Real}=nothing,
                          N0::Real=1.0,
                          I1_0::Real=0.01,
                          I2_0::Real=0.01,
                          I12_0::Real=0.0,
                          initial_state::Union{Nothing,AbstractVector{<:Real}}=nothing)
    variant in (:SIS, :SIR) ||
        throw(ArgumentError("variant must be :SIS or :SIR, got :$variant"))
    transmission_mode in (:density, :frequency) ||
        throw(ArgumentError("transmission_mode must be :density or :frequency, got :$transmission_mode"))

    b1, b2 = Float64(beta1), Float64(beta2)
    g1, g2 = Float64(gamma1), Float64(gamma2)
    s12, s21 = Float64(sigma12), Float64(sigma21)
    k1, k2 = Float64(kappa1), Float64(kappa2)
    muf = Float64(mu)
    a1, a2 = Float64(alpha1), Float64(alpha2)
    a12 = alpha12 === nothing ? (a1 + a2) : Float64(alpha12)
    n0f = Float64(N0)

    (isfinite(b1) && b1 >= 0.0 && isfinite(b2) && b2 >= 0.0) ||
        throw(TransmissionDomainError("beta1 and beta2 must be finite and nonnegative";
                                      parameter=:beta1))
    (isfinite(g1) && g1 >= 0.0 && isfinite(g2) && g2 >= 0.0) ||
        throw(TransmissionDomainError("gamma1 and gamma2 must be finite and nonnegative";
                                      parameter=:gamma1))
    (isfinite(s12) && s12 >= 0.0 && isfinite(s21) && s21 >= 0.0) ||
        throw(TransmissionDomainError("sigma12 and sigma21 must be finite and nonnegative";
                                      parameter=:sigma12))
    (isfinite(k1) && k1 >= 0.0 && isfinite(k2) && k2 >= 0.0) ||
        throw(TransmissionDomainError("kappa1 and kappa2 must be finite and nonnegative";
                                      parameter=:kappa1))
    (isfinite(muf) && muf >= 0.0) ||
        throw(TransmissionDomainError("mu must be finite and nonnegative, got $mu";
                                      parameter=:mu))
    (isfinite(a1) && a1 >= 0.0 && isfinite(a2) && a2 >= 0.0 && isfinite(a12) &&
     a12 >= 0.0) ||
        throw(TransmissionDomainError("alpha1, alpha2, alpha12 must be finite and nonnegative";
                                      parameter=:alpha12))
    (g1 + muf + a1 > 0.0 && g2 + muf + a2 > 0.0) ||
        throw(TransmissionDomainError("each pathogen must have positive removal rate";
                                      parameter=:gamma1))
    (isfinite(n0f) && n0f > 0.0) ||
        throw(TransmissionDomainError("N0 must be positive, got $N0"; parameter=:N0))

    rec_f = recruitment === nothing ? (muf * n0f) : Float64(recruitment)
    (isfinite(rec_f) && rec_f >= 0.0) ||
        throw(TransmissionDomainError("recruitment must be finite and nonnegative";
                                      parameter=:recruitment))

    dim = variant === :SIS ? 4 : 9
    u0 = if initial_state !== nothing
        length(initial_state) == dim ||
            throw(DimensionMismatch("initial_state length $(length(initial_state)) != $dim for :$variant"))
        v = Float64.(initial_state)
        (all(isfinite, v) && minimum(v) >= 0.0) ||
            throw(TransmissionDomainError("initial_state must be finite and nonnegative";
                                          parameter=:initial_state))
        v
    else
        i1, i2, i12 = Float64(I1_0), Float64(I2_0), Float64(I12_0)
        (i1 >= 0.0 && i2 >= 0.0 && i12 >= 0.0 && i1 + i2 + i12 <= n0f + 1e-12) ||
            throw(TransmissionDomainError("I1_0 + I2_0 + I12_0 must lie in [0, N0]";
                                          parameter=:I1_0))
        s0 = max(0.0, n0f - i1 - i2 - i12)
        variant === :SIS ? Float64[s0, i1, i2, i12] :
        Float64[s0, i1, i2, i12, 0.0, 0.0, 0.0, 0.0, 0.0]
    end

    return CoinfectionModel(variant, transmission_mode, b1, b2, g1, g2, s12, s21, k1, k2,
                            muf, rec_f, a1, a2, a12, n0f, u0)
end

"""
    coinfection_r0(model::CoinfectionModel) -> NamedTuple

Compute single-pathogen basic reproduction numbers `(; r0_1, r0_2, r0_community)` at the
disease-free equilibrium `S* = recruitment / mu` (or `N0` for closed populations).
"""
function coinfection_r0(model::CoinfectionModel)
    N_dfe = model.mu > 0.0 ? (model.recruitment / model.mu) : model.N0
    scale = model.transmission_mode === :density ? N_dfe : 1.0
    r0_1 = (model.beta1 * scale) / (model.gamma1 + model.mu + model.alpha1)
    r0_2 = (model.beta2 * scale) / (model.gamma2 + model.mu + model.alpha2)
    return (; r0_1, r0_2, r0_community=max(r0_1, r0_2))
end

"""
    coinfection_resident_equilibrium(model::CoinfectionModel; resident = 1) -> NamedTuple

Compute the exact single-pathogen endemic equilibrium when only pathogen `resident ∈ (1, 2)`
is present. Returns `(; exists, r0_resident, S, I, R, N, state)` where `state` is the full
4-state (`:SIS`) or 9-state (`:SIR`) equilibrium vector.
"""
function coinfection_resident_equilibrium(model::CoinfectionModel; resident::Integer=1)
    resident in (1, 2) ||
        throw(ArgumentError("resident must be 1 or 2, got $resident"))
    beta_r = resident == 1 ? model.beta1 : model.beta2
    gamma_r = resident == 1 ? model.gamma1 : model.gamma2
    alpha_r = resident == 1 ? model.alpha1 : model.alpha2
    r0s = coinfection_r0(model)
    r0_r = resident == 1 ? r0s.r0_1 : r0s.r0_2
    dim = model.variant === :SIS ? 4 : 9

    if r0_r <= 1.0 + 1e-12
        N_dfe = model.mu > 0.0 ? (model.recruitment / model.mu) : model.N0
        st = zeros(Float64, dim)
        st[1] = N_dfe
        return (; exists=false, r0_resident=r0_r, S=N_dfe, I=0.0, R=0.0, N=N_dfe, state=st)
    end

    if model.variant === :SIR && model.mu <= 0.0
        # Closed SIR has no endemic equilibrium (pathogen burns out)
        st = zeros(Float64, dim)
        st[1] = model.N0
        return (; exists=false, r0_resident=r0_r, S=model.N0, I=0.0, R=0.0, N=model.N0,
                state=st)
    end

    exit_r = gamma_r + model.mu + alpha_r
    S_star = 0.0
    I_star = 0.0
    R_star = 0.0
    N_star = 0.0

    if model.variant === :SIS
        if model.mu == 0.0 && model.alpha1 == 0.0 && model.alpha2 == 0.0
            N_star = model.N0
            S_star = N_star / r0_r
            I_star = N_star - S_star
        elseif model.transmission_mode === :density
            S_star = exit_r / beta_r
            I_star = (model.recruitment - model.mu * S_star) / (model.mu + alpha_r)
            N_star = S_star + I_star
        else
            # Frequency-dependent SIS with demography:
            # S/N = exit_r / beta_r = 1/r0_r, I/N = 1 - 1/r0_r
            # Lambda = mu*S + (mu + alpha_r)*I = N * (mu + alpha_r*(1 - 1/r0_r))
            frac_S = exit_r / beta_r
            frac_I = 1.0 - frac_S
            N_star = model.recruitment / (model.mu + alpha_r * frac_I)
            S_star = frac_S * N_star
            I_star = frac_I * N_star
        end
    else
        # SIR with mu > 0: R = (gamma_r / mu) * I
        if model.transmission_mode === :density
            S_star = exit_r / beta_r
            # Lambda = mu*S + (gamma_r + mu + alpha_r)*I = mu*S + exit_r*I
            I_star = (model.recruitment - model.mu * S_star) / exit_r
            R_star = (gamma_r / model.mu) * I_star
            N_star = S_star + I_star + R_star
        else
            # Frequency-dependent SIR with demography:
            # S/N = exit_r / beta_r, and from dI/dt = 0 & dR/dt = 0:
            # (I + R)/N = 1 - S/N, R = (gamma_r/mu)*I => I/N = (1 - S/N) / (1 + gamma_r/mu)
            # Lambda = mu*S + exit_r*I
            frac_S = exit_r / beta_r
            frac_I = (1.0 - frac_S) / (1.0 + gamma_r / model.mu)
            frac_R = (gamma_r / model.mu) * frac_I
            N_star = model.recruitment / (model.mu * frac_S + exit_r * frac_I)
            S_star = frac_S * N_star
            I_star = frac_I * N_star
            R_star = frac_R * N_star
        end
    end

    st = zeros(Float64, dim)
    st[1] = S_star
    if resident == 1
        st[2] = I_star
        if model.variant === :SIR
            st[5] = R_star
        end
    else
        st[3] = I_star
        if model.variant === :SIR
            st[6] = R_star
        end
    end
    return (; exists=I_star > 0.0, r0_resident=r0_r, S=S_star, I=I_star, R=R_star,
            N=N_star, state=st)
end

"""
    coinfection_invasion_r0(model::CoinfectionModel; resident = 1) -> NamedTuple

Compute the exact **invasion reproduction number** `R_{0, inv | resident}` (for example
`R_{0, 2|1}` when `resident = 1`) via the Next-Generation Matrix of the invading pathogen
evaluated at the resident pathogen's endemic equilibrium.

Returns `(; invasion_r0, r0, r0_resident, r0_invader_alone, can_invade, ngm, resident_equilibrium)`,
where `r0` is a convenience alias equal to `invasion_r0`.
"""
function coinfection_invasion_r0(model::CoinfectionModel; resident::Integer=1)
    eq = coinfection_resident_equilibrium(model; resident)
    r0s = coinfection_r0(model)
    r0_inv_alone = resident == 1 ? r0s.r0_2 : r0s.r0_1
    eq.exists ||
        throw(TransmissionDomainError("resident pathogen $resident has no endemic equilibrium (R_0 = $(eq.r0_resident), mu = $(model.mu))";
                                      parameter=:beta1))

    beta_r = resident == 1 ? model.beta1 : model.beta2
    beta_i = resident == 1 ? model.beta2 : model.beta1
    gamma_r = resident == 1 ? model.gamma1 : model.gamma2
    gamma_i = resident == 1 ? model.gamma2 : model.gamma1
    alpha_i = resident == 1 ? model.alpha2 : model.alpha1
    sigma_ri = resident == 1 ? model.sigma12 : model.sigma21
    sigma_ir = resident == 1 ? model.sigma21 : model.sigma12
    kappa_i = resident == 1 ? model.kappa2 : model.kappa1

    N_scale = model.transmission_mode === :frequency ? eq.N : 1.0
    b_scale = beta_i / N_scale
    lam_r = (beta_r / N_scale) * eq.I

    if model.variant === :SIS
        # Invading compartments: [I_inv, I_12]
        F = Float64[b_scale * eq.S b_scale * kappa_i * eq.S;
                    b_scale * sigma_ri * eq.I b_scale * kappa_i * sigma_ri * eq.I]
        V = Float64[(gamma_i + model.mu + alpha_i + sigma_ir * lam_r) (-gamma_r);
                    (-sigma_ir * lam_r) (gamma_r + gamma_i + model.mu + model.alpha12)]
        inv_names = resident == 1 ? [:I2, :I12] : [:I1, :I12]
        ngm = next_generation_matrix(F, V; names=inv_names)
    else
        # Invading compartments: [I_inv, I_12, J_{r,inv}]
        F = Float64[b_scale * eq.S b_scale * kappa_i * eq.S b_scale * eq.S;
                    b_scale * sigma_ri * eq.I b_scale * kappa_i * sigma_ri * eq.I b_scale * sigma_ri * eq.I;
                    b_scale * sigma_ri * eq.R b_scale * kappa_i * sigma_ri * eq.R b_scale * sigma_ri * eq.R]
        V = Float64[(gamma_i + model.mu + alpha_i + sigma_ir * lam_r) 0.0 0.0;
                    (-sigma_ir * lam_r) (gamma_r + gamma_i + model.mu + model.alpha12) 0.0;
                    0.0 (-gamma_r) (gamma_i + model.mu + alpha_i)]
        inv_names = resident == 1 ? [:I2, :I12, :J12] : [:I1, :I12, :J21]
        ngm = next_generation_matrix(F, V; names=inv_names)
    end
    return (; invasion_r0=ngm.r0, r0=ngm.r0, r0_resident=eq.r0_resident,
            r0_invader_alone=r0_inv_alone, can_invade=ngm.r0 > 1.0, ngm,
            resident_equilibrium=eq)
end

"""
    coinfection_rhs(model::CoinfectionModel, u::AbstractVector, t::Real = 0.0) -> Vector

Right-hand side `du/dt` of [`CoinfectionModel`](@ref), compatible with `ForwardDiff`.
"""
function coinfection_rhs(model::CoinfectionModel, u::AbstractVector, t::Real=0.0)
    _ = t
    if model.variant === :SIS
        length(u) == 4 ||
            throw(DimensionMismatch("SIS CoinfectionModel state must have length 4, got $(length(u))"))
        S, I1, I2, I12 = u[1], u[2], u[3], u[4]
        N = S + I1 + I2 + I12
        inv_N = (model.transmission_mode === :frequency && N > zero(N)) ? (one(N) / N) :
                one(N)
        lam1 = model.beta1 * (I1 + model.kappa1 * I12) * inv_N
        lam2 = model.beta2 * (I2 + model.kappa2 * I12) * inv_N

        dS = model.recruitment - (lam1 + lam2) * S + model.gamma1 * I1 +
             model.gamma2 * I2 - model.mu * S
        dI1 = lam1 * S - model.sigma12 * lam2 * I1 -
              (model.gamma1 + model.mu + model.alpha1) * I1 + model.gamma2 * I12
        dI2 = lam2 * S - model.sigma21 * lam1 * I2 -
              (model.gamma2 + model.mu + model.alpha2) * I2 + model.gamma1 * I12
        dI12 = model.sigma12 * lam2 * I1 + model.sigma21 * lam1 * I2 -
               (model.gamma1 + model.gamma2 + model.mu + model.alpha12) * I12
        return [dS, dI1, dI2, dI12]
    end
    length(u) == 9 ||
        throw(DimensionMismatch("SIR CoinfectionModel state must have length 9, got $(length(u))"))
    S, I1, I2, I12, R1, R2, J12, J21, R12 = u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8],
                                            u[9]
    N = S + I1 + I2 + I12 + R1 + R2 + J12 + J21 + R12
    inv_N = (model.transmission_mode === :frequency && N > zero(N)) ? (one(N) / N) : one(N)
    lam1 = model.beta1 * (I1 + J21 + model.kappa1 * I12) * inv_N
    lam2 = model.beta2 * (I2 + J12 + model.kappa2 * I12) * inv_N

    dS = model.recruitment - (lam1 + lam2) * S - model.mu * S
    dI1 = lam1 * S - model.sigma12 * lam2 * I1 -
          (model.gamma1 + model.mu + model.alpha1) * I1
    dI2 = lam2 * S - model.sigma21 * lam1 * I2 -
          (model.gamma2 + model.mu + model.alpha2) * I2
    dI12 = model.sigma12 * lam2 * I1 + model.sigma21 * lam1 * I2 -
           (model.gamma1 + model.gamma2 + model.mu + model.alpha12) * I12
    dR1 = model.gamma1 * I1 - model.sigma12 * lam2 * R1 - model.mu * R1
    dR2 = model.gamma2 * I2 - model.sigma21 * lam1 * R2 - model.mu * R2
    dJ12 = model.gamma1 * I12 + model.sigma12 * lam2 * R1 -
           (model.gamma2 + model.mu + model.alpha2) * J12
    dJ21 = model.gamma2 * I12 + model.sigma21 * lam1 * R2 -
           (model.gamma1 + model.mu + model.alpha1) * J21
    dR12 = model.gamma2 * J12 + model.gamma1 * J21 - model.mu * R12
    return [dS, dI1, dI2, dI12, dR1, dR2, dJ12, dJ21, dR12]
end

"""
    CoinfectionSimulation

Immutable output of [`simulate_coinfection`](@ref).

Fields:
- `times::Vector{Float64}`: time grid.
- `states::Matrix{Float64}`: full state trajectory (`n_times × 4` for `:SIS`, `n_times × 9` for `:SIR`).
- `S::Vector{Float64}`: naive susceptible hosts.
- `I1_total::Vector{Float64}`: total hosts infected with pathogen 1 (`I1 + I12` for `:SIS`, `I1 + I12 + J21` for `:SIR`).
- `I2_total::Vector{Float64}`: total hosts infected with pathogen 2 (`I2 + I12` for `:SIS`, `I2 + I12 + J12` for `:SIR`).
- `I12::Vector{Float64}`: actively coinfected hosts.
- `total_population::Vector{Float64}`: total host density at every time point.
- `model::CoinfectionModel`: immutable model specification.
"""
struct CoinfectionSimulation
    times::Vector{Float64}
    states::Matrix{Float64}
    S::Vector{Float64}
    I1_total::Vector{Float64}
    I2_total::Vector{Float64}
    I12::Vector{Float64}
    total_population::Vector{Float64}
    model::CoinfectionModel
end

struct _CoinfectionRHSWrap
    model::CoinfectionModel
end
(w::_CoinfectionRHSWrap)(u, t) = coinfection_rhs(w.model, u, t)

"""
    simulate_coinfection(model::CoinfectionModel;
                         tspan = (0.0, 100.0), dt = 0.02,
                         u0 = nothing, clamp_nonnegative = false) -> CoinfectionSimulation

Integrate [`CoinfectionModel`](@ref) with the built-in fixed-step RK4 integrator.
"""
function simulate_coinfection(model::CoinfectionModel;
                              tspan::Tuple{Real,Real}=(0.0, 100.0),
                              dt::Real=0.02,
                              u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                              clamp_nonnegative::Bool=false)
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    length(init) == length(model.initial_state) ||
        throw(DimensionMismatch("u0 length $(length(init)) != $(length(model.initial_state))"))
    times, states = _rk4_integrate(_CoinfectionRHSWrap(model), init, tspan, dt;
                                   clamp_nonnegative)
    S = copy(states[:, 1])
    I12 = copy(states[:, 4])
    I1_tot = model.variant === :SIS ? (states[:, 2] .+ states[:, 4]) :
             (states[:, 2] .+ states[:, 4] .+ states[:, 8])
    I2_tot = model.variant === :SIS ? (states[:, 3] .+ states[:, 4]) :
             (states[:, 3] .+ states[:, 4] .+ states[:, 7])
    tot = vec(sum(states; dims=2))
    return CoinfectionSimulation(times, states, S, I1_tot, I2_tot, I12, tot, model)
end

# ==============================================================================
# 2. Contact-Network Epidemics (Graphs.jl NIMFA ODEs + Gillespie SSA)
# ==============================================================================

"""
    NetworkEpidemicModel(graph::AbstractGraph; weights = nothing,
                         model_type = :SIR, beta, gamma,
                         initial_infected = [1], initial_prob = nothing)
    NetworkEpidemicModel(weights::AbstractMatrix{<:Real};
                         model_type = :SIR, beta, gamma,
                         initial_infected = [1], initial_prob = nothing)

Immutable wildlife contact-network or metapopulation epidemic model built on `Graphs.jl`,
supporting both deterministic N-Intertwined Mean-Field Approximation (NIMFA) ODEs
([`simulate_network_ode`](@ref)) and exact continuous-time Gillespie Stochastic Simulation
Algorithm ([`simulate_network_ssa`](@ref)).

- `model_type`: `:SIR` or `:SIS`.
- `weights`: symmetric nonnegative `N × N` weighted contact matrix `A` (zero diagonal;
  defaults to the unweighted adjacency matrix of `graph`).
- `beta > 0`: per-unit-weight transmission rate.
- `gamma > 0`: per-node recovery rate.
"""
struct NetworkEpidemicModel
    graph::SimpleGraph{Int}
    weights::Matrix{Float64}
    model_type::Symbol
    beta::Float64
    gamma::Float64
    initial_infected::Vector{Int}
    initial_prob::Vector{Float64}
end

function _build_network_model(g::SimpleGraph{Int}, W::Matrix{Float64},
                              model_type::Symbol, beta::Real, gamma::Real,
                              initial_infected, initial_prob)
    model_type in (:SIR, :SIS) ||
        throw(ArgumentError("model_type must be :SIR or :SIS, got :$model_type"))
    bf, gf = Float64(beta), Float64(gamma)
    (isfinite(bf) && bf >= 0.0) ||
        throw(TransmissionDomainError("beta must be finite and nonnegative, got $beta";
                                      parameter=:beta))
    (isfinite(gf) && gf > 0.0) ||
        throw(TransmissionDomainError("gamma must be finite and positive, got $gamma";
                                      parameter=:gamma))
    n = nv(g)
    n >= 1 || throw(TransmissionDomainError("network must have at least 1 node";
                                            parameter=:graph))
    size(W) == (n, n) ||
        throw(DimensionMismatch("weights size $(size(W)) != ($n, $n)"))
    (all(isfinite, W) && minimum(W) >= 0.0) ||
        throw(TransmissionDomainError("weights must be finite and nonnegative";
                                      parameter=:weights))
    # Enforce zero diagonal and symmetry check
    for i in 1:n
        W[i, i] == 0.0 ||
            throw(TransmissionDomainError("contact weight matrix must have zero diagonal (W[$i,$i] = $(W[i,i]))";
                                          parameter=:weights))
        for j in (i + 1):n
            abs(W[i, j] - W[j, i]) <= 1e-12 ||
                throw(TransmissionDomainError("contact weight matrix must be symmetric";
                                              parameter=:weights))
        end
    end

    init_inf = sort(unique(Int[Int(v) for v in initial_infected]))
    all(v -> 1 <= v <= n, init_inf) ||
        throw(BoundsError(1:n, init_inf))

    p0 = if initial_prob !== nothing
        length(initial_prob) == n ||
            throw(DimensionMismatch("initial_prob length $(length(initial_prob)) != $n"))
        pv = Float64.(initial_prob)
        (all(isfinite, pv) && all(x -> 0.0 <= x <= 1.0, pv)) ||
            throw(TransmissionDomainError("initial_prob entries must lie in [0, 1]";
                                          parameter=:initial_prob))
        pv
    else
        pv = zeros(Float64, n)
        for v in init_inf
            pv[v] = 1.0
        end
        pv
    end
    return NetworkEpidemicModel(g, W, model_type, bf, gf, init_inf, p0)
end

function NetworkEpidemicModel(graph::AbstractGraph;
                              weights::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                              model_type::Symbol=:SIR,
                              beta::Real,
                              gamma::Real,
                              initial_infected::AbstractVector{<:Integer}=Int[1],
                              initial_prob::Union{Nothing,AbstractVector{<:Real}}=nothing)
    g = SimpleGraph{Int}(graph)
    n = nv(g)
    W = if weights === nothing
        mat = zeros(Float64, n, n)
        for e in edges(g)
            u, v = src(e), dst(e)
            u == v && continue
            mat[u, v] = 1.0
            mat[v, u] = 1.0
        end
        mat
    else
        Matrix{Float64}(weights)
    end
    return _build_network_model(g, W, model_type, beta, gamma, initial_infected,
                                initial_prob)
end

function NetworkEpidemicModel(weights::AbstractMatrix{<:Real};
                              model_type::Symbol=:SIR,
                              beta::Real,
                              gamma::Real,
                              initial_infected::AbstractVector{<:Integer}=Int[1],
                              initial_prob::Union{Nothing,AbstractVector{<:Real}}=nothing)
    n, m = size(weights)
    (n == m && n >= 1) ||
        throw(TransmissionDomainError("weights must be a non-empty square matrix";
                                      parameter=:weights))
    W = Matrix{Float64}(weights)
    g = SimpleGraph{Int}(n)
    for i in 1:n, j in (i + 1):n
        if W[i, j] > 0.0 || W[j, i] > 0.0
            add_edge!(g, i, j)
        end
    end
    return _build_network_model(g, W, model_type, beta, gamma, initial_infected,
                                initial_prob)
end

"""
    network_epidemic_threshold(model::NetworkEpidemicModel) -> NamedTuple

Compute exact spectral and degree-heterogeneity epidemic thresholds for `model`:

- `spectral_radius`: leading eigenvalue `λ_max(A)` of the symmetric contact weight matrix `A`.
- `r0_spectral`: quenched mean-field / NIMFA threshold `R_0 = (beta / gamma) * λ_max(A)`.
- `critical_beta`: spectral critical transmission rate `gamma / λ_max(A)`.
- `mean_degree`: mean weighted degree `⟨k⟩`.
- `second_moment_degree`: `⟨k²⟩`.
- `heterogeneity_ratio`: `⟨k²⟩ / ⟨k⟩` (infinite in scale-free limit; governs
  Pastor-Satorras & Vespignani 2001 threshold).
- `above_threshold`: `r0_spectral > 1.0`.
"""
function network_epidemic_threshold(model::NetworkEpidemicModel)
    lam_max = maximum(eigvals(Symmetric(model.weights)))
    lam_max = max(0.0, lam_max)
    r0_spec = (model.beta / model.gamma) * lam_max
    beta_c = lam_max > 0.0 ? (model.gamma / lam_max) : Inf
    strengths = vec(sum(model.weights; dims=2))
    k1 = mean(strengths)
    k2 = mean(x -> x * x, strengths)
    het = k1 > 0.0 ? (k2 / k1) : 0.0
    return (; spectral_radius=lam_max, r0_spectral=r0_spec, critical_beta=beta_c,
            mean_degree=k1, second_moment_degree=k2, heterogeneity_ratio=het,
            above_threshold=r0_spec > 1.0)
end

"""
    network_ode_rhs(model::NetworkEpidemicModel, u::AbstractVector, t::Real = 0.0) -> Vector

Right-hand side `du/dt` of the deterministic N-Intertwined Mean-Field Approximation (NIMFA)
ODE on `model`:
- `:SIS` (length `N`, state `p_i`): `dp_i/dt = beta * (1 - p_i) * Σ_j A_{ij} p_j - gamma * p_i`.
- `:SIR` (length `2N`, state `[s_1..s_N, i_1..i_N]`): `ds_k/dt = -beta * s_k * Σ_j A_{kj} i_j`,
  `di_k/dt = beta * s_k * Σ_j A_{kj} i_j - gamma * i_k`.
"""
function network_ode_rhs(model::NetworkEpidemicModel, u::AbstractVector, t::Real=0.0)
    _ = t
    n = nv(model.graph)
    T = promote_type(eltype(u), Float64)
    if model.model_type === :SIS
        length(u) == n ||
            throw(DimensionMismatch("SIS network ODE state length $(length(u)) != $n"))
        du = Vector{T}(undef, n)
        for i in 1:n
            pi = u[i]
            foi = zero(T)
            for j in 1:n
                wij = model.weights[i, j]
                wij != 0.0 && (foi += wij * u[j])
            end
            du[i] = model.beta * (one(T) - pi) * foi - model.gamma * pi
        end
        return du
    end
    length(u) == 2n ||
        throw(DimensionMismatch("SIR network ODE state length $(length(u)) != $(2n)"))
    du = Vector{T}(undef, 2n)
    for i in 1:n
        si = u[i]
        ii = u[n + i]
        foi = zero(T)
        for j in 1:n
            wij = model.weights[i, j]
            wij != 0.0 && (foi += wij * u[n + j])
        end
        inf_rate = model.beta * si * foi
        du[i] = -inf_rate
        du[n + i] = inf_rate - model.gamma * ii
    end
    return du
end

"""
    NetworkODESimulation

Immutable output of [`simulate_network_ode`](@ref).

Fields:
- `times::Vector{Float64}`: time grid.
- `S::Matrix{Float64}`: node susceptible probabilities (`n_times × N`).
- `I::Matrix{Float64}`: node infection probabilities (`n_times × N`).
- `R::Matrix{Float64}`: node recovered probabilities (`n_times × N`, zeros for `:SIS`).
- `expected_infected::Vector{Float64}`: `sum(I; dims=2)` at each time point.
- `expected_recovered::Vector{Float64}`: `sum(R; dims=2)` at each time point.
- `model::NetworkEpidemicModel`: immutable model specification.
"""
struct NetworkODESimulation
    times::Vector{Float64}
    S::Matrix{Float64}
    I::Matrix{Float64}
    R::Matrix{Float64}
    expected_infected::Vector{Float64}
    expected_recovered::Vector{Float64}
    model::NetworkEpidemicModel
end

struct _NetworkODERHSWrap
    model::NetworkEpidemicModel
end
(w::_NetworkODERHSWrap)(u, t) = network_ode_rhs(w.model, u, t)

"""
    simulate_network_ode(model::NetworkEpidemicModel;
                         tspan = (0.0, 30.0), dt = 0.02,
                         u0 = nothing, clamp_nonnegative = false) -> NetworkODESimulation

Integrate the deterministic NIMFA mean-field ODE for [`NetworkEpidemicModel`](@ref) using
the built-in fixed-step RK4 integrator.
"""
function simulate_network_ode(model::NetworkEpidemicModel;
                              tspan::Tuple{Real,Real}=(0.0, 30.0),
                              dt::Real=0.02,
                              u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                              clamp_nonnegative::Bool=false)
    n = nv(model.graph)
    init = if u0 !== nothing
        Float64.(u0)
    elseif model.model_type === :SIS
        copy(model.initial_prob)
    else
        vcat(1.0 .- model.initial_prob, copy(model.initial_prob))
    end
    times, states = _rk4_integrate(_NetworkODERHSWrap(model), init, tspan, dt;
                                   clamp_nonnegative)
    if model.model_type === :SIS
        I_mat = copy(states)
        S_mat = 1.0 .- I_mat
        R_mat = zeros(Float64, size(I_mat))
    else
        S_mat = states[:, 1:n]
        I_mat = states[:, (n + 1):(2n)]
        R_mat = 1.0 .- S_mat .- I_mat
    end
    exp_I = vec(sum(I_mat; dims=2))
    exp_R = vec(sum(R_mat; dims=2))
    return NetworkODESimulation(times, S_mat, I_mat, R_mat, exp_I, exp_R, model)
end

"""
    NetworkSSASimulation

Immutable output of one exact continuous-time Gillespie SSA trajectory on a
[`NetworkEpidemicModel`](@ref) from [`simulate_network_ssa`](@ref).

Fields:
- `times::Vector{Float64}`: event times starting at `0.0`.
- `S_count::Vector{Int}`: number of susceptible nodes after each event.
- `I_count::Vector{Int}`: number of infected nodes after each event.
- `R_count::Vector{Int}`: number of recovered nodes after each event.
- `final_states::Vector{Int}`: per-node final states (`0 = S`, `1 = I`, `2 = R`).
- `final_size::Int`: cumulative distinct nodes infected (`I + R` at end for `:SIR`;
  distinct nodes ever infected for `:SIS`).
- `peak_infected::Int`: maximum simultaneous infected nodes.
- `extinction_time::Float64`: time when `I_count` reaches `0` (`NaN` if still active at `tmax`).
- `n_events::Int`: total SSA events executed.
- `model::NetworkEpidemicModel`: immutable model specification.
"""
struct NetworkSSASimulation
    times::Vector{Float64}
    S_count::Vector{Int}
    I_count::Vector{Int}
    R_count::Vector{Int}
    final_states::Vector{Int}
    final_size::Int
    peak_infected::Int
    extinction_time::Float64
    n_events::Int
    model::NetworkEpidemicModel
end

"""
    simulate_network_ssa(model::NetworkEpidemicModel;
                         tmax = 50.0, rng = Xoshiro(1),
                         max_events = 1_000_000) -> NetworkSSASimulation

Simulate an exact continuous-time Markov chain epidemic on `model` via the direct-method
Gillespie Stochastic Simulation Algorithm (SSA). Fully deterministic for a given `rng`.
"""
function simulate_network_ssa(model::NetworkEpidemicModel;
                              tmax::Real=50.0,
                              rng::AbstractRNG=Xoshiro(1),
                              max_events::Integer=1_000_000)
    t_end = Float64(tmax)
    (isfinite(t_end) && t_end > 0.0) ||
        throw(ArgumentError("tmax must be finite and positive, got $tmax"))
    n = nv(model.graph)
    is_sir = model.model_type === :SIR

    # Precompute weighted neighbour lists for O(deg) propensity updates
    nbrs = [Int[] for _ in 1:n]
    nbr_w = [Float64[] for _ in 1:n]
    for i in 1:n
        for j in neighbors(model.graph, i)
            w = model.weights[i, j]
            if w > 0.0
                push!(nbrs[i], j)
                push!(nbr_w[i], w)
            end
        end
    end

    # State: 0 = S, 1 = I, 2 = R
    node_state = zeros(Int, n)
    ever_infected = falses(n)
    for v in model.initial_infected
        node_state[v] = 1
        ever_infected[v] = true
    end
    nI = length(model.initial_infected)
    nS = n - nI
    nR = 0

    # Per-node infection propensity (nonzero only when node is S)
    inf_rate = zeros(Float64, n)
    for v in model.initial_infected
        ns = nbrs[v]
        ws = nbr_w[v]
        for k in eachindex(ns)
            u = ns[k]
            if node_state[u] == 0
                inf_rate[u] += model.beta * ws[k]
            end
        end
    end
    total_inf = sum(inf_rate)

    times = Float64[0.0]
    S_hist = Int[nS]
    I_hist = Int[nI]
    R_hist = Int[nR]

    t = 0.0
    n_events = 0
    peak_I = nI
    ext_time = nI == 0 ? 0.0 : NaN

    while nI > 0 && n_events < max_events
        total_rec = model.gamma * nI
        total_rate = total_inf + total_rec
        total_rate <= 0.0 && break
        dt_ev = randexp(rng) / total_rate
        t_next = t + dt_ev
        if t_next > t_end
            break
        end
        t = t_next
        n_events += 1

        u_draw = rand(rng) * total_rate
        if u_draw < total_inf
            # Infection event: pick susceptible node proportional to inf_rate
            acc = 0.0
            chosen = 0
            for i in 1:n
                r_i = inf_rate[i]
                if r_i > 0.0
                    acc += r_i
                    if acc >= u_draw
                        chosen = i
                        break
                    end
                end
            end
            if chosen == 0
                # Numerical tail fallback
                for i in n:-1:1
                    if inf_rate[i] > 0.0
                        chosen = i
                        break
                    end
                end
            end
            node_state[chosen] = 1
            ever_infected[chosen] = true
            nS -= 1
            nI += 1
            peak_I = max(peak_I, nI)
            total_inf -= inf_rate[chosen]
            inf_rate[chosen] = 0.0
            ns = nbrs[chosen]
            ws = nbr_w[chosen]
            for k in eachindex(ns)
                nb = ns[k]
                if node_state[nb] == 0
                    inc = model.beta * ws[k]
                    inf_rate[nb] += inc
                    total_inf += inc
                end
            end
            total_inf = max(0.0, total_inf)
        else
            # Recovery event: pick uniformly among currently infected nodes
            target_k = rand(rng, 1:nI)
            seen = 0
            chosen = 0
            for i in 1:n
                if node_state[i] == 1
                    seen += 1
                    if seen == target_k
                        chosen = i
                        break
                    end
                end
            end
            nI -= 1
            if is_sir
                node_state[chosen] = 2
                nR += 1
            else
                node_state[chosen] = 0
                nS += 1
            end
            # Remove outgoing infection pressure from `chosen`
            ns = nbrs[chosen]
            ws = nbr_w[chosen]
            for k in eachindex(ns)
                nb = ns[k]
                if node_state[nb] == 0
                    dec = model.beta * ws[k]
                    inf_rate[nb] = max(0.0, inf_rate[nb] - dec)
                end
            end
            # If SIS, recompute incoming infection pressure to newly susceptible `chosen`
            if !is_sir
                inc_self = 0.0
                for k in eachindex(ns)
                    nb = ns[k]
                    if node_state[nb] == 1
                        inc_self += model.beta * ws[k]
                    end
                end
                inf_rate[chosen] = inc_self
            end
            total_inf = sum(inf_rate)
            if nI == 0
                ext_time = t
            end
        end

        push!(times, t)
        push!(S_hist, nS)
        push!(I_hist, nI)
        push!(R_hist, nR)
    end

    if nI > 0 && n_events >= max_events
        @warn "simulate_network_ssa reached max_events=$max_events before tmax=$t_end" t nI
    end
    final_sz = count(ever_infected)
    return NetworkSSASimulation(times, S_hist, I_hist, R_hist, node_state, final_sz, peak_I,
                                ext_time, n_events, model)
end

"""
    simulate_network_ssa_ensemble(model::NetworkEpidemicModel;
                                  n_replicates = 50, tmax = 50.0,
                                  outbreak_fraction = 0.1,
                                  rng = Xoshiro(1)) -> NamedTuple

Run `n_replicates` independent seeded Gillespie SSA realisations of `model` and return
summary statistics `(; n_replicates, mean_final_size, std_final_size, mean_peak_infected,
outbreak_probability, replicates)`.
"""
function simulate_network_ssa_ensemble(model::NetworkEpidemicModel;
                                       n_replicates::Integer=50,
                                       tmax::Real=50.0,
                                       outbreak_fraction::Real=0.1,
                                       rng::AbstractRNG=Xoshiro(1))
    nr = Int(n_replicates)
    nr >= 1 || throw(ArgumentError("n_replicates must be >= 1, got $n_replicates"))
    reps = Vector{NetworkSSASimulation}(undef, nr)
    sizes = Vector{Float64}(undef, nr)
    peaks = Vector{Float64}(undef, nr)
    n_nodes = nv(model.graph)
    thresh = max(length(model.initial_infected) + 1,
                 ceil(Int, Float64(outbreak_fraction) * n_nodes))
    n_outbreaks = 0
    for r in 1:nr
        sim = simulate_network_ssa(model; tmax, rng)
        reps[r] = sim
        sizes[r] = Float64(sim.final_size)
        peaks[r] = Float64(sim.peak_infected)
        sim.final_size >= thresh && (n_outbreaks += 1)
    end
    return (; n_replicates=nr, mean_final_size=mean(sizes),
            std_final_size=nr > 1 ? std(sizes) : 0.0,
            mean_peak_infected=mean(peaks),
            outbreak_probability=n_outbreaks / nr,
            replicates=reps)
end
