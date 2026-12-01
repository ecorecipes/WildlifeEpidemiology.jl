# Host-symbiont-pathogen epidemiological model (S-P-I and S-P-I-E) for probiotic /
# microbiome biocontrol with dosing, horizontal symbiont transfer, symbiont clearance,
# protective susceptibility reduction, discrete pulsed dosing, and thermal mismatch coupling.

"""
    SymbiontHostModel(; beta, gamma,
                      dosing_rate = 0.0, beta_p = 0.0, delta_p = 0.0,
                      efficacy = 0.8, transmission_mode = :density,
                      mu = 0.0, recruitment = nothing, alpha = 0.0,
                      shedding = 0.0, env_transmission = 0.0, env_decay = 0.0,
                      has_environment = nothing,
                      pathogen_tpc = nothing, probiotic_tpc = nothing,
                      temperature = 20.0,
                      N0 = 100.0, S0 = nothing, P0 = 0.0, I0 = 1.0, E0 = 0.0,
                      initial_state = nothing)

Immutable host–symbiont–pathogen model tracking uncolonised susceptible hosts (`S`),
probiotic/symbiont-colonised susceptible hosts (`P`), pathogen-infected hosts (`I`), and
an optional environmental pathogen pool (`E`):

```math
\\begin{aligned}
\\frac{dS}{dt} &= \\Lambda - \\lambda_I S - \\lambda_P S + \\delta_p P + \\gamma I - \\mu S, \\\\
\\frac{dP}{dt} &= \\lambda_P S - (1 - e_{\\text{eff}}) \\lambda_I P - (\\delta_p + \\mu) P, \\\\
\\frac{dI}{dt} &= \\lambda_I \\bigl(S + (1 - e_{\\text{eff}}) P\\bigr) - (\\gamma + \\mu + \\alpha) I, \\\\
\\frac{dE}{dt} &= \\eta I - \\delta_E E \\quad (\\text{when } \\text{has\\_environment}).
\\end{aligned}
```

Here ``\\lambda_P = \\phi_{\\text{eff}} + \\beta_{p,\\text{eff}} P / N_{\\text{scale}}`` combines
external probiotic dosing (`dosing_rate`) and horizontal symbiont transfer (`beta_p`),
`delta_p` is the symbiont loss rate, and `(1 - e_eff)` is the reduced pathogen
susceptibility of colonised hosts.

When thermal performance curves `pathogen_tpc` and/or `probiotic_tpc` (`<: AbstractTPC`)
are supplied, pathogen transmission rates scale by the pathogen's normalised thermal
performance ``r_{\\text{path}}(T)`` while probiotic efficacy, dosing, and horizontal
transfer scale by the probiotic's normalised thermal performance ``r_{\\text{prob}}(T)`` at
`temperature` (°C), capturing pathogen-versus-probiotic thermal mismatch directly.
"""
struct SymbiontHostModel
    transmission_mode::Symbol
    beta::Float64
    gamma::Float64
    dosing_rate::Float64
    beta_p::Float64
    delta_p::Float64
    efficacy::Float64
    mu::Float64
    recruitment::Float64
    alpha::Float64
    has_environment::Bool
    shedding::Float64
    env_transmission::Float64
    env_decay::Float64
    pathogen_tpc::Union{Nothing,AbstractTPC}
    probiotic_tpc::Union{Nothing,AbstractTPC}
    temperature::Float64
    initial_state::Vector{Float64}
end

function SymbiontHostModel(;
                           beta::Real,
                           gamma::Real,
                           dosing_rate::Real=0.0,
                           beta_p::Real=0.0,
                           delta_p::Real=0.0,
                           efficacy::Real=0.8,
                           transmission_mode::Symbol=:density,
                           mu::Real=0.0,
                           recruitment::Union{Nothing,Real}=nothing,
                           alpha::Real=0.0,
                           shedding::Real=0.0,
                           env_transmission::Real=0.0,
                           env_decay::Real=0.0,
                           has_environment::Union{Nothing,Bool}=nothing,
                           pathogen_tpc::Union{Nothing,AbstractTPC}=nothing,
                           probiotic_tpc::Union{Nothing,AbstractTPC}=nothing,
                           temperature::Real=20.0,
                           N0::Union{Nothing,Real}=nothing,
                           S0::Union{Nothing,Real}=nothing,
                           P0::Real=0.0,
                           I0::Real=1.0,
                           E0::Real=0.0,
                           initial_state::Union{Nothing,AbstractVector{<:Real}}=nothing)
    transmission_mode in (:density, :frequency) ||
        throw(ArgumentError("transmission_mode must be :density or :frequency, got :$transmission_mode"))

    bf = Float64(beta)
    gf = Float64(gamma)
    dose_f = Float64(dosing_rate)
    bp_f = Float64(beta_p)
    dp_f = Float64(delta_p)
    eff_f = Float64(efficacy)
    mu_f = Float64(mu)
    alpha_f = Float64(alpha)
    shed_f = Float64(shedding)
    env_tr_f = Float64(env_transmission)
    env_dec_f = Float64(env_decay)
    temp_f = Float64(temperature)
    e0_f = Float64(E0)

    (isfinite(bf) && bf >= 0.0) ||
        throw(TransmissionDomainError("beta must be finite and nonnegative, got $beta";
                                      parameter=:beta))
    (isfinite(gf) && gf >= 0.0) ||
        throw(TransmissionDomainError("gamma must be finite and nonnegative, got $gamma";
                                      parameter=:gamma))
    (isfinite(dose_f) && dose_f >= 0.0) ||
        throw(TransmissionDomainError("dosing_rate must be finite and nonnegative, got $dosing_rate";
                                      parameter=:dosing_rate))
    (isfinite(bp_f) && bp_f >= 0.0) ||
        throw(TransmissionDomainError("beta_p must be finite and nonnegative, got $beta_p";
                                      parameter=:beta_p))
    (isfinite(dp_f) && dp_f >= 0.0) ||
        throw(TransmissionDomainError("delta_p must be finite and nonnegative, got $delta_p";
                                      parameter=:delta_p))
    (isfinite(eff_f) && 0.0 <= eff_f <= 1.0) ||
        throw(TransmissionDomainError("efficacy must lie in [0, 1], got $efficacy";
                                      parameter=:efficacy))
    (isfinite(mu_f) && mu_f >= 0.0) ||
        throw(TransmissionDomainError("mu must be finite and nonnegative, got $mu";
                                      parameter=:mu))
    (isfinite(alpha_f) && alpha_f >= 0.0) ||
        throw(TransmissionDomainError("alpha must be finite and nonnegative, got $alpha";
                                      parameter=:alpha))
    (gf + mu_f + alpha_f > 0.0) ||
        throw(TransmissionDomainError("total infectious removal rate gamma + mu + alpha must be strictly positive";
                                      parameter=:gamma))
    (isfinite(shed_f) && shed_f >= 0.0) ||
        throw(TransmissionDomainError("shedding must be finite and nonnegative, got $shedding";
                                      parameter=:shedding))
    (isfinite(env_tr_f) && env_tr_f >= 0.0) ||
        throw(TransmissionDomainError("env_transmission must be finite and nonnegative, got $env_transmission";
                                      parameter=:env_transmission))
    (isfinite(env_dec_f) && env_dec_f >= 0.0) ||
        throw(TransmissionDomainError("env_decay must be finite and nonnegative, got $env_decay";
                                      parameter=:env_decay))
    (isfinite(e0_f) && e0_f >= 0.0) ||
        throw(TransmissionDomainError("E0 must be finite and nonnegative, got $E0";
                                      parameter=:E0))
    isfinite(temp_f) ||
        throw(ThermalDomainError("temperature must be finite, got $temperature";
                                 parameter=:temperature))

    env_flag = if has_environment === nothing
        shed_f > 0.0 || env_tr_f > 0.0 || env_dec_f > 0.0 || e0_f > 0.0
    else
        has_environment
    end
    if env_flag && env_dec_f <= 0.0
        throw(TransmissionDomainError("env_decay must be strictly positive when environmental reservoir is enabled";
                                      parameter=:env_decay))
    end

    expected_len = env_flag ? 4 : 3
    u0 = if initial_state !== nothing
        length(initial_state) == expected_len ||
            throw(DimensionMismatch("initial_state length $(length(initial_state)) != expected $expected_len"))
        u = Float64.(initial_state)
        (all(isfinite, u) && minimum(u) >= 0.0) ||
            throw(TransmissionDomainError("initial_state entries must be finite and nonnegative";
                                          parameter=:initial_state))
        u
    else
        p0_f = Float64(P0)
        i0_f = Float64(I0)
        (isfinite(p0_f) && p0_f >= 0.0) ||
            throw(TransmissionDomainError("P0 must be finite and nonnegative, got $P0";
                                          parameter=:P0))
        (isfinite(i0_f) && i0_f >= 0.0) ||
            throw(TransmissionDomainError("I0 must be finite and nonnegative, got $I0";
                                          parameter=:I0))
        s0_f = if S0 !== nothing
            v = Float64(S0)
            (isfinite(v) && v >= 0.0) ||
                throw(TransmissionDomainError("S0 must be finite and nonnegative, got $S0";
                                              parameter=:S0))
            v
        else
            n0_f = N0 === nothing ? 100.0 : Float64(N0)
            (isfinite(n0_f) && n0_f > 0.0) ||
                throw(TransmissionDomainError("N0 must be finite and positive, got $N0";
                                              parameter=:N0))
            rem = n0_f - p0_f - i0_f
            rem >= -1e-12 ||
                throw(TransmissionDomainError("P0 + I0 exceeds N0"; parameter=:S0))
            max(0.0, rem)
        end
        env_flag ? Float64[s0_f, p0_f, i0_f, e0_f] : Float64[s0_f, p0_f, i0_f]
    end

    init_N = u0[1] + u0[2] + u0[3]
    rec_f = if recruitment === nothing
        n_ref = N0 !== nothing ? Float64(N0) : init_N
        mu_f * n_ref
    else
        r = Float64(recruitment)
        (isfinite(r) && r >= 0.0) ||
            throw(TransmissionDomainError("recruitment must be finite and nonnegative, got $recruitment";
                                          parameter=:recruitment))
        r
    end

    return SymbiontHostModel(transmission_mode, bf, gf, dose_f, bp_f, dp_f, eff_f, mu_f,
                             rec_f, alpha_f, env_flag, shed_f, env_tr_f, env_dec_f,
                             pathogen_tpc, probiotic_tpc, temp_f, u0)
end

function _relative_tpc_factor(tpc::Nothing, ::Real)
    return 1.0
end

function _relative_tpc_factor(tpc::AbstractTPC, T::Real)
    rmax = tpc_optimum(tpc).rmax
    rmax > 0.0 || return 0.0
    val = max(0.0, Float64(evaluate_tpc(tpc, Float64(T))))
    return clamp(val / rmax, 0.0, 1.0)
end

function _effective_symbiont_rates(model::SymbiontHostModel, T::Real=model.temperature)
    r_path = _relative_tpc_factor(model.pathogen_tpc, T)
    r_prob = _relative_tpc_factor(model.probiotic_tpc, T)
    return (; beta=model.beta * r_path,
            env_transmission=model.env_transmission * r_path,
            dosing_rate=model.dosing_rate * r_prob,
            beta_p=model.beta_p * r_prob,
            efficacy=clamp(model.efficacy * r_prob, 0.0, 1.0),
            r_path=r_path,
            r_prob=r_prob)
end

function _symbiont_dfe(model::SymbiontHostModel, T::Real=model.temperature)
    rates = _effective_symbiont_rates(model, T)
    N_star = model.mu > 0.0 ? (model.recruitment / model.mu) :
             (model.initial_state[1] + model.initial_state[2] + model.initial_state[3])
    N_scale = (model.transmission_mode === :frequency && N_star > 0.0) ? N_star : 1.0

    phi = rates.dosing_rate
    bp = rates.beta_p / N_scale
    dp = model.delta_p + model.mu

    P_star = if N_star <= 0.0
        0.0
    elseif phi == 0.0 && bp == 0.0
        if dp > 0.0
            0.0
        else
            sp0 = model.initial_state[1] + model.initial_state[2]
            sp0 > 0.0 ? (N_star * model.initial_state[2] / sp0) : 0.0
        end
    elseif bp == 0.0
        N_star * phi / (phi + dp)
    elseif phi == 0.0
        bp * N_star > dp ? (N_star - dp / bp) : 0.0
    else
        # Unique root in (0, N_star] of bp*P^2 + (phi + dp - bp*N_star)*P - phi*N_star = 0
        b_lin = phi + dp - bp * N_star
        disc = sqrt(max(0.0, b_lin * b_lin + 4.0 * bp * phi * N_star))
        root = b_lin >= 0.0 ? ((2.0 * phi * N_star) / (b_lin + disc)) :
               ((-b_lin + disc) / (2.0 * bp))
        clamp(root, 0.0, N_star)
    end
    S_star = max(0.0, N_star - P_star)
    state = model.has_environment ? Float64[S_star, P_star, 0.0, 0.0] :
            Float64[S_star, P_star, 0.0]
    return (; S_star, P_star, N_star, state, rates)
end

function _symbiont_rhs(model::SymbiontHostModel, u::AbstractVector, t::Real=0.0;
                       temperature::Real=model.temperature)
    _ = t
    expected_len = model.has_environment ? 4 : 3
    length(u) == expected_len ||
        throw(DimensionMismatch("SymbiontHostModel state length $(length(u)) != expected $expected_len"))

    rates = _effective_symbiont_rates(model, temperature)
    S, P, I = u[1], u[2], u[3]
    N = S + P + I
    inv_scale = (model.transmission_mode === :frequency && N > zero(N)) ? (one(N) / N) :
                one(N)

    E = model.has_environment ? u[4] : zero(S)
    lam_I = rates.beta * I * inv_scale +
            (model.has_environment ? rates.env_transmission * E : zero(S))
    lam_P = rates.dosing_rate + rates.beta_p * P * inv_scale
    sus_factor = 1.0 - rates.efficacy

    dS = model.recruitment - lam_I * S - lam_P * S + model.delta_p * P + model.gamma * I -
         model.mu * S
    dP = lam_P * S - sus_factor * lam_I * P - (model.delta_p + model.mu) * P
    dI = lam_I * (S + sus_factor * P) - (model.gamma + model.mu + model.alpha) * I

    if model.has_environment
        dE = model.shedding * I - model.env_decay * E
        return [dS, dP, dI, dE]
    end
    return [dS, dP, dI]
end

"""
    symbiont_invasion_r0(model::SymbiontHostModel;
                         temperature = model.temperature) -> NamedTuple

Compute the exact pathogen invasion reproduction number ``R_0`` into a symbiont-protected
host population at its pathogen-free symbiont–host equilibrium ``(S^*, P^*)`` at
`temperature` (°C), together with the uncolonised baseline reproduction number
`r0_naive` and critical probiotic coverage `critical_symbiont_fraction`.

Returns a `NamedTuple` with fields:
- `r0::Float64`: exact NGM pathogen invasion reproduction number at `(S^*, P^*)`.
- `r0_naive::Float64`: baseline pathogen `R_0` without symbiont protection (`P^* = 0`).
- `symbiont_fraction::Float64`: equilibrium colonised fraction `P^* / N^*`.
- `effective_efficacy::Float64`: effective temperature-adjusted probiotic efficacy.
- `critical_symbiont_fraction::Float64`: minimum equilibrium symbiont fraction
  `(1 - 1 / r0_naive) / effective_efficacy` needed to drive `R_0 < 1`.
- `can_invade::Bool`: `r0 > 1.0`.
- `S_star::Float64`, `P_star::Float64`, `N_star::Float64`: pathogen-free equilibrium.
- `ngm::NextGenerationMatrix`: exact Next-Generation Matrix of the infected subsystem.
"""
function symbiont_invasion_r0(model::SymbiontHostModel;
                              temperature::Real=model.temperature)
    Tf = Float64(temperature)
    isfinite(Tf) ||
        throw(ThermalDomainError("temperature must be finite, got $temperature";
                                 parameter=:temperature))
    dfe = _symbiont_dfe(model, Tf)
    rates = dfe.rates
    N_scale = (model.transmission_mode === :frequency && dfe.N_star > 0.0) ? dfe.N_star :
              1.0
    S_eff = dfe.S_star + (1.0 - rates.efficacy) * dfe.P_star
    exit_I = model.gamma + model.mu + model.alpha

    ngm = if model.has_environment
        F = Float64[(rates.beta / N_scale) * S_eff rates.env_transmission * S_eff;
                    0.0 0.0]
        V = Float64[exit_I 0.0;
                    -model.shedding model.env_decay]
        next_generation_matrix(F, V; names=[:I, :E])
    else
        F = fill((rates.beta / N_scale) * S_eff, 1, 1)
        V = fill(exit_I, 1, 1)
        next_generation_matrix(F, V; names=[:I])
    end

    r0_direct_naive = (rates.beta / N_scale) * dfe.N_star / exit_I
    r0_env_naive = model.has_environment ?
                   (rates.env_transmission * model.shedding * dfe.N_star) /
                   (exit_I * model.env_decay) : 0.0
    r0_naive = r0_direct_naive + r0_env_naive

    p_crit = if r0_naive <= 1.0
        0.0
    elseif rates.efficacy <= 0.0
        Inf
    else
        (1.0 - 1.0 / r0_naive) / rates.efficacy
    end

    frac_p = dfe.N_star > 0.0 ? (dfe.P_star / dfe.N_star) : 0.0
    return (; r0=ngm.r0,
            r0_naive=r0_naive,
            symbiont_fraction=frac_p,
            effective_efficacy=rates.efficacy,
            critical_symbiont_fraction=p_crit,
            can_invade=ngm.r0 > 1.0,
            S_star=dfe.S_star,
            P_star=dfe.P_star,
            N_star=dfe.N_star,
            ngm=ngm)
end

"""
    SymbiontHostSimulation

Immutable output of [`simulate_symbiont_host`](@ref).

Fields:
- `times::Vector{Float64}`: time grid.
- `S::Vector{Float64}`: uncolonised susceptible hosts.
- `P::Vector{Float64}`: symbiont-colonised susceptible hosts.
- `I::Vector{Float64}`: pathogen-infected hosts.
- `E::Union{Nothing,Vector{Float64}}`: environmental pathogen pool (if `has_environment`).
- `states::Matrix{Float64}`: full state matrix (`n_times × dim`).
- `total_population::Vector{Float64}`: total host density `S + P + I`.
- `symbiont_fraction::Vector{Float64}`: colonised host fraction `P / (S + P + I)`.
- `model::SymbiontHostModel`: immutable model specification.

Supports `EcologicalInterfaces` trajectory verbs:
- `species_trajectory(sim, selector)` where `selector` is a compartment `Symbol` (`:S`,
  `:P`, `:I`, `:E`, `:total`, `:N`, or `:host`) or integer state column index `1:dim`.
- `final_abundance(sim, selector)` and `final_abundance(sim) -> Dict{Symbol,Float64}`.
"""
struct SymbiontHostSimulation
    times::Vector{Float64}
    S::Vector{Float64}
    P::Vector{Float64}
    I::Vector{Float64}
    E::Union{Nothing,Vector{Float64}}
    states::Matrix{Float64}
    total_population::Vector{Float64}
    symbiont_fraction::Vector{Float64}
    model::SymbiontHostModel
end

struct _SymbiontRHSWrap
    model::SymbiontHostModel
    temperature::Float64
end
(w::_SymbiontRHSWrap)(u, t) = _symbiont_rhs(w.model, u, t; temperature=w.temperature)

"""
    simulate_symbiont_host(model::SymbiontHostModel;
                           tspan = (0.0, 100.0), dt = 0.05,
                           u0 = nothing, temperature = model.temperature,
                           clamp_nonnegative = false,
                           pulses = PulseEvent[]) -> SymbiontHostSimulation

Integrate [`SymbiontHostModel`](@ref) using the built-in pure-Base fixed-step 4th-order
Runge–Kutta integrator, supporting optional discrete [`PulseEvent`](@ref) interventions
(such as pulsed probiotic dosing or pathogen disinfection). Conserves total host
population to `< 1e-13` on closed models (`mu == 0`, `recruitment == 0`, `alpha == 0`).
"""
function simulate_symbiont_host(model::SymbiontHostModel;
                                tspan::Tuple{Real,Real}=(0.0, 100.0),
                                dt::Real=0.05,
                                u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                temperature::Real=model.temperature,
                                clamp_nonnegative::Bool=false,
                                pulses::AbstractVector{<:PulseEvent}=PulseEvent[])
    Tf = Float64(temperature)
    isfinite(Tf) ||
        throw(ThermalDomainError("temperature must be finite, got $temperature";
                                 parameter=:temperature))
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    length(init) == length(model.initial_state) ||
        throw(DimensionMismatch("u0 length $(length(init)) != state dimension $(length(model.initial_state))"))
    times, states = _rk4_integrate(_SymbiontRHSWrap(model, Tf), init, tspan, dt;
                                   clamp_nonnegative, pulses)
    S = copy(states[:, 1])
    P = copy(states[:, 2])
    I = copy(states[:, 3])
    E = model.has_environment ? copy(states[:, 4]) : nothing
    tot = S .+ P .+ I
    p_frac = Float64[tot[k] > 0.0 ? (P[k] / tot[k]) : 0.0 for k in eachindex(tot)]
    return SymbiontHostSimulation(times, S, P, I, E, states, tot, p_frac, model)
end
