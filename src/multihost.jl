# Multi-host and environmental-pool compartmental transmission models (SIR / SEIR / SIRS + W)
# unifying directly and indirectly transmitted wildlife diseases (Bd, avian influenza,
# anthrax, Lyme/West Nile communities, and plant-soil pathogens).

function _as_species_vec(val, m::Int, default_val::Float64, name::Symbol;
                         nonnegative::Bool=true, positive::Bool=false)
    v = if val === nothing
        fill(default_val, m)
    elseif val isa Real
        fill(Float64(val), m)
    elseif val isa AbstractVector{<:Real}
        length(val) == m ||
            throw(DimensionMismatch("$name length $(length(val)) must match number of species $m"))
        Float64.(val)
    else
        throw(ArgumentError("$name must be a Real, AbstractVector{<:Real}, or nothing"))
    end
    for x in v
        isfinite(x) ||
            throw(TransmissionDomainError("$name must be finite, got $x"; parameter=name))
        if positive && x <= 0.0
            throw(TransmissionDomainError("$name must be positive, got $x"; parameter=name))
        elseif nonnegative && x < 0.0
            throw(TransmissionDomainError("$name must be nonnegative, got $x";
                                          parameter=name))
        end
    end
    return v
end

"""
    MultiHostEnvModel(; beta, gamma, species_names = nothing,
                      compartment_type = :SIR, transmission_mode = :density,
                      sigma = nothing, omega = nothing,
                      N0 = nothing, mu = nothing, recruitment = nothing,
                      alpha = nothing, vaccination_rate = nothing,
                      culling_rate = nothing, selective_culling_rate = nothing,
                      treatment_rate = nothing,
                      shedding = nothing, env_transmission = nothing,
                      env_decay = 0.0, biosecurity_reduction = 0.0,
                      W0 = 0.0, has_environment = nothing,
                      S0 = nothing, E0 = nothing, I0 = nothing, R0 = nothing,
                      initial_state = nothing,
                      beta_fn = nothing, env_decay_fn = nothing)

Immutable `m`-species wildlife epidemic model with `:SIR`, `:SEIR`, or `:SIRS` dynamics,
`:density` or `:frequency`-dependent inter- and intra-specific transmission matrix
`beta[i, j]` (transmission to species `i` from infectious species `j`), demographic
recruitment and mortality, disease-induced mortality `alpha`, management controls
(`vaccination_rate`, `culling_rate`, `selective_culling_rate`, `treatment_rate`,
`biosecurity_reduction`), an optional environmental pathogen pool `W` (shedding
`shedding`, environmental uptake `env_transmission`, and decay `env_decay`), and optional
time-varying forcing callbacks `beta_fn(t)` (returning a nonnegative `m × m` transmission
matrix, or scalar when `m == 1`) and `env_decay_fn(t)` (returning a nonnegative scalar
environmental decay rate).

State layout:
- `:SIR` / `:SIRS`: `[S_1..S_m, I_1..I_m, R_1..R_m]` (plus `W` if `has_environment`).
- `:SEIR`: `[S_1..S_m, E_1..E_m, I_1..I_m, R_1..R_m]` (plus `W` if `has_environment`).
"""
struct MultiHostEnvModel
    species_names::Vector{Symbol}
    compartment_type::Symbol
    transmission_mode::Symbol
    beta::Matrix{Float64}
    sigma::Vector{Float64}
    gamma::Vector{Float64}
    omega::Vector{Float64}
    recruitment::Vector{Float64}
    mu::Vector{Float64}
    alpha::Vector{Float64}
    vaccination_rate::Vector{Float64}
    culling_rate::Vector{Float64}
    selective_culling_rate::Vector{Float64}
    treatment_rate::Vector{Float64}
    has_environment::Bool
    shedding::Vector{Float64}
    env_transmission::Vector{Float64}
    env_decay::Float64
    biosecurity_reduction::Float64
    initial_state::Vector{Float64}
    beta_fn::Union{Nothing,Function}
    env_decay_fn::Union{Nothing,Function}
end

function MultiHostEnvModel(species_names::Vector{Symbol},
                           compartment_type::Symbol,
                           transmission_mode::Symbol,
                           beta::Matrix{Float64},
                           sigma::Vector{Float64},
                           gamma::Vector{Float64},
                           omega::Vector{Float64},
                           recruitment::Vector{Float64},
                           mu::Vector{Float64},
                           alpha::Vector{Float64},
                           vaccination_rate::Vector{Float64},
                           culling_rate::Vector{Float64},
                           selective_culling_rate::Vector{Float64},
                           treatment_rate::Vector{Float64},
                           has_environment::Bool,
                           shedding::Vector{Float64},
                           env_transmission::Vector{Float64},
                           env_decay::Float64,
                           biosecurity_reduction::Float64,
                           initial_state::Vector{Float64})
    return MultiHostEnvModel(species_names, compartment_type, transmission_mode, beta,
                             sigma, gamma, omega, recruitment, mu, alpha,
                             vaccination_rate, culling_rate, selective_culling_rate,
                             treatment_rate, has_environment, shedding, env_transmission,
                             env_decay, biosecurity_reduction, initial_state, nothing,
                             nothing)
end

function _validate_beta_value(raw, m::Int)
    if raw isa Real
        m == 1 ||
            throw(TransmissionDomainError("beta_fn returned scalar for $m-species model; expected ($m, $m) matrix";
                                          parameter=:beta_fn))
        (isfinite(raw) && raw >= zero(raw)) ||
            throw(TransmissionDomainError("beta_fn returned non-finite or negative value $raw";
                                          parameter=:beta_fn))
        return fill(float(raw), 1, 1)
    elseif raw isa AbstractMatrix{<:Real}
        size(raw) == (m, m) ||
            throw(TransmissionDomainError("beta_fn returned matrix of size $(size(raw)), expected ($m, $m)";
                                          parameter=:beta_fn))
        (all(isfinite, raw) && minimum(raw) >= 0) ||
            throw(TransmissionDomainError("beta_fn entries must be finite and nonnegative";
                                          parameter=:beta_fn))
        return raw
    end
    return throw(TransmissionDomainError("beta_fn must return an AbstractMatrix{<:Real} (or Real for 1-species models)";
                                         parameter=:beta_fn))
end

function _eval_beta(model::MultiHostEnvModel, t::Real)
    fn = model.beta_fn
    fn === nothing && return model.beta
    return _validate_beta_value(fn(t), _multihost_n_species(model))
end

function _eval_env_decay(model::MultiHostEnvModel, t::Real)
    fn = model.env_decay_fn
    fn === nothing && return model.env_decay
    val = fn(t)
    val isa Real ||
        throw(TransmissionDomainError("env_decay_fn must return a Real scalar";
                                      parameter=:env_decay_fn))
    vf = float(val)
    (isfinite(vf) && vf >= zero(vf)) ||
        throw(TransmissionDomainError("env_decay_fn($t) must be finite and nonnegative, got $val";
                                      parameter=:env_decay_fn))
    return vf
end

function MultiHostEnvModel(;
                           beta,
                           gamma,
                           species_names::Union{Nothing,AbstractVector}=nothing,
                           compartment_type::Symbol=:SIR,
                           transmission_mode::Symbol=:density,
                           sigma=nothing,
                           omega=nothing,
                           N0=nothing,
                           mu=nothing,
                           recruitment=nothing,
                           alpha=nothing,
                           vaccination_rate=nothing,
                           culling_rate=nothing,
                           selective_culling_rate=nothing,
                           treatment_rate=nothing,
                           shedding=nothing,
                           env_transmission=nothing,
                           env_decay::Real=0.0,
                           biosecurity_reduction::Real=0.0,
                           W0::Real=0.0,
                           has_environment::Union{Nothing,Bool}=nothing,
                           S0=nothing,
                           E0=nothing,
                           I0=nothing,
                           R0=nothing,
                           initial_state::Union{Nothing,AbstractVector{<:Real}}=nothing,
                           beta_fn::Union{Nothing,Function}=nothing,
                           env_decay_fn::Union{Nothing,Function}=nothing)
    compartment_type in (:SIR, :SEIR, :SIRS) ||
        throw(ArgumentError("compartment_type must be :SIR, :SEIR, or :SIRS, got :$compartment_type"))
    transmission_mode in (:density, :frequency) ||
        throw(ArgumentError("transmission_mode must be :density or :frequency, got :$transmission_mode"))

    beta_mat = if beta isa Real
        fill(Float64(beta), 1, 1)
    elseif beta isa AbstractMatrix{<:Real}
        Matrix{Float64}(beta)
    else
        throw(ArgumentError("beta must be a Real or square AbstractMatrix{<:Real}"))
    end
    m, m2 = size(beta_mat)
    (m == m2 && m >= 1) ||
        throw(TransmissionDomainError("beta must be a non-empty square matrix, got $(size(beta_mat))";
                                      parameter=:beta))
    (all(isfinite, beta_mat) && minimum(beta_mat) >= 0.0) ||
        throw(TransmissionDomainError("beta entries must be finite and nonnegative";
                                      parameter=:beta))

    nms = if species_names === nothing
        Symbol[Symbol("species_", i) for i in 1:m]
    else
        length(species_names) == m ||
            throw(DimensionMismatch("species_names length $(length(species_names)) != $m"))
        s = Symbol[Symbol(x) for x in species_names]
        allunique(s) ||
            throw(ArgumentError("species_names must be distinct, got $s"))
        s
    end

    gamma_v = _as_species_vec(gamma, m, 0.0, :gamma; nonnegative=true)
    sigma_v = if compartment_type === :SEIR
        _as_species_vec(sigma === nothing ? 0.2 : sigma, m, 0.2, :sigma; positive=true)
    else
        _as_species_vec(sigma, m, 0.0, :sigma; nonnegative=true)
    end
    omega_v = if compartment_type === :SIRS
        _as_species_vec(omega === nothing ? 0.05 : omega, m, 0.05, :omega; nonnegative=true)
    else
        _as_species_vec(omega, m, 0.0, :omega; nonnegative=true)
    end
    mu_v = _as_species_vec(mu, m, 0.0, :mu; nonnegative=true)
    alpha_v = _as_species_vec(alpha, m, 0.0, :alpha; nonnegative=true)
    vacc_v = _as_species_vec(vaccination_rate, m, 0.0, :vaccination_rate; nonnegative=true)
    cull_v = _as_species_vec(culling_rate, m, 0.0, :culling_rate; nonnegative=true)
    sel_cull_v = _as_species_vec(selective_culling_rate, m, 0.0, :selective_culling_rate;
                                 nonnegative=true)
    treat_v = _as_species_vec(treatment_rate, m, 0.0, :treatment_rate; nonnegative=true)

    shed_v = _as_species_vec(shedding, m, 0.0, :shedding; nonnegative=true)
    env_tr_v = _as_species_vec(env_transmission, m, 0.0, :env_transmission;
                               nonnegative=true)
    delta = Float64(env_decay)
    (isfinite(delta) && delta >= 0.0) ||
        throw(TransmissionDomainError("env_decay must be finite and nonnegative, got $env_decay";
                                      parameter=:env_decay))
    phi = Float64(biosecurity_reduction)
    (isfinite(phi) && 0.0 <= phi <= 1.0) ||
        throw(TransmissionDomainError("biosecurity_reduction must lie in [0, 1], got $biosecurity_reduction";
                                      parameter=:biosecurity_reduction))
    w0_f = Float64(W0)
    (isfinite(w0_f) && w0_f >= 0.0) ||
        throw(TransmissionDomainError("W0 must be finite and nonnegative, got $W0";
                                      parameter=:W0))

    if beta_fn !== nothing
        _validate_beta_value(beta_fn(0.0), m)
    end
    delta0 = if env_decay_fn !== nothing
        v0 = env_decay_fn(0.0)
        v0 isa Real ||
            throw(TransmissionDomainError("env_decay_fn must return a Real scalar";
                                          parameter=:env_decay_fn))
        vf0 = Float64(v0)
        (isfinite(vf0) && vf0 >= 0.0) ||
            throw(TransmissionDomainError("env_decay_fn(0.0) must be finite and nonnegative, got $v0";
                                          parameter=:env_decay_fn))
        vf0
    else
        delta
    end

    env_flag = if has_environment === nothing
        any(>(0.0), shed_v) || any(>(0.0), env_tr_v) || delta > 0.0 || delta0 > 0.0 ||
            w0_f > 0.0
    else
        has_environment
    end
    if env_flag && (env_decay_fn === nothing ? delta <= 0.0 : delta0 <= 0.0)
        throw(TransmissionDomainError("env_decay must be strictly positive when environmental reservoir is enabled";
                                      parameter=:env_decay))
    end

    for i in 1:m
        exit_i = gamma_v[i] + treat_v[i] + mu_v[i] + alpha_v[i] + cull_v[i] + sel_cull_v[i]
        exit_i > 0.0 ||
            throw(TransmissionDomainError("species :$(nms[i]) has zero total infectious removal rate";
                                          parameter=:gamma))
    end

    n_blocks = compartment_type === :SEIR ? 4 : 3
    expected_len = n_blocks * m + (env_flag ? 1 : 0)

    u0 = if initial_state !== nothing
        length(initial_state) == expected_len ||
            throw(DimensionMismatch("initial_state length $(length(initial_state)) != expected $expected_len"))
        u = Float64.(initial_state)
        (all(isfinite, u) && minimum(u) >= 0.0) ||
            throw(TransmissionDomainError("initial_state entries must be finite and nonnegative";
                                          parameter=:initial_state))
        u
    else
        N0_vec = if N0 !== nothing
            _as_species_vec(N0, m, 1.0, :N0; positive=true)
        elseif S0 !== nothing
            s_tmp = _as_species_vec(S0, m, 1.0, :S0; nonnegative=true)
            e_tmp = compartment_type === :SEIR ?
                    _as_species_vec(E0, m, 0.0, :E0; nonnegative=true) : zeros(Float64, m)
            i_tmp = _as_species_vec(I0, m, 0.0, :I0; nonnegative=true)
            r_tmp = _as_species_vec(R0, m, 0.0, :R0; nonnegative=true)
            s_tmp .+ e_tmp .+ i_tmp .+ r_tmp
        else
            ones(Float64, m)
        end
        i_v = I0 === nothing ? (0.01 .* N0_vec) :
              _as_species_vec(I0, m, 0.0, :I0; nonnegative=true)
        e_v = compartment_type === :SEIR ?
              _as_species_vec(E0, m, 0.0, :E0; nonnegative=true) : zeros(Float64, m)
        r_v = _as_species_vec(R0, m, 0.0, :R0; nonnegative=true)
        s_v = if S0 !== nothing
            _as_species_vec(S0, m, 0.0, :S0; nonnegative=true)
        else
            rem = N0_vec .- e_v .- i_v .- r_v
            minimum(rem) >= -1e-12 ||
                throw(TransmissionDomainError("E0 + I0 + R0 exceeds N0"; parameter=:S0))
            max.(rem, 0.0)
        end
        if compartment_type === :SEIR
            env_flag ? vcat(s_v, e_v, i_v, r_v, Float64[w0_f]) : vcat(s_v, e_v, i_v, r_v)
        else
            env_flag ? vcat(s_v, i_v, r_v, Float64[w0_f]) : vcat(s_v, i_v, r_v)
        end
    end

    # Compute initial host densities per species for default demographic recruitment
    init_N = Vector{Float64}(undef, m)
    if compartment_type === :SEIR
        for i in 1:m
            init_N[i] = u0[i] + u0[m + i] + u0[2m + i] + u0[3m + i]
        end
    else
        for i in 1:m
            init_N[i] = u0[i] + u0[m + i] + u0[2m + i]
        end
    end
    rec_v = if recruitment === nothing
        N_ref = N0 !== nothing ? _as_species_vec(N0, m, 1.0, :N0; positive=true) : init_N
        mu_v .* N_ref
    else
        _as_species_vec(recruitment, m, 0.0, :recruitment; nonnegative=true)
    end

    return MultiHostEnvModel(nms, compartment_type, transmission_mode, beta_mat, sigma_v,
                             gamma_v, omega_v, rec_v, mu_v, alpha_v, vacc_v, cull_v,
                             sel_cull_v, treat_v, env_flag, shed_v, env_tr_v, delta, phi,
                             u0, beta_fn, env_decay_fn)
end

function _multihost_n_species(model::MultiHostEnvModel)
    return length(model.species_names)
end

"""
    multihost_dfe(model::MultiHostEnvModel) -> Vector{Float64}

Compute the exact disease-free equilibrium (DFE) state vector for `model`, accounting for
demographic recruitment `recruitment`, natural mortality `mu`, non-selective culling
`culling_rate`, vaccination `vaccination_rate`, and waning immunity `omega`. For closed
populations (`mu == 0`, `culling_rate == 0`, `recruitment == 0`), preserves total initial
species abundance.
"""
function multihost_dfe(model::MultiHostEnvModel)
    m = _multihost_n_species(model)
    S_star = Vector{Float64}(undef, m)
    R_star = Vector{Float64}(undef, m)
    is_seir = model.compartment_type === :SEIR
    for i in 1:m
        mort = model.mu[i] + model.culling_rate[i]
        nu = model.vaccination_rate[i]
        om = model.compartment_type === :SIRS ? model.omega[i] : 0.0
        N_tot_i = if mort > 0.0
            model.recruitment[i] / mort
        elseif is_seir
            model.initial_state[i] + model.initial_state[m + i] +
            model.initial_state[2m + i] + model.initial_state[3m + i]
        else
            model.initial_state[i] + model.initial_state[m + i] +
            model.initial_state[2m + i]
        end
        denom = mort + nu + om
        if denom > 0.0
            S_star[i] = N_tot_i * (mort + om) / denom
            R_star[i] = N_tot_i * nu / denom
        else
            S_star[i] = N_tot_i
            R_star[i] = 0.0
        end
    end
    zeros_m = zeros(Float64, m)
    if is_seir
        return model.has_environment ?
               vcat(S_star, zeros_m, zeros_m, R_star, Float64[0.0]) :
               vcat(S_star, zeros_m, zeros_m, R_star)
    end
    return model.has_environment ?
           vcat(S_star, zeros_m, R_star, Float64[0.0]) :
           vcat(S_star, zeros_m, R_star)
end

"""
    multihost_rhs(model::MultiHostEnvModel, u::AbstractVector, t::Real = 0.0) -> Vector

Right-hand side `du/dt` of [`MultiHostEnvModel`](@ref), compatible with `ForwardDiff`
automatic differentiation.
"""
function multihost_rhs(model::MultiHostEnvModel, u::AbstractVector, t::Real=0.0)
    m = _multihost_n_species(model)
    is_seir = model.compartment_type === :SEIR
    expected_len = (is_seir ? 4 : 3) * m + (model.has_environment ? 1 : 0)
    length(u) == expected_len ||
        throw(DimensionMismatch("state length $(length(u)) != expected $expected_len"))

    B = _eval_beta(model, t)
    env_dec = model.has_environment ? _eval_env_decay(model, t) : 0.0
    T = promote_type(eltype(u), eltype(B), typeof(env_dec), Float64)
    du = zeros(T, expected_len)

    i_off = is_seir ? 2m : m
    r_off = is_seir ? 3m : 2m
    W = model.has_environment ? T(u[expected_len]) : zero(T)

    N_tot = zero(T)
    if model.transmission_mode === :frequency
        for i in 1:m
            N_tot += u[i] + u[i_off + i] + u[r_off + i]
            if is_seir
                N_tot += u[m + i]
            end
        end
    end

    shed_scale = 1.0 - model.biosecurity_reduction
    w_in = zero(T)

    for i in 1:m
        Si = u[i]
        Ii = u[i_off + i]
        Ri = u[r_off + i]

        direct = zero(T)
        for j in 1:m
            b_ij = B[i, j]
            if b_ij != 0.0
                direct += b_ij * u[i_off + j]
            end
        end
        if model.transmission_mode === :frequency
            direct = N_tot > zero(T) ? (direct / N_tot) : zero(T)
        end
        lam = direct + (model.has_environment ? model.env_transmission[i] * W : zero(T))

        inf_flow = lam * Si
        mort_base = model.mu[i] + model.culling_rate[i]
        nu_i = model.vaccination_rate[i]
        om_i = model.compartment_type === :SIRS ? model.omega[i] : 0.0
        rec_rate = model.gamma[i] + model.treatment_rate[i]
        inf_exit = rec_rate + mort_base + model.alpha[i] + model.selective_culling_rate[i]

        du[i] = model.recruitment[i] - inf_flow - (mort_base + nu_i) * Si + om_i * Ri
        if is_seir
            Ei = u[m + i]
            sig_i = model.sigma[i]
            du[m + i] = inf_flow - (sig_i + mort_base) * Ei
            du[i_off + i] = sig_i * Ei - inf_exit * Ii
        else
            du[i_off + i] = inf_flow - inf_exit * Ii
        end
        du[r_off + i] = rec_rate * Ii + nu_i * Si - (mort_base + om_i) * Ri

        if model.has_environment
            w_in += shed_scale * model.shedding[i] * Ii
        end
    end

    if model.has_environment
        du[expected_len] = w_in - env_dec * W
    end
    return du
end

"""
    MultiHostSimulation

Immutable output of [`simulate_multihost`](@ref).

Fields:
- `times::Vector{Float64}`: time grid.
- `S::Matrix{Float64}`: susceptible trajectories (`n_times × m`).
- `E::Union{Nothing,Matrix{Float64}}`: exposed trajectories (`n_times × m`, `:SEIR` only).
- `I::Matrix{Float64}`: infectious trajectories (`n_times × m`).
- `R::Matrix{Float64}`: recovered/vaccinated trajectories (`n_times × m`).
- `W::Union{Nothing,Vector{Float64}}`: environmental pathogen pool (if `has_environment`).
- `states::Matrix{Float64}`: full state matrix (`n_times × dim`).
- `total_population::Matrix{Float64}`: total host density per species (`n_times × m`).
- `model::MultiHostEnvModel`: immutable model specification.

Supports `EcologicalInterfaces` trajectory verbs:
- `species_trajectory(sim, species; compartment = :I)` where `species` is a `1:m` index,
  species `Symbol` name, or `:W` (environmental pool), and `compartment` is `:I` (default),
  `:S`, `:E` (`:SEIR` only), `:R`, `:total`, or `:N`.
- `final_abundance(sim, species; compartment = :I)` and
  `final_abundance(sim; compartment = :I) -> Dict{Symbol,Float64}`.
"""
struct MultiHostSimulation
    times::Vector{Float64}
    S::Matrix{Float64}
    E::Union{Nothing,Matrix{Float64}}
    I::Matrix{Float64}
    R::Matrix{Float64}
    W::Union{Nothing,Vector{Float64}}
    states::Matrix{Float64}
    total_population::Matrix{Float64}
    model::MultiHostEnvModel
end

struct _MultiHostRHSWrap
    model::MultiHostEnvModel
end
(w::_MultiHostRHSWrap)(u, t) = multihost_rhs(w.model, u, t)

"""
    simulate_multihost(model::MultiHostEnvModel;
                       tspan = (0.0, 100.0), dt = 0.05,
                       u0 = nothing, clamp_nonnegative = false,
                       pulses = PulseEvent[]) -> MultiHostSimulation

Integrate [`MultiHostEnvModel`](@ref) using the built-in fixed-step 4th-order Runge–Kutta
integrator, supporting optional discrete [`PulseEvent`](@ref) interventions at exact
timestamps inside `(t0, t1]`. Preserves exact total-population conservation (`< 1e-13`) on
closed unpulsed models and bit-identical trajectories when `pulses` is empty.
"""
function simulate_multihost(model::MultiHostEnvModel;
                            tspan::Tuple{Real,Real}=(0.0, 100.0),
                            dt::Real=0.05,
                            u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            clamp_nonnegative::Bool=false,
                            pulses::AbstractVector{<:PulseEvent}=PulseEvent[])
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    length(init) == length(model.initial_state) ||
        throw(DimensionMismatch("u0 length $(length(init)) != state dimension $(length(model.initial_state))"))
    times, states = _rk4_integrate(_MultiHostRHSWrap(model), init, tspan, dt;
                                   clamp_nonnegative, pulses)
    m = _multihost_n_species(model)
    is_seir = model.compartment_type === :SEIR
    S = states[:, 1:m]
    E = is_seir ? states[:, (m + 1):(2m)] : nothing
    i_off = is_seir ? 2m : m
    r_off = is_seir ? 3m : 2m
    I_mat = states[:, (i_off + 1):(i_off + m)]
    R_mat = states[:, (r_off + 1):(r_off + m)]
    W = model.has_environment ? copy(states[:, end]) : nothing
    tot = is_seir ? (S .+ E .+ I_mat .+ R_mat) : (S .+ I_mat .+ R_mat)
    return MultiHostSimulation(times, S, E, I_mat, R_mat, W, states, tot, model)
end

function _multihost_fv(model::MultiHostEnvModel, u_dfe::Vector{Float64}, t::Float64)
    m = _multihost_n_species(model)
    is_seir = model.compartment_type === :SEIR
    i_off = is_seir ? 2m : m
    r_off = is_seir ? 3m : 2m

    B = _eval_beta(model, t)
    env_dec = model.has_environment ? Float64(_eval_env_decay(model, t)) : model.env_decay

    S_star = u_dfe[1:m]
    N_tot = 0.0
    for i in 1:m
        N_tot += u_dfe[i] + u_dfe[i_off + i] + u_dfe[r_off + i]
        if is_seir
            N_tot += u_dfe[m + i]
        end
    end
    denom_freq = (model.transmission_mode === :frequency && N_tot > 0.0) ? N_tot : 1.0
    shed_scale = 1.0 - model.biosecurity_reduction

    n_inf = (is_seir ? 2m : m) + (model.has_environment ? 1 : 0)
    F = zeros(Float64, n_inf, n_inf)
    V = zeros(Float64, n_inf, n_inf)
    inf_names = Symbol[]

    if is_seir
        for i in 1:m
            push!(inf_names, Symbol(model.species_names[i], "_E"))
        end
        for i in 1:m
            push!(inf_names, Symbol(model.species_names[i], "_I"))
        end
        model.has_environment && push!(inf_names, :W)

        for i in 1:m
            mort_base = model.mu[i] + model.culling_rate[i]
            V[i, i] = model.sigma[i] + mort_base
            V[m + i, i] = -model.sigma[i]
            V[m + i, m + i] = model.gamma[i] + model.treatment_rate[i] + mort_base +
                              model.alpha[i] + model.selective_culling_rate[i]
            for j in 1:m
                F[i, m + j] = (Float64(B[i, j]) / denom_freq) * S_star[i]
            end
            if model.has_environment
                F[i, 2m + 1] = model.env_transmission[i] * S_star[i]
                V[2m + 1, m + i] = -shed_scale * model.shedding[i]
            end
        end
        if model.has_environment
            V[2m + 1, 2m + 1] = env_dec
        end
    else
        for i in 1:m
            push!(inf_names, model.species_names[i])
        end
        model.has_environment && push!(inf_names, :W)

        for i in 1:m
            mort_base = model.mu[i] + model.culling_rate[i]
            V[i, i] = model.gamma[i] + model.treatment_rate[i] + mort_base +
                      model.alpha[i] + model.selective_culling_rate[i]
            for j in 1:m
                F[i, j] = (Float64(B[i, j]) / denom_freq) * S_star[i]
            end
            if model.has_environment
                F[i, m + 1] = model.env_transmission[i] * S_star[i]
                V[m + 1, i] = -shed_scale * model.shedding[i]
            end
        end
        if model.has_environment
            V[m + 1, m + 1] = env_dec
        end
    end

    return F, V, inf_names
end

"""
    multihost_ngm(model::MultiHostEnvModel; dfe = nothing, t = 0.0) -> NextGenerationMatrix

Construct the exact Next-Generation Matrix `(F, V, K = F V⁻¹)` of `model` at the
disease-free equilibrium `dfe` (default [`multihost_dfe`](@ref)`(model)`) and time `t`
(default `0.0`, evaluating `beta_fn(t)` and `env_decay_fn(t)` when time-varying forcing
is present).

Under environmental transmission (`has_environment = true`), environmental shedding
`I_j -> W` enters the transition matrix `V` while environmental uptake `W -> S_i` enters
`F` (van den Driessche & Watmough 2002; Tien & Earn 2010), guaranteeing `F >= 0`,
`V⁻¹ >= 0`, exact Jacobian identity `J_inf = F - V`, and direct+environmental additive
reproduction number `R_0 = R_{0,direct} + R_{0,env}` for single-host systems.
"""
function multihost_ngm(model::MultiHostEnvModel;
                       dfe::Union{Nothing,AbstractVector{<:Real}}=nothing,
                       t::Real=0.0)
    u_dfe = dfe === nothing ? multihost_dfe(model) : Float64.(dfe)
    F, V, inf_names = _multihost_fv(model, u_dfe, Float64(t))
    return next_generation_matrix(F, V; names=inf_names)
end

struct _MultiHostFFunc
    model::MultiHostEnvModel
    u_dfe::Vector{Float64}
end
(f::_MultiHostFFunc)(t) = _multihost_fv(f.model, f.u_dfe, Float64(t))[1]

struct _MultiHostVFunc
    model::MultiHostEnvModel
    u_dfe::Vector{Float64}
end
(f::_MultiHostVFunc)(t) = _multihost_fv(f.model, f.u_dfe, Float64(t))[2]

"""
    multihost_floquet_r0(model::MultiHostEnvModel, period::Real;
                         dfe = nothing, n_steps = 200, kwargs...) -> SeasonalFloquetResult

Compute the exact periodic-forcing Floquet basic reproduction number ``R_0`` of `model`
over one forcing period `[0, period]` using the Bacaër & Guernaoui (2006) / Wang & Zhao
(2008) monodromy next-generation operator implemented by [`seasonal_floquet_r0`](@ref).

Evaluates the time-varying infection and transition matrices `(F(t), V(t))` at the
disease-free equilibrium `dfe` (default [`multihost_dfe`](@ref)`(model)`) using
`model.beta_fn` and `model.env_decay_fn`. When both forcing callbacks are `nothing`,
recovers [`multihost_ngm`](@ref)`(model).r0` to `< 1e-10`. Additional keyword arguments
(`tol`, `max_iter`) are forwarded to [`seasonal_floquet_r0`](@ref).
"""
function multihost_floquet_r0(model::MultiHostEnvModel, period::Real;
                              dfe::Union{Nothing,AbstractVector{<:Real}}=nothing,
                              n_steps::Int=200, kwargs...)
    u_dfe = dfe === nothing ? multihost_dfe(model) : Float64.(dfe)
    return seasonal_floquet_r0(_MultiHostFFunc(model, u_dfe),
                               _MultiHostVFunc(model, u_dfe), period;
                               n_steps, kwargs...)
end

function critical_culling_threshold(model::MultiHostEnvModel;
                                    target_species::Union{Nothing,Integer,Symbol}=nothing)
    model.transmission_mode === :density ||
        throw(TransmissionDomainError("critical_culling_threshold for MultiHostEnvModel requires transmission_mode = :density";
                                      parameter=:transmission_mode))
    ngm = multihost_ngm(model)
    u_dfe = multihost_dfe(model)
    m = _multihost_n_species(model)
    S_star = u_dfe[1:m]
    if target_species === nothing
        r0 = ngm.r0
        scale = r0 > 0.0 ? (1.0 / r0) : Inf
        cull_frac = r0 > 1.0 ? (1.0 - 1.0 / r0) : 0.0
        return (; r0, critical_density=scale .* S_star, cull_fraction=cull_frac,
                controllable=true)
    end
    idx = if target_species isa Integer
        Int(target_species)
    else
        k = findfirst(==(target_species), model.species_names)
        k === nothing &&
            throw(ArgumentError("species :$target_species not found in $(model.species_names)"))
        k
    end
    (1 <= idx <= m) || throw(BoundsError(model.species_names, idx))
    # Target the entry compartment (E_idx for SEIR, I_idx for SIR/SIRS) where S_star[idx] acts
    tr = type_reproduction_number(ngm, idx)
    crit_N = tr.controllable && tr.T_type > 0.0 ? (S_star[idx] / tr.T_type) : 0.0
    return (; species=model.species_names[idx], r0=ngm.r0, T_type=tr.T_type,
            controllable=tr.controllable, critical_density=crit_N,
            cull_fraction=tr.critical_control_effort)
end

# ------------------------------------------------------------------------------
# Dilution vs. amplification sweep (Dobson 2004; Keesing et al. 2006)
# ------------------------------------------------------------------------------

"""
    DilutionSweepResult

Immutable result of [`dilution_effect_sweep`](@ref) quantifying whether adding host density
or community richness produces pathogen `:dilution`, `:amplification`, `:neutral`, or
`:non_monotonic` behaviour across a gradient.

Fields:
- `labels::Vector{String}`: step labels along the gradient.
- `gradient::Vector{Float64}`: swept host density or community richness values.
- `r0::Vector{Float64}`: exact community `R_0` at each point.
- `focal_type_reproduction::Vector{Float64}`: type-reproduction number `T_1` of the focal
  reservoir species (`NaN` if not applicable).
- `classification::Symbol`: `:dilution`, `:amplification`, `:neutral`, or `:non_monotonic`.
- `relative_change::Float64`: `(r0[end] - r0[1]) / max(r0[1], eps())`.
"""
struct DilutionSweepResult
    labels::Vector{String}
    gradient::Vector{Float64}
    r0::Vector{Float64}
    focal_type_reproduction::Vector{Float64}
    classification::Symbol
    relative_change::Float64
end

function _classify_dilution(r0s::Vector{Float64})
    diffs = diff(r0s)
    tol = 1e-11 * max(1.0, maximum(abs, r0s))
    all(d -> abs(d) <= tol, diffs) && return :neutral
    all(d -> d <= tol, diffs) && return :dilution
    all(d -> d >= -tol, diffs) && return :amplification
    return :non_monotonic
end

"""
    dilution_effect_sweep(base_model::MultiHostEnvModel,
                          species::Union{Integer,Symbol},
                          densities::AbstractVector{<:Real};
                          focal_species = 1) -> DilutionSweepResult
    dilution_effect_sweep(models::AbstractVector{MultiHostEnvModel};
                          labels = nothing, gradient = nothing,
                          focal_species = 1) -> DilutionSweepResult

Quantify the **dilution versus amplification effect** (Dobson 2004; Keesing et al. 2006) by
evaluating the exact multi-host Next-Generation Matrix `R_0` and focal-reservoir
type-reproduction number `T_focal`:

- First form sweeps the disease-free equilibrium abundance of `species` across `densities`
  (updating `recruitment` proportionally when demographic mortality `mu + culling_rate > 0`,
  or initial `S0` for closed models).
- Second form evaluates an ordered sequence of community assemblages `models` (for example
  increasing host richness from 1 to `k` species).
"""
function dilution_effect_sweep(base_model::MultiHostEnvModel,
                               species::Union{Integer,Symbol},
                               densities::AbstractVector{<:Real};
                               focal_species::Union{Integer,Symbol}=1)
    length(densities) >= 2 ||
        throw(ArgumentError("densities must contain at least 2 points"))
    ds = Float64.(densities)
    (all(isfinite, ds) && minimum(ds) >= 0.0) ||
        throw(TransmissionDomainError("densities must be finite and nonnegative";
                                      parameter=:densities))
    m = _multihost_n_species(base_model)
    sp_idx = if species isa Integer
        Int(species)
    else
        k = findfirst(==(species), base_model.species_names)
        k === nothing &&
            throw(ArgumentError("species :$species not found in $(base_model.species_names)"))
        k
    end
    (1 <= sp_idx <= m) || throw(BoundsError(base_model.species_names, sp_idx))

    focal_idx = if focal_species isa Integer
        Int(focal_species)
    else
        k = findfirst(==(focal_species), base_model.species_names)
        k === nothing &&
            throw(ArgumentError("focal_species :$focal_species not found in $(base_model.species_names)"))
        k
    end
    (1 <= focal_idx <= m) || throw(BoundsError(base_model.species_names, focal_idx))

    n_pts = length(ds)
    r0s = Vector{Float64}(undef, n_pts)
    t_foc = Vector{Float64}(undef, n_pts)
    lbls = Vector{String}(undef, n_pts)
    is_seir = base_model.compartment_type === :SEIR
    mort_sp = base_model.mu[sp_idx] + base_model.culling_rate[sp_idx]

    for (k, d) in enumerate(ds)
        u0_k = copy(base_model.initial_state)
        rec_k = copy(base_model.recruitment)
        if mort_sp > 0.0
            rec_k[sp_idx] = mort_sp * d
        end
        # Update initial susceptible abundance of swept species
        u0_k[sp_idx] = d
        if is_seir
            u0_k[m + sp_idx] = 0.0
            u0_k[2m + sp_idx] = 0.0
            u0_k[3m + sp_idx] = 0.0
        else
            u0_k[m + sp_idx] = 0.0
            u0_k[2m + sp_idx] = 0.0
        end
        mod_k = MultiHostEnvModel(base_model.species_names, base_model.compartment_type,
                                  base_model.transmission_mode, copy(base_model.beta),
                                  copy(base_model.sigma), copy(base_model.gamma),
                                  copy(base_model.omega), rec_k, copy(base_model.mu),
                                  copy(base_model.alpha), copy(base_model.vaccination_rate),
                                  copy(base_model.culling_rate),
                                  copy(base_model.selective_culling_rate),
                                  copy(base_model.treatment_rate),
                                  base_model.has_environment, copy(base_model.shedding),
                                  copy(base_model.env_transmission), base_model.env_decay,
                                  base_model.biosecurity_reduction, u0_k,
                                  base_model.beta_fn, base_model.env_decay_fn)
        ngm = multihost_ngm(mod_k)
        r0s[k] = ngm.r0
        t_foc[k] = type_reproduction_number(ngm, focal_idx).T_type
        lbls[k] = "$(base_model.species_names[sp_idx])=$(round(d; sigdigits=4))"
    end

    cls = _classify_dilution(r0s)
    rel = r0s[1] > 0.0 ? ((r0s[end] - r0s[1]) / r0s[1]) : 0.0
    return DilutionSweepResult(lbls, ds, r0s, t_foc, cls, rel)
end

function dilution_effect_sweep(models::AbstractVector{MultiHostEnvModel};
                               labels::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                               gradient::Union{Nothing,AbstractVector{<:Real}}=nothing,
                               focal_species::Union{Integer,Symbol}=1)
    n_pts = length(models)
    n_pts >= 2 || throw(ArgumentError("models must contain at least 2 community models"))
    grad = gradient === nothing ?
           Float64[Float64(_multihost_n_species(mod)) for mod in models] :
           Float64.(gradient)
    length(grad) == n_pts ||
        throw(DimensionMismatch("gradient length $(length(grad)) != length(models) $n_pts"))
    lbls = labels === nothing ?
           String["community_$k ($(_multihost_n_species(models[k])) spp)" for k in 1:n_pts] :
           String.(labels)
    length(lbls) == n_pts ||
        throw(DimensionMismatch("labels length $(length(lbls)) != length(models) $n_pts"))

    r0s = Vector{Float64}(undef, n_pts)
    t_foc = Vector{Float64}(undef, n_pts)
    for k in 1:n_pts
        mod = models[k]
        ngm = multihost_ngm(mod)
        r0s[k] = ngm.r0
        f_idx = if focal_species isa Integer
            Int(focal_species)
        else
            j = findfirst(==(focal_species), mod.species_names)
            j === nothing ? 1 : j
        end
        t_foc[k] = type_reproduction_number(ngm, f_idx).T_type
    end
    cls = _classify_dilution(r0s)
    rel = r0s[1] > 0.0 ? ((r0s[end] - r0s[1]) / r0s[1]) : 0.0
    return DilutionSweepResult(lbls, grad, r0s, t_foc, cls, rel)
end
