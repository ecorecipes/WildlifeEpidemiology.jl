# Multi-host and environmental-pool compartmental transmission models (SIR / SEIR / SIRS + W)
# unifying directly and indirectly transmitted wildlife diseases (Bd, avian influenza,
# anthrax, Lyme/West Nile communities, and plant-soil pathogens).

function _as_species_vec(
        val, m::Int, default_val::Float64, name::Symbol;
        nonnegative::Bool = true, positive::Bool = false
    )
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
            throw(TransmissionDomainError("$name must be finite, got $x"; parameter = name))
        if positive && x <= 0.0
            throw(TransmissionDomainError("$name must be positive, got $x"; parameter = name))
        elseif nonnegative && x < 0.0
            throw(
                TransmissionDomainError(
                    "$name must be nonnegative, got $x";
                    parameter = name
                )
            )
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
                      beta_fn = nothing, env_decay_fn = nothing,
                      host_demography = :constant,
                      intrinsic_growth = nothing, carrying_capacity = nothing,
                      allee_threshold = nothing, allee_a = nothing,
                      allee_h = nothing)

Immutable `m`-species wildlife epidemic model with `:SIR`, `:SEIR`, or `:SIRS` dynamics,
`:density` or `:frequency`-dependent inter- and intra-specific transmission matrix
`beta[i, j]` (transmission to species `i` from infectious species `j`), demographic
recruitment and mortality, disease-induced mortality `alpha`, management controls
(`vaccination_rate`, `culling_rate`, `selective_culling_rate`, `treatment_rate`,
`biosecurity_reduction`), an optional environmental pathogen pool `W` (shedding
`shedding`, environmental uptake `env_transmission`, and decay `env_decay`), optional
time-varying forcing callbacks `beta_fn(t)` (returning a nonnegative `m × m` transmission
matrix, or scalar when `m == 1`) and `env_decay_fn(t)` (returning a nonnegative scalar
environmental decay rate), and optional host demography mode `host_demography`:

- `:constant` (default): constant external recruitment `recruitment[i]` into `S_i`,
  preserving 100% backwards compatibility with classic SIR/SEIR/SIRS dynamics.
- `:logistic`: density-dependent logistic host growth with per-species intrinsic growth rate
  `intrinsic_growth[i]`, carrying capacity `carrying_capacity[i]`, optional multiplicative
  strong Allee threshold `allee_threshold[i] ∈ [0, K_i)`, and optional Holling-II Allee
  mortality sink `allee_a[i] * N_i / (allee_h[i] + N_i)`. Enables true disease-mediated
  apparent-competition host extinction (`N_i -> 0`) when shared-pathogen pressure pushes a
  vulnerable host below persistence or across its Allee threshold.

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
    beta_fn::Union{Nothing, Function}
    env_decay_fn::Union{Nothing, Function}
    host_demography::Symbol
    intrinsic_growth::Vector{Float64}
    carrying_capacity::Vector{Float64}
    allee_threshold::Vector{Float64}
    allee_a::Vector{Float64}
    allee_h::Vector{Float64}
end

function MultiHostEnvModel(
        species_names::Vector{Symbol},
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
        initial_state::Vector{Float64},
        beta_fn::Union{Nothing, Function},
        env_decay_fn::Union{Nothing, Function}
    )
    m = length(species_names)
    return MultiHostEnvModel(
        species_names, compartment_type, transmission_mode, beta,
        sigma, gamma, omega, recruitment, mu, alpha,
        vaccination_rate, culling_rate, selective_culling_rate,
        treatment_rate, has_environment, shedding, env_transmission,
        env_decay, biosecurity_reduction, initial_state, beta_fn,
        env_decay_fn, :constant, zeros(Float64, m), fill(Inf, m),
        zeros(Float64, m), zeros(Float64, m), ones(Float64, m)
    )
end

function MultiHostEnvModel(
        species_names::Vector{Symbol},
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
        initial_state::Vector{Float64}
    )
    return MultiHostEnvModel(
        species_names, compartment_type, transmission_mode, beta,
        sigma, gamma, omega, recruitment, mu, alpha,
        vaccination_rate, culling_rate, selective_culling_rate,
        treatment_rate, has_environment, shedding, env_transmission,
        env_decay, biosecurity_reduction, initial_state, nothing,
        nothing
    )
end

function _validate_beta_value(raw, m::Int)
    if raw isa Real
        m == 1 ||
            throw(
            TransmissionDomainError(
                "beta_fn returned scalar for $m-species model; expected ($m, $m) matrix";
                parameter = :beta_fn
            )
        )
        (isfinite(raw) && raw >= zero(raw)) ||
            throw(
            TransmissionDomainError(
                "beta_fn returned non-finite or negative value $raw";
                parameter = :beta_fn
            )
        )
        return fill(float(raw), 1, 1)
    elseif raw isa AbstractMatrix{<:Real}
        size(raw) == (m, m) ||
            throw(
            TransmissionDomainError(
                "beta_fn returned matrix of size $(size(raw)), expected ($m, $m)";
                parameter = :beta_fn
            )
        )
        (all(isfinite, raw) && minimum(raw) >= 0) ||
            throw(
            TransmissionDomainError(
                "beta_fn entries must be finite and nonnegative";
                parameter = :beta_fn
            )
        )
        return raw
    end
    return throw(
        TransmissionDomainError(
            "beta_fn must return an AbstractMatrix{<:Real} (or Real for 1-species models)";
            parameter = :beta_fn
        )
    )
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
        throw(
        TransmissionDomainError(
            "env_decay_fn must return a Real scalar";
            parameter = :env_decay_fn
        )
    )
    vf = float(val)
    (isfinite(vf) && vf >= zero(vf)) ||
        throw(
        TransmissionDomainError(
            "env_decay_fn($t) must be finite and nonnegative, got $val";
            parameter = :env_decay_fn
        )
    )
    return vf
end

function MultiHostEnvModel(;
        beta,
        gamma,
        species_names::Union{Nothing, AbstractVector} = nothing,
        compartment_type::Symbol = :SIR,
        transmission_mode::Symbol = :density,
        sigma = nothing,
        omega = nothing,
        N0 = nothing,
        mu = nothing,
        recruitment = nothing,
        alpha = nothing,
        vaccination_rate = nothing,
        culling_rate = nothing,
        selective_culling_rate = nothing,
        treatment_rate = nothing,
        shedding = nothing,
        env_transmission = nothing,
        env_decay::Real = 0.0,
        biosecurity_reduction::Real = 0.0,
        W0::Real = 0.0,
        has_environment::Union{Nothing, Bool} = nothing,
        S0 = nothing,
        E0 = nothing,
        I0 = nothing,
        R0 = nothing,
        initial_state::Union{Nothing, AbstractVector{<:Real}} = nothing,
        beta_fn::Union{Nothing, Function} = nothing,
        env_decay_fn::Union{Nothing, Function} = nothing,
        host_demography::Symbol = :constant,
        intrinsic_growth = nothing,
        carrying_capacity = nothing,
        allee_threshold = nothing,
        allee_a = nothing,
        allee_h = nothing
    )
    compartment_type in (:SIR, :SEIR, :SIRS) ||
        throw(ArgumentError("compartment_type must be :SIR, :SEIR, or :SIRS, got :$compartment_type"))
    transmission_mode in (:density, :frequency) ||
        throw(ArgumentError("transmission_mode must be :density or :frequency, got :$transmission_mode"))
    host_demography in (:constant, :logistic) ||
        throw(ArgumentError("host_demography must be :constant or :logistic, got :$host_demography"))

    beta_mat = if beta isa Real
        fill(Float64(beta), 1, 1)
    elseif beta isa AbstractMatrix{<:Real}
        Matrix{Float64}(beta)
    else
        throw(ArgumentError("beta must be a Real or square AbstractMatrix{<:Real}"))
    end
    m, m2 = size(beta_mat)
    (m == m2 && m >= 1) ||
        throw(
        TransmissionDomainError(
            "beta must be a non-empty square matrix, got $(size(beta_mat))";
            parameter = :beta
        )
    )
    (all(isfinite, beta_mat) && minimum(beta_mat) >= 0.0) ||
        throw(
        TransmissionDomainError(
            "beta entries must be finite and nonnegative";
            parameter = :beta
        )
    )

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

    gamma_v = _as_species_vec(gamma, m, 0.0, :gamma; nonnegative = true)
    sigma_v = if compartment_type === :SEIR
        _as_species_vec(sigma === nothing ? 0.2 : sigma, m, 0.2, :sigma; positive = true)
    else
        _as_species_vec(sigma, m, 0.0, :sigma; nonnegative = true)
    end
    omega_v = if compartment_type === :SIRS
        _as_species_vec(omega === nothing ? 0.05 : omega, m, 0.05, :omega; nonnegative = true)
    else
        _as_species_vec(omega, m, 0.0, :omega; nonnegative = true)
    end
    mu_v = _as_species_vec(mu, m, 0.0, :mu; nonnegative = true)
    alpha_v = _as_species_vec(alpha, m, 0.0, :alpha; nonnegative = true)
    vacc_v = _as_species_vec(vaccination_rate, m, 0.0, :vaccination_rate; nonnegative = true)
    cull_v = _as_species_vec(culling_rate, m, 0.0, :culling_rate; nonnegative = true)
    sel_cull_v = _as_species_vec(
        selective_culling_rate, m, 0.0, :selective_culling_rate;
        nonnegative = true
    )
    treat_v = _as_species_vec(treatment_rate, m, 0.0, :treatment_rate; nonnegative = true)

    shed_v = _as_species_vec(shedding, m, 0.0, :shedding; nonnegative = true)
    env_tr_v = _as_species_vec(
        env_transmission, m, 0.0, :env_transmission;
        nonnegative = true
    )
    delta = Float64(env_decay)
    (isfinite(delta) && delta >= 0.0) ||
        throw(
        TransmissionDomainError(
            "env_decay must be finite and nonnegative, got $env_decay";
            parameter = :env_decay
        )
    )
    phi = Float64(biosecurity_reduction)
    (isfinite(phi) && 0.0 <= phi <= 1.0) ||
        throw(
        TransmissionDomainError(
            "biosecurity_reduction must lie in [0, 1], got $biosecurity_reduction";
            parameter = :biosecurity_reduction
        )
    )
    w0_f = Float64(W0)
    (isfinite(w0_f) && w0_f >= 0.0) ||
        throw(
        TransmissionDomainError(
            "W0 must be finite and nonnegative, got $W0";
            parameter = :W0
        )
    )

    if beta_fn !== nothing
        _validate_beta_value(beta_fn(0.0), m)
    end
    delta0 = if env_decay_fn !== nothing
        v0 = env_decay_fn(0.0)
        v0 isa Real ||
            throw(
            TransmissionDomainError(
                "env_decay_fn must return a Real scalar";
                parameter = :env_decay_fn
            )
        )
        vf0 = Float64(v0)
        (isfinite(vf0) && vf0 >= 0.0) ||
            throw(
            TransmissionDomainError(
                "env_decay_fn(0.0) must be finite and nonnegative, got $v0";
                parameter = :env_decay_fn
            )
        )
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
        throw(
            TransmissionDomainError(
                "env_decay must be strictly positive when environmental reservoir is enabled";
                parameter = :env_decay
            )
        )
    end

    for i in 1:m
        exit_i = gamma_v[i] + treat_v[i] + mu_v[i] + alpha_v[i] + cull_v[i] + sel_cull_v[i]
        exit_i > 0.0 ||
            throw(
            TransmissionDomainError(
                "species :$(nms[i]) has zero total infectious removal rate";
                parameter = :gamma
            )
        )
    end

    n_blocks = compartment_type === :SEIR ? 4 : 3
    expected_len = n_blocks * m + (env_flag ? 1 : 0)

    u0 = if initial_state !== nothing
        length(initial_state) == expected_len ||
            throw(DimensionMismatch("initial_state length $(length(initial_state)) != expected $expected_len"))
        u = Float64.(initial_state)
        (all(isfinite, u) && minimum(u) >= 0.0) ||
            throw(
            TransmissionDomainError(
                "initial_state entries must be finite and nonnegative";
                parameter = :initial_state
            )
        )
        u
    else
        N0_vec = if N0 !== nothing
            _as_species_vec(N0, m, 1.0, :N0; positive = true)
        elseif S0 !== nothing
            s_tmp = _as_species_vec(S0, m, 1.0, :S0; nonnegative = true)
            e_tmp = compartment_type === :SEIR ?
                _as_species_vec(E0, m, 0.0, :E0; nonnegative = true) : zeros(Float64, m)
            i_tmp = _as_species_vec(I0, m, 0.0, :I0; nonnegative = true)
            r_tmp = _as_species_vec(R0, m, 0.0, :R0; nonnegative = true)
            s_tmp .+ e_tmp .+ i_tmp .+ r_tmp
        else
            ones(Float64, m)
        end
        i_v = I0 === nothing ? (0.01 .* N0_vec) :
            _as_species_vec(I0, m, 0.0, :I0; nonnegative = true)
        e_v = compartment_type === :SEIR ?
            _as_species_vec(E0, m, 0.0, :E0; nonnegative = true) : zeros(Float64, m)
        r_v = _as_species_vec(R0, m, 0.0, :R0; nonnegative = true)
        s_v = if S0 !== nothing
            _as_species_vec(S0, m, 0.0, :S0; nonnegative = true)
        else
            rem = N0_vec .- e_v .- i_v .- r_v
            minimum(rem) >= -1.0e-12 ||
                throw(TransmissionDomainError("E0 + I0 + R0 exceeds N0"; parameter = :S0))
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
        N_ref = N0 !== nothing ? _as_species_vec(N0, m, 1.0, :N0; positive = true) : init_N
        mu_v .* N_ref
    else
        _as_species_vec(recruitment, m, 0.0, :recruitment; nonnegative = true)
    end

    r_v = if host_demography === :logistic
        _as_species_vec(
            intrinsic_growth === nothing ? 0.5 : intrinsic_growth,
            m, 0.5, :intrinsic_growth; nonnegative = true
        )
    else
        _as_species_vec(intrinsic_growth, m, 0.0, :intrinsic_growth; nonnegative = true)
    end

    K_v = if host_demography === :logistic
        if carrying_capacity === nothing
            N_ref_K = N0 !== nothing ? _as_species_vec(N0, m, 1.0, :N0; positive = true) :
                Float64[x > 0.0 ? x : 1.0 for x in init_N]
            N_ref_K
        else
            _as_species_vec(carrying_capacity, m, 1.0, :carrying_capacity; positive = true)
        end
    else
        if carrying_capacity === nothing
            fill(Inf, m)
        else
            k_raw = carrying_capacity isa Real ? fill(Float64(carrying_capacity), m) :
                Float64.(carrying_capacity)
            length(k_raw) == m ||
                throw(DimensionMismatch("carrying_capacity length $(length(k_raw)) must match number of species $m"))
            for x in k_raw
                (!isnan(x) && x > 0.0) ||
                    throw(TransmissionDomainError("carrying_capacity must be positive (or Inf), got $x"; parameter = :carrying_capacity))
            end
            k_raw
        end
    end

    allee_th_v = _as_species_vec(allee_threshold, m, 0.0, :allee_threshold; nonnegative = true)
    allee_a_v = _as_species_vec(allee_a, m, 0.0, :allee_a; nonnegative = true)
    allee_h_v = _as_species_vec(
        allee_h === nothing ? (any(>(0.0), allee_a_v) ? 0.2 : 1.0) : allee_h,
        m, 1.0, :allee_h; positive = true
    )

    if host_demography === :logistic
        for i in 1:m
            allee_th_v[i] < K_v[i] ||
                throw(
                TransmissionDomainError(
                    "allee_threshold[$i] ($(allee_th_v[i])) must be strictly less than carrying_capacity[$i] ($(K_v[i]))";
                    parameter = :allee_threshold
                )
            )
        end
    end

    return MultiHostEnvModel(
        nms, compartment_type, transmission_mode, beta_mat, sigma_v,
        gamma_v, omega_v, rec_v, mu_v, alpha_v, vacc_v, cull_v,
        sel_cull_v, treat_v, env_flag, shed_v, env_tr_v, delta, phi,
        u0, beta_fn, env_decay_fn, host_demography, r_v, K_v,
        allee_th_v, allee_a_v, allee_h_v
    )
end

function _logistic_birth_and_extra_mort(
        r::Float64, K::Float64, mu::Float64, A::Float64, a::Float64, h::Float64, N
    )
    allee_rate = a > 0.0 ? (a / (h + N)) : zero(N)
    if A > 0.0
        x = N / K
        a_frac = A / K
        b_pc = mu + r * (1.0 + a_frac) * x
        m_extra = r * (a_frac + x * x) + allee_rate
        return b_pc, m_extra
    else
        b_pc = r + mu
        m_extra = (r / K) * N + allee_rate
        return b_pc, m_extra
    end
end

function _logistic_net_growth(
        r::Float64, K::Float64, cull::Float64, A::Float64, a::Float64, h::Float64, N::Float64
    )
    allee_rate = a > 0.0 ? (a / (h + N)) : 0.0
    if A > 0.0
        return r * (1.0 - N / K) * ((N - A) / K) - cull - allee_rate
    else
        return r * (1.0 - N / K) - cull - allee_rate
    end
end

function _logistic_dfe_and_allee(
        r::Float64, K::Float64, cull::Float64, A::Float64, a::Float64, h::Float64
    )
    r <= 0.0 && return (0.0, 0.0)
    if A == 0.0
        if a == 0.0
            n_star = max(0.0, K * (1.0 - cull / r))
            return (n_star, 0.0)
        end
        q = r / K
        r_eff = r - cull
        b_c = q * h - r_eff
        c_c = a - r_eff * h
        disc = b_c * b_c - 4.0 * q * c_c
        disc < 0.0 && return (0.0, 0.0)
        sq = sqrt(disc)
        root_hi = (-b_c + sq) / (2.0 * q)
        root_lo = (-b_c - sq) / (2.0 * q)
        n_star = root_hi > 0.0 ? root_hi : 0.0
        n_allee = root_lo > 0.0 ? root_lo : 0.0
        return (n_star, n_allee)
    end
    if cull == 0.0 && a == 0.0
        return (K, A)
    end
    # General smooth root search on (0, K] for multiplicative Allee + culling/Holling-II sink
    n_grid = 200
    best_N = 0.5 * (A + K)
    best_g = _logistic_net_growth(r, K, cull, A, a, h, best_N)
    for k in 1:n_grid
        nk = K * (k / n_grid)
        gk = _logistic_net_growth(r, K, cull, A, a, h, nk)
        if gk > best_g
            best_g = gk
            best_N = nk
        end
    end
    best_g <= 0.0 && return (0.0, 0.0)
    # Upper stable equilibrium in [best_N, K]
    lo, hi = best_N, K
    for _ in 1:64
        mid = 0.5 * (lo + hi)
        if _logistic_net_growth(r, K, cull, A, a, h, mid) >= 0.0
            lo = mid
        else
            hi = mid
        end
    end
    n_star = 0.5 * (lo + hi)
    # Lower unstable Allee threshold in [0, best_N]
    g0 = _logistic_net_growth(r, K, cull, A, a, h, 0.0)
    n_allee = if g0 < 0.0
        lo_a, hi_a = 0.0, best_N
        for _ in 1:64
            mid = 0.5 * (lo_a + hi_a)
            if _logistic_net_growth(r, K, cull, A, a, h, mid) < 0.0
                lo_a = mid
            else
                hi_a = mid
            end
        end
        0.5 * (lo_a + hi_a)
    else
        0.0
    end
    return (n_star, n_allee)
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
    is_logistic = model.host_demography === :logistic
    for i in 1:m
        mort = model.mu[i] + model.culling_rate[i]
        nu = model.vaccination_rate[i]
        om = model.compartment_type === :SIRS ? model.omega[i] : 0.0
        if is_logistic
            N_tot_i, _ = _logistic_dfe_and_allee(
                model.intrinsic_growth[i], model.carrying_capacity[i],
                model.culling_rate[i], model.allee_threshold[i],
                model.allee_a[i], model.allee_h[i]
            )
            _, m_extra = _logistic_birth_and_extra_mort(
                model.intrinsic_growth[i], model.carrying_capacity[i],
                model.mu[i], model.allee_threshold[i],
                model.allee_a[i], model.allee_h[i], N_tot_i
            )
            mort_eff = mort + m_extra
            denom = mort_eff + nu + om
            if denom > 0.0 && N_tot_i > 0.0
                S_star[i] = N_tot_i * (mort_eff + om) / denom
                R_star[i] = N_tot_i * nu / denom
            else
                S_star[i] = N_tot_i
                R_star[i] = 0.0
            end
        else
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
function multihost_rhs(model::MultiHostEnvModel, u::AbstractVector, t::Real = 0.0)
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
    is_logistic = model.host_demography === :logistic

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
        nu_i = model.vaccination_rate[i]
        om_i = model.compartment_type === :SIRS ? model.omega[i] : 0.0
        rec_rate = model.gamma[i] + model.treatment_rate[i]

        if is_logistic
            Ni = is_seir ? (Si + u[m + i] + Ii + Ri) : (Si + Ii + Ri)
            b_pc, m_extra = _logistic_birth_and_extra_mort(
                model.intrinsic_growth[i], model.carrying_capacity[i],
                model.mu[i], model.allee_threshold[i],
                model.allee_a[i], model.allee_h[i], Ni
            )
            mort_eff = model.mu[i] + model.culling_rate[i] + m_extra
            inf_exit = rec_rate + mort_eff + model.alpha[i] + model.selective_culling_rate[i]
            du[i] = b_pc * Ni - inf_flow - (mort_eff + nu_i) * Si + om_i * Ri
            if is_seir
                Ei = u[m + i]
                sig_i = model.sigma[i]
                du[m + i] = inf_flow - (sig_i + mort_eff) * Ei
                du[i_off + i] = sig_i * Ei - inf_exit * Ii
            else
                du[i_off + i] = inf_flow - inf_exit * Ii
            end
            du[r_off + i] = rec_rate * Ii + nu_i * Si - (mort_eff + om_i) * Ri
        else
            mort_base = model.mu[i] + model.culling_rate[i]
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
        end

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
    E::Union{Nothing, Matrix{Float64}}
    I::Matrix{Float64}
    R::Matrix{Float64}
    W::Union{Nothing, Vector{Float64}}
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
function simulate_multihost(
        model::MultiHostEnvModel;
        tspan::Tuple{Real, Real} = (0.0, 100.0),
        dt::Real = 0.05,
        u0::Union{Nothing, AbstractVector{<:Real}} = nothing,
        clamp_nonnegative::Bool = false,
        pulses::AbstractVector{<:PulseEvent} = PulseEvent[]
    )
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    length(init) == length(model.initial_state) ||
        throw(DimensionMismatch("u0 length $(length(init)) != state dimension $(length(model.initial_state))"))
    times, states = _rk4_integrate(
        _MultiHostRHSWrap(model), init, tspan, dt;
        clamp_nonnegative, pulses
    )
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

    is_logistic = model.host_demography === :logistic

    if is_seir
        for i in 1:m
            push!(inf_names, Symbol(model.species_names[i], "_E"))
        end
        for i in 1:m
            push!(inf_names, Symbol(model.species_names[i], "_I"))
        end
        model.has_environment && push!(inf_names, :W)

        for i in 1:m
            m_extra = if is_logistic
                Ni_star = u_dfe[i] + u_dfe[m + i] + u_dfe[2m + i] + u_dfe[3m + i]
                _logistic_birth_and_extra_mort(
                    model.intrinsic_growth[i], model.carrying_capacity[i],
                    model.mu[i], model.allee_threshold[i],
                    model.allee_a[i], model.allee_h[i], Ni_star
                )[2]
            else
                0.0
            end
            mort_base = model.mu[i] + model.culling_rate[i] + m_extra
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
            m_extra = if is_logistic
                Ni_star = u_dfe[i] + u_dfe[m + i] + u_dfe[2m + i]
                _logistic_birth_and_extra_mort(
                    model.intrinsic_growth[i], model.carrying_capacity[i],
                    model.mu[i], model.allee_threshold[i],
                    model.allee_a[i], model.allee_h[i], Ni_star
                )[2]
            else
                0.0
            end
            mort_base = model.mu[i] + model.culling_rate[i] + m_extra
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
function multihost_ngm(
        model::MultiHostEnvModel;
        dfe::Union{Nothing, AbstractVector{<:Real}} = nothing,
        t::Real = 0.0
    )
    u_dfe = dfe === nothing ? multihost_dfe(model) : Float64.(dfe)
    F, V, inf_names = _multihost_fv(model, u_dfe, Float64(t))
    return next_generation_matrix(F, V; names = inf_names)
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
function multihost_floquet_r0(
        model::MultiHostEnvModel, period::Real;
        dfe::Union{Nothing, AbstractVector{<:Real}} = nothing,
        n_steps::Int = 200, kwargs...
    )
    u_dfe = dfe === nothing ? multihost_dfe(model) : Float64.(dfe)
    return seasonal_floquet_r0(
        _MultiHostFFunc(model, u_dfe),
        _MultiHostVFunc(model, u_dfe), period;
        n_steps, kwargs...
    )
end

function critical_culling_threshold(
        model::MultiHostEnvModel;
        target_species::Union{Nothing, Integer, Symbol} = nothing
    )
    model.transmission_mode === :density ||
        throw(
        TransmissionDomainError(
            "critical_culling_threshold for MultiHostEnvModel requires transmission_mode = :density";
            parameter = :transmission_mode
        )
    )
    ngm = multihost_ngm(model)
    u_dfe = multihost_dfe(model)
    m = _multihost_n_species(model)
    S_star = u_dfe[1:m]
    if target_species === nothing
        r0 = ngm.r0
        scale = r0 > 0.0 ? (1.0 / r0) : Inf
        cull_frac = r0 > 1.0 ? (1.0 - 1.0 / r0) : 0.0
        return (;
            r0, critical_density = scale .* S_star, cull_fraction = cull_frac,
            controllable = true,
        )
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
    return (;
        species = model.species_names[idx], r0 = ngm.r0, T_type = tr.T_type,
        controllable = tr.controllable, critical_density = crit_N,
        cull_fraction = tr.critical_control_effort,
    )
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
    tol = 1.0e-11 * max(1.0, maximum(abs, r0s))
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
function dilution_effect_sweep(
        base_model::MultiHostEnvModel,
        species::Union{Integer, Symbol},
        densities::AbstractVector{<:Real};
        focal_species::Union{Integer, Symbol} = 1
    )
    length(densities) >= 2 ||
        throw(ArgumentError("densities must contain at least 2 points"))
    ds = Float64.(densities)
    (all(isfinite, ds) && minimum(ds) >= 0.0) ||
        throw(
        TransmissionDomainError(
            "densities must be finite and nonnegative";
            parameter = :densities
        )
    )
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
        r_k = copy(base_model.intrinsic_growth)
        K_k = copy(base_model.carrying_capacity)
        allee_th_k = copy(base_model.allee_threshold)
        if base_model.host_demography === :logistic
            if d > 0.0
                K_k[sp_idx] = d
                allee_th_k[sp_idx] = min(allee_th_k[sp_idx], 0.99 * d)
            else
                r_k[sp_idx] = 0.0
                allee_th_k[sp_idx] = 0.0
            end
        elseif mort_sp > 0.0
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
        mod_k = MultiHostEnvModel(
            base_model.species_names, base_model.compartment_type,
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
            base_model.beta_fn, base_model.env_decay_fn,
            base_model.host_demography, r_k, K_k,
            allee_th_k, copy(base_model.allee_a), copy(base_model.allee_h)
        )
        ngm = multihost_ngm(mod_k)
        r0s[k] = ngm.r0
        t_foc[k] = type_reproduction_number(ngm, focal_idx).T_type
        lbls[k] = "$(base_model.species_names[sp_idx])=$(round(d; sigdigits = 4))"
    end

    cls = _classify_dilution(r0s)
    rel = r0s[1] > 0.0 ? ((r0s[end] - r0s[1]) / r0s[1]) : 0.0
    return DilutionSweepResult(lbls, ds, r0s, t_foc, cls, rel)
end

function dilution_effect_sweep(
        models::AbstractVector{MultiHostEnvModel};
        labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        gradient::Union{Nothing, AbstractVector{<:Real}} = nothing,
        focal_species::Union{Integer, Symbol} = 1
    )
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

# ------------------------------------------------------------------------------
# Holt's apparent competition & sign-dual press inversion diagnostic
# ------------------------------------------------------------------------------

struct _MultiHostFrozenRHSWrap
    model::MultiHostEnvModel
    t::Float64
end
(w::_MultiHostFrozenRHSWrap)(u) = multihost_rhs(w.model, u, w.t)

"""
    ApparentCompetitionDiagnostic

Immutable diagnostic returned by [`apparent_competition_diagnostic`](@ref) quantifying
Holt (1977) pathogen-mediated apparent competition between a tolerant `reservoir` host and
a `vulnerable` host sharing direct or environmental transmission in a
[`MultiHostEnvModel`](@ref).

Fields:
- `reservoir_species::Symbol`, `vulnerable_species::Symbol`: resolved species names.
- `reservoir_idx::Int`, `vulnerable_idx::Int`: species indices in `1:m`.
- `baseline_vulnerable_density::Float64`: final vulnerable host density with reservoir absent.
- `cooccurring_vulnerable_density::Float64`: final vulnerable host density with reservoir present.
- `indirect_suppression::Float64`: fractional suppression `(N_base - N_co) / max(N_base, eps())`
  (`> 0` indicates net indirect suppression by the reservoir).
- `baseline_r0::Float64`, `community_r0::Float64`: exact NGM ``R_0`` without and with the reservoir.
- `reservoir_amplification_ratio::Float64`: `community_r0 / baseline_r0` (`Inf` when
  `baseline_r0 == 0` and `community_r0 > 0`).
- `reservoir_type_reproduction::Float64`: reservoir type-reproduction number ``T_{\\text{res}}``.
- `env_pool_baseline::Float64`, `env_pool_cooccurring::Float64`: final environmental pathogen
  reservoir `W` without and with the reservoir host (`0.0` when `has_environment == false`).
- `env_amplification_ratio::Float64`: `W_co / W_base` (`NaN` when `has_environment == false`).
- `vulnerable_allee_threshold::Float64`: effective Allee threshold of the vulnerable host
  (`0.0` when absent).
- `persistence_threshold::Float64`: persistence cutoff evaluated.
- `below_persistence_threshold::Bool`: `true` if `cooccurring_vulnerable_density < persistence_threshold`.
- `below_allee_threshold::Bool`: `true` if `vulnerable_allee_threshold > 0` and
  `cooccurring_vulnerable_density < vulnerable_allee_threshold`.
- `apparent_extinction::Bool`: `true` if the vulnerable host persists without the reservoir
  (`baseline_vulnerable_density >= persistence_threshold`) but is driven below the
  persistence or Allee threshold when co-occurring with the reservoir.
- `indirect_press_effect::Float64`: indirect press effect of reservoir host density on
  vulnerable host abundance (negative under apparent competition).
- `pool_press_effect::Float64`: press response of vulnerable host abundance to shared
  pathogen/reservoir pool enrichment (negative for enemy reservoirs, opposite in sign to a
  shared resource pool).
- `sign_dual_inversion_risk::Bool`: `true` when the shared pathogen pool mediates negative
  host–host apparent competition whose press sensitivity to pool enrichment has the inverted
  (negative) sign relative to a shared resource pool—flagging Holt sign-dual misdiagnosis
  risk.
- `risk_classification::Symbol`: `:apparent_extinction`, `:severe_suppression`,
  `:moderate_suppression`, or `:weak_or_none`.
- `baseline_simulation::MultiHostSimulation`, `cooccurring_simulation::MultiHostSimulation`:
  full simulated trajectories for reservoir-absent and co-occurring communities.
"""
struct ApparentCompetitionDiagnostic
    reservoir_species::Symbol
    vulnerable_species::Symbol
    reservoir_idx::Int
    vulnerable_idx::Int
    baseline_vulnerable_density::Float64
    cooccurring_vulnerable_density::Float64
    indirect_suppression::Float64
    baseline_r0::Float64
    community_r0::Float64
    reservoir_amplification_ratio::Float64
    reservoir_type_reproduction::Float64
    env_pool_baseline::Float64
    env_pool_cooccurring::Float64
    env_amplification_ratio::Float64
    vulnerable_allee_threshold::Float64
    persistence_threshold::Float64
    below_persistence_threshold::Bool
    below_allee_threshold::Bool
    apparent_extinction::Bool
    indirect_press_effect::Float64
    pool_press_effect::Float64
    sign_dual_inversion_risk::Bool
    risk_classification::Symbol
    baseline_simulation::MultiHostSimulation
    cooccurring_simulation::MultiHostSimulation
end

function _resolve_multihost_sp_idx(
        model::MultiHostEnvModel, species::Union{Integer, Symbol}, argname::Symbol
    )
    m = _multihost_n_species(model)
    idx = if species isa Integer
        Int(species)
    else
        k = findfirst(==(species), model.species_names)
        k === nothing &&
            throw(ArgumentError("$argname :$species not found in $(model.species_names)"))
        k
    end
    (1 <= idx <= m) || throw(BoundsError(model.species_names, idx))
    return idx
end

function _species_compartment_indices(model::MultiHostEnvModel, idx::Int)
    m = _multihost_n_species(model)
    if model.compartment_type === :SEIR
        return (idx, m + idx, 2m + idx, 3m + idx)
    end
    return (idx, m + idx, 2m + idx)
end

function _model_without_species(model::MultiHostEnvModel, drop_idx::Int)
    m = _multihost_n_species(model)
    is_seir = model.compartment_type === :SEIR
    u0 = copy(model.initial_state)
    u0[drop_idx] = 0.0
    u0[m + drop_idx] = 0.0
    u0[2m + drop_idx] = 0.0
    if is_seir
        u0[3m + drop_idx] = 0.0
    end
    rec = copy(model.recruitment)
    rec[drop_idx] = 0.0
    r_g = copy(model.intrinsic_growth)
    r_g[drop_idx] = 0.0
    allee_th = copy(model.allee_threshold)
    allee_th[drop_idx] = 0.0
    return MultiHostEnvModel(
        model.species_names, model.compartment_type,
        model.transmission_mode, copy(model.beta),
        copy(model.sigma), copy(model.gamma),
        copy(model.omega), rec, copy(model.mu),
        copy(model.alpha), copy(model.vaccination_rate),
        copy(model.culling_rate),
        copy(model.selective_culling_rate),
        copy(model.treatment_rate),
        model.has_environment, copy(model.shedding),
        copy(model.env_transmission), model.env_decay,
        model.biosecurity_reduction, u0,
        model.beta_fn, model.env_decay_fn,
        model.host_demography, r_g, copy(model.carrying_capacity),
        allee_th, copy(model.allee_a), copy(model.allee_h)
    )
end

"""
    apparent_competition_diagnostic(model::MultiHostEnvModel,
                                    reservoir = 1, vulnerable = 2;
                                    tspan = (0.0, 200.0), dt = 0.05,
                                    persistence_threshold = 0.05,
                                    allee_threshold = nothing,
                                    clamp_nonnegative = true) -> ApparentCompetitionDiagnostic

Quantify Holt (1977) pathogen-mediated apparent competition between a tolerant `reservoir`
host and a `vulnerable` host in `model` by contrasting the co-occurring community against a
reservoir-absent counterfactual:

1. **Indirect suppression & apparent extinction**: compares final vulnerable host abundance
   with versus without the reservoir, flagging whether the vulnerable host is driven below
   `persistence_threshold` or its effective Allee threshold (particularly under
   `host_demography = :logistic`).
2. **Reservoir amplification**: computes exact NGM ``R_0`` amplification
   (`community_r0 / baseline_r0`), reservoir type-reproduction number ``T_{\\text{res}}``,
   and environmental pathogen pool amplification `W_co / W_base`.
3. **Sign-dual press inversion risk**: evaluates both the indirect host–host press effect
   and the shared-pool press sensitivity (via the Jacobian press matrix ``-J^{-1}`` at an
   interior stable equilibrium, or biosecurity/reservoir perturbation when extirpated),
   flagging when pool enrichment suppresses the vulnerable host (exact sign-dual of a
   shared resource pool).
"""
function apparent_competition_diagnostic(
        model::MultiHostEnvModel,
        reservoir::Union{Integer, Symbol} = 1,
        vulnerable::Union{Integer, Symbol} = 2;
        tspan::Tuple{Real, Real} = (0.0, 200.0),
        dt::Real = 0.05,
        persistence_threshold::Real = 0.05,
        allee_threshold::Union{Nothing, Real} = nothing,
        clamp_nonnegative::Bool = true
    )::ApparentCompetitionDiagnostic
    m = _multihost_n_species(model)
    m >= 2 || throw(ArgumentError("apparent_competition_diagnostic requires at least 2 host species, got $m"))
    res_idx = _resolve_multihost_sp_idx(model, reservoir, :reservoir)
    vuln_idx = _resolve_multihost_sp_idx(model, vulnerable, :vulnerable)
    res_idx != vuln_idx ||
        throw(ArgumentError("reservoir and vulnerable must refer to distinct species"))

    p_thresh = Float64(persistence_threshold)
    (isfinite(p_thresh) && p_thresh >= 0.0) ||
        throw(
        TransmissionDomainError(
            "persistence_threshold must be finite and nonnegative, got $persistence_threshold";
            parameter = :persistence_threshold
        )
    )

    eff_allee = if allee_threshold !== nothing
        at = Float64(allee_threshold)
        (isfinite(at) && at >= 0.0) ||
            throw(
            TransmissionDomainError(
                "allee_threshold must be finite and nonnegative, got $allee_threshold";
                parameter = :allee_threshold
            )
        )
        at
    elseif model.host_demography === :logistic
        _, n_allee = _logistic_dfe_and_allee(
            model.intrinsic_growth[vuln_idx], model.carrying_capacity[vuln_idx],
            model.culling_rate[vuln_idx], model.allee_threshold[vuln_idx],
            model.allee_a[vuln_idx], model.allee_h[vuln_idx]
        )
        n_allee
    else
        0.0
    end

    model_no_res = _model_without_species(model, res_idx)
    ngm_base = multihost_ngm(model_no_res)
    ngm_comm = multihost_ngm(model)
    base_r0 = ngm_base.r0
    comm_r0 = ngm_comm.r0
    amp_ratio = if base_r0 > 1.0e-12
        comm_r0 / base_r0
    elseif comm_r0 > 1.0e-12
        Inf
    else
        1.0
    end
    t_res = type_reproduction_number(ngm_comm, res_idx).T_type

    sim_base = simulate_multihost(model_no_res; tspan, dt, clamp_nonnegative)
    sim_co = simulate_multihost(model; tspan, dt, clamp_nonnegative)

    N_base = sim_base.total_population[end, vuln_idx]
    N_co = sim_co.total_population[end, vuln_idx]
    N_res_co = sim_co.total_population[end, res_idx]
    suppression = N_base > 1.0e-12 ? ((N_base - N_co) / N_base) : 0.0

    w_base_vec = sim_base.W
    w_co_vec = sim_co.W
    w_base = w_base_vec === nothing ? 0.0 : w_base_vec[end]
    w_co = w_co_vec === nothing ? 0.0 : w_co_vec[end]
    env_amp = if !model.has_environment
        NaN
    elseif w_base > 1.0e-12
        w_co / w_base
    elseif w_co > 1.0e-12
        Inf
    else
        1.0
    end

    below_pers = N_co < p_thresh
    below_allee = eff_allee > 0.0 && N_co < eff_allee
    app_ext = (N_base >= p_thresh) && (below_pers || below_allee)

    # Press-response analysis: exact Jacobian -J^{-1} at interior stable equilibrium, with
    # smooth finite-difference / counterfactual fallback when vulnerable host is extirpated.
    u_end = vec(sim_co.states[end, :])
    vuln_inds = _species_compartment_indices(model, vuln_idx)
    indirect_press = N_res_co > 1.0e-12 ? ((N_co - N_base) / N_res_co) : 0.0
    pool_press = 0.0

    used_jacobian_press = false
    if N_co > 1.0e-6
        J_raw = ForwardDiff.jacobian(_MultiHostFrozenRHSWrap(model, Float64(tspan[2])), u_end)
        if J_raw isa AbstractMatrix && all(isfinite, J_raw)
            J = Matrix{Float64}(J_raw)
            eigs = eigvals(J)
            max_re = maximum(real, eigs)
            F_lu = lu(J; check = false)
            if max_re < -1.0e-7 && issuccess(F_lu)
                S_press = -(F_lu \ Matrix{Float64}(I, size(J, 1), size(J, 1)))
                # Press on reservoir susceptible recruitment -> total vulnerable host density
                ind_j = sum(S_press[k, res_idx] for k in vuln_inds)
                if isfinite(ind_j)
                    indirect_press = ind_j
                end
                if model.has_environment
                    w_col = size(J, 2)
                    p_j = sum(S_press[k, w_col] for k in vuln_inds)
                    if isfinite(p_j)
                        pool_press = p_j
                        used_jacobian_press = true
                    end
                else
                    # Direct shared-pathogen pressure: press on reservoir I compartment
                    res_i_col = (model.compartment_type === :SEIR ? 2m : m) + res_idx
                    p_j = sum(S_press[k, res_i_col] for k in vuln_inds)
                    if isfinite(p_j)
                        pool_press = p_j
                        used_jacobian_press = true
                    end
                end
            end
        end
    end

    if !used_jacobian_press
        # Finite press perturbation on shared pathogen pool (reduced decay / higher shedding)
        if model.has_environment
            # Increasing biosecurity / env_decay reduces W; conversely reducing env_decay enriches W
            dec_up = model.env_decay * 1.5
            mod_bio = MultiHostEnvModel(
                model.species_names, model.compartment_type,
                model.transmission_mode, copy(model.beta),
                copy(model.sigma), copy(model.gamma),
                copy(model.omega), copy(model.recruitment), copy(model.mu),
                copy(model.alpha), copy(model.vaccination_rate),
                copy(model.culling_rate),
                copy(model.selective_culling_rate),
                copy(model.treatment_rate),
                model.has_environment, copy(model.shedding),
                copy(model.env_transmission), dec_up,
                model.biosecurity_reduction, copy(model.initial_state),
                model.beta_fn, model.env_decay_fn,
                model.host_demography, copy(model.intrinsic_growth),
                copy(model.carrying_capacity), copy(model.allee_threshold),
                copy(model.allee_a), copy(model.allee_h)
            )
            sim_bio = simulate_multihost(mod_bio; tspan, dt, clamp_nonnegative)
            N_bio = sim_bio.total_population[end, vuln_idx]
            w_bio_vec = sim_bio.W
            w_bio = w_bio_vec === nothing ? 0.0 : w_bio_vec[end]
            dw = w_co - w_bio
            if abs(dw) > 1.0e-12
                pool_press = (N_co - N_bio) / dw
            elseif N_co < N_base && w_co > w_base
                pool_press = (N_co - N_base) / max(w_co - w_base, 1.0e-12)
            end
        elseif N_co < N_base && N_res_co > 1.0e-12
            pool_press = (N_co - N_base) / N_res_co
        end
    end

    sign_dual_risk = (suppression > 0.05) &&
        (
            pool_press < -1.0e-9 ||
            (model.has_environment && w_co > w_base + 1.0e-12 && indirect_press < -1.0e-9)
        )

    risk_cls = if app_ext
        :apparent_extinction
    elseif suppression >= 0.5
        :severe_suppression
    elseif suppression >= 0.15
        :moderate_suppression
    else
        :weak_or_none
    end

    return ApparentCompetitionDiagnostic(
        model.species_names[res_idx], model.species_names[vuln_idx],
        res_idx, vuln_idx, N_base, N_co, suppression,
        base_r0, comm_r0, amp_ratio, t_res,
        w_base, w_co, env_amp, eff_allee, p_thresh,
        below_pers, below_allee, app_ext,
        indirect_press, pool_press, sign_dual_risk, risk_cls,
        sim_base, sim_co
    )
end
