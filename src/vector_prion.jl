# Vector-borne Ross–Macdonald models (single & multi-host, optional EIP & thermal TPCs)
# and Chronic Wasting Disease (CWD) environmental-prion models (Miller et al. 2006;
# Almberg et al. 2011).

# ==============================================================================
# 1. Ross–Macdonald Vector-Borne Transmission
# ==============================================================================

"""
    RossMacdonaldModel(; a, b, c, r, mu_v, nu_v = Inf,
                       M = nothing, H = nothing, m_ratio = nothing,
                       blood_meal_preference = nothing, host_names = nothing,
                       x0 = nothing, z0 = 0.01, e_v0 = 0.0)

Immutable classic and multi-host **Ross–Macdonald** vector-borne epidemic model
(Ross 1911; Macdonald 1957; Smith et al. 2012) tracking infected host prevalence
`x_i ∈ [0, 1]` (`i = 1..m`) and vector infection prevalence (`z` when `nu_v = Inf`, or
`(e_v, z)` with exponential extrinsic incubation period `1 / nu_v` when `isfinite(nu_v)`).

Parameters:
- `a`: biting rate per vector per unit time (`> 0`).
- `b`: vector-to-host transmission probability per infectious bite (`0 < b_i <= 1`).
- `c`: host-to-vector transmission probability per bite on an infected host (`0 <= c_i <= 1`).
- `r`: host recovery rate (`r_i > 0`).
- `mu_v`: adult vector mortality rate (`> 0`).
- `nu_v`: extrinsic incubation rate `1 / EIP` (`> 0` or `Inf` for instantaneous incubation).
- `M`, `H` (or `m_ratio` for single host): vector density `M > 0` and host densities `H_i > 0`.
- `blood_meal_preference`: vector feeding fractions `f_i >= 0`, `sum(f) == 1` (default
  proportional to `H_i` when multi-host, `[1.0]` for single host).
"""
struct RossMacdonaldModel
    host_names::Vector{Symbol}
    a::Float64
    blood_meal_preference::Vector{Float64}
    b::Vector{Float64}
    c::Vector{Float64}
    r::Vector{Float64}
    mu_v::Float64
    nu_v::Float64
    M::Float64
    H::Vector{Float64}
    initial_state::Vector{Float64}
end

function RossMacdonaldModel(;
                            a::Real,
                            b,
                            c,
                            r,
                            mu_v::Real,
                            nu_v::Real=Inf,
                            M::Union{Nothing,Real}=nothing,
                            H=nothing,
                            m_ratio::Union{Nothing,Real}=nothing,
                            blood_meal_preference=nothing,
                            host_names::Union{Nothing,AbstractVector}=nothing,
                            x0=nothing,
                            z0::Real=0.01,
                            e_v0::Real=0.0)
    af, muf, nuf = Float64(a), Float64(mu_v), Float64(nu_v)
    (isfinite(af) && af > 0.0) ||
        throw(TransmissionDomainError("biting rate a must be finite and positive, got $a";
                                      parameter=:a))
    (isfinite(muf) && muf > 0.0) ||
        throw(TransmissionDomainError("vector mortality mu_v must be finite and positive, got $mu_v";
                                      parameter=:mu_v))
    (!isnan(nuf) && nuf > 0.0) ||
        throw(TransmissionDomainError("extrinsic incubation rate nu_v must be positive or Inf, got $nu_v";
                                      parameter=:nu_v))

    # Infer number of host species m
    m = if host_names !== nothing
        length(host_names)
    elseif H isa AbstractVector
        length(H)
    elseif b isa AbstractVector
        length(b)
    elseif c isa AbstractVector
        length(c)
    elseif r isa AbstractVector
        length(r)
    elseif blood_meal_preference isa AbstractVector
        length(blood_meal_preference)
    else
        1
    end
    m >= 1 || throw(TransmissionDomainError("must have at least 1 host species";
                                            parameter=:host_names))

    nms = if host_names === nothing
        m == 1 ? Symbol[:host] : Symbol[Symbol("host_", i) for i in 1:m]
    else
        length(host_names) == m ||
            throw(DimensionMismatch("host_names length $(length(host_names)) != $m"))
        Symbol[Symbol(x) for x in host_names]
    end

    bv = _as_species_vec(b, m, 0.5, :b; positive=true)
    cv = _as_species_vec(c, m, 0.5, :c; nonnegative=true)
    rv = _as_species_vec(r, m, 0.1, :r; positive=true)
    all(<=(1.0), bv) ||
        throw(TransmissionDomainError("transmission probabilities b must lie in (0, 1]";
                                      parameter=:b))
    all(<=(1.0), cv) ||
        throw(TransmissionDomainError("transmission probabilities c must lie in [0, 1]";
                                      parameter=:c))

    Hv = if H !== nothing
        _as_species_vec(H, m, 1.0, :H; positive=true)
    else
        ones(Float64, m)
    end
    Mf = if M !== nothing
        Float64(M)
    elseif m_ratio !== nothing
        Float64(m_ratio) * sum(Hv)
    else
        Float64(sum(Hv))
    end
    (isfinite(Mf) && Mf > 0.0) ||
        throw(TransmissionDomainError("vector density M must be finite and positive, got $Mf";
                                      parameter=:M))

    fv = if blood_meal_preference === nothing
        Hv ./ sum(Hv)
    else
        raw = _as_species_vec(blood_meal_preference, m, 1.0 / m, :blood_meal_preference;
                              nonnegative=true)
        sf = sum(raw)
        sf > 0.0 ||
            throw(TransmissionDomainError("blood_meal_preference must sum to a positive value";
                                          parameter=:blood_meal_preference))
        raw ./ sf
    end

    x0v = x0 === nothing ? fill(0.01, m) :
          _as_species_vec(x0, m, 0.01, :x0; nonnegative=true)
    all(<=(1.0), x0v) ||
        throw(TransmissionDomainError("initial host prevalence x0 must lie in [0, 1]";
                                      parameter=:x0))
    z0f = Float64(z0)
    ev0f = Float64(e_v0)
    (isfinite(z0f) && 0.0 <= z0f <= 1.0) ||
        throw(TransmissionDomainError("initial infectious vector prevalence z0 must lie in [0, 1]";
                                      parameter=:z0))
    (isfinite(ev0f) && 0.0 <= ev0f <= 1.0 && ev0f + z0f <= 1.0 + 1e-12) ||
        throw(TransmissionDomainError("e_v0 and z0 must be nonnegative with e_v0 + z0 <= 1";
                                      parameter=:e_v0))

    u0 = isfinite(nuf) ? vcat(x0v, Float64[ev0f, z0f]) : vcat(x0v, Float64[z0f])
    return RossMacdonaldModel(nms, af, fv, bv, cv, rv, muf, nuf, Mf, Hv, u0)
end

"""
    ross_macdonald_at_temperature(T::Real; a_tpc, b_tpc, c_tpc, mu_v_tpc,
                                  nu_v_tpc = Inf, r = 0.14, M = 10.0, H = 1.0,
                                  kwargs...) -> RossMacdonaldModel

Construct a [`RossMacdonaldModel`](@ref) evaluated at temperature `T` (°C) by plugging
thermal performance curves ([`AbstractTPC`](@ref), callables, or constants) into `a(T)`,
`b(T)`, `c(T)`, `mu_v(T)`, and `nu_v(T)`.
"""
function ross_macdonald_at_temperature(T::Real;
                                       a_tpc,
                                       b_tpc,
                                       c_tpc,
                                       mu_v_tpc,
                                       nu_v_tpc=Inf,
                                       r=0.14,
                                       M=10.0,
                                       H=1.0,
                                       kwargs...)
    Tf = Float64(T)
    a_val = _eval_trait(a_tpc, Tf)
    b_val = _eval_trait(b_tpc, Tf)
    c_val = _eval_trait(c_tpc, Tf)
    mu_val = _eval_trait(mu_v_tpc, Tf)
    nu_val = nu_v_tpc === Inf ? Inf : _eval_trait(nu_v_tpc, Tf)
    M_val = _eval_trait(M, Tf)
    return RossMacdonaldModel(; a=a_val, b=b_val, c=c_val, r, mu_v=mu_val, nu_v=nu_val,
                              M=M_val, H, kwargs...)
end

"""
    vectorial_capacity(model::RossMacdonaldModel; eip_mode = :fixed) -> Float64

Compute the Garrett-Jones (1964) / Macdonald (1957) vectorial capacity:

```math
V_c = \\frac{M}{\\sum_i H_i} \\frac{a^2 \\, p_{\\text{EIP}}}{\\mu_v},
```

where `p_EIP = exp(-mu_v / nu_v)` for `eip_mode = :fixed` (classic fixed-delay EIP,
matching Mordecai et al. 2013/2017) and `p_EIP = nu_v / (nu_v + mu_v)` for
`eip_mode = :exponential` (matching the 1-stage exponential EIP ODE). When `nu_v == Inf`,
`p_EIP = 1`.
"""
function vectorial_capacity(model::RossMacdonaldModel; eip_mode::Symbol=:fixed)
    eip_mode in (:fixed, :exponential) ||
        throw(ArgumentError("eip_mode must be :fixed or :exponential, got :$eip_mode"))
    p_eip = if isinf(model.nu_v)
        1.0
    elseif eip_mode === :fixed
        exp(-model.mu_v / model.nu_v)
    else
        model.nu_v / (model.nu_v + model.mu_v)
    end
    m_tot = model.M / sum(model.H)
    return m_tot * (model.a * model.a * p_eip) / model.mu_v
end

"""
    ross_macdonald_r0(model::RossMacdonaldModel; eip_mode = :fixed) -> NamedTuple

Compute exact Ross–Macdonald reproduction metrics `(; r0_ngm, r0_cycle, vectorial_capacity,
eip_survival, host_contributions)`:

```math
R_{0,\\text{cycle}} = \\sum_{i=1}^m \\frac{M}{H_i} \\frac{a^2 f_i^2 b_i c_i \\, p_{\\text{EIP}}}{r_i \\mu_v},
\\qquad
R_{0,\\text{NGM}} = \\sqrt{R_{0,\\text{cycle}}}.
```
"""
function ross_macdonald_r0(model::RossMacdonaldModel; eip_mode::Symbol=:fixed)
    eip_mode in (:fixed, :exponential) ||
        throw(ArgumentError("eip_mode must be :fixed or :exponential, got :$eip_mode"))
    p_eip = if isinf(model.nu_v)
        1.0
    elseif eip_mode === :fixed
        exp(-model.mu_v / model.nu_v)
    else
        model.nu_v / (model.nu_v + model.mu_v)
    end
    m = length(model.host_names)
    contribs = Vector{Float64}(undef, m)
    for i in 1:m
        mi = model.M / model.H[i]
        fi = model.blood_meal_preference[i]
        contribs[i] = mi * (model.a^2 * fi^2 * model.b[i] * model.c[i] * p_eip) /
                      (model.r[i] * model.mu_v)
    end
    r0_cycle = sum(contribs)
    return (; r0_ngm=sqrt(r0_cycle), r0_cycle,
            vectorial_capacity=vectorial_capacity(model; eip_mode),
            eip_survival=p_eip, host_contributions=contribs)
end

"""
    ross_macdonald_ngm(model::RossMacdonaldModel) -> NextGenerationMatrix

Construct the exact ODE Next-Generation Matrix `(F, V, K = F V⁻¹)` of `model` at the
disease-free equilibrium `u = 0`. Matches `ross_macdonald_r0(model; eip_mode = :exponential).r0_ngm`
identically (and `eip_mode = :fixed` when `nu_v = Inf`).
"""
function ross_macdonald_ngm(model::RossMacdonaldModel)
    m = length(model.host_names)
    has_eip = isfinite(model.nu_v)
    n = m + (has_eip ? 2 : 1)
    F = zeros(Float64, n, n)
    V = zeros(Float64, n, n)
    nms = copy(model.host_names)
    if has_eip
        push!(nms, :vector_E, :vector_I)
        idx_e = m + 1
        idx_z = m + 2
        for i in 1:m
            F[i, idx_z] = (model.M / model.H[i]) * model.a *
                          model.blood_meal_preference[i] * model.b[i]
            F[idx_e, i] = model.a * model.blood_meal_preference[i] * model.c[i]
            V[i, i] = model.r[i]
        end
        V[idx_e, idx_e] = model.nu_v + model.mu_v
        V[idx_z, idx_e] = -model.nu_v
        V[idx_z, idx_z] = model.mu_v
    else
        push!(nms, :vector_I)
        idx_z = m + 1
        for i in 1:m
            F[i, idx_z] = (model.M / model.H[i]) * model.a *
                          model.blood_meal_preference[i] * model.b[i]
            F[idx_z, i] = model.a * model.blood_meal_preference[i] * model.c[i]
            V[i, i] = model.r[i]
        end
        V[idx_z, idx_z] = model.mu_v
    end
    return next_generation_matrix(F, V; names=nms)
end

"""
    ross_macdonald_rhs(model::RossMacdonaldModel, u::AbstractVector, t::Real = 0.0) -> Vector

Right-hand side `du/dt` of [`RossMacdonaldModel`](@ref), compatible with `ForwardDiff`.
"""
function ross_macdonald_rhs(model::RossMacdonaldModel, u::AbstractVector, t::Real=0.0)
    _ = t
    m = length(model.host_names)
    has_eip = isfinite(model.nu_v)
    expected = m + (has_eip ? 2 : 1)
    length(u) == expected ||
        throw(DimensionMismatch("state length $(length(u)) != expected $expected"))
    T = promote_type(eltype(u), Float64)
    du = Vector{T}(undef, expected)
    z = has_eip ? u[m + 2] : u[m + 1]
    vec_foi = zero(T)
    for i in 1:m
        xi = u[i]
        mi = model.M / model.H[i]
        fi = model.blood_meal_preference[i]
        du[i] = mi * model.a * fi * model.b[i] * z * (one(T) - xi) - model.r[i] * xi
        vec_foi += model.a * fi * model.c[i] * xi
    end
    if has_eip
        ev = u[m + 1]
        du[m + 1] = vec_foi * (one(T) - ev - z) - (model.nu_v + model.mu_v) * ev
        du[m + 2] = model.nu_v * ev - model.mu_v * z
    else
        du[m + 1] = vec_foi * (one(T) - z) - model.mu_v * z
    end
    return du
end

"""
    RossMacdonaldSimulation

Immutable output of [`simulate_ross_macdonald`](@ref).

Fields:
- `times::Vector{Float64}`: time grid.
- `host_prevalence::Matrix{Float64}`: infected host prevalences (`n_times × m`).
- `vector_exposed::Union{Nothing,Vector{Float64}}`: exposed vector prevalence (if `isfinite(nu_v)`).
- `vector_infectious::Vector{Float64}`: infectious vector prevalence `z(t)`.
- `states::Matrix{Float64}`: full state matrix.
- `model::RossMacdonaldModel`: immutable model specification.
"""
struct RossMacdonaldSimulation
    times::Vector{Float64}
    host_prevalence::Matrix{Float64}
    vector_exposed::Union{Nothing,Vector{Float64}}
    vector_infectious::Vector{Float64}
    states::Matrix{Float64}
    model::RossMacdonaldModel
end

struct _RossMacdonaldRHSWrap
    model::RossMacdonaldModel
end
(w::_RossMacdonaldRHSWrap)(u, t) = ross_macdonald_rhs(w.model, u, t)

"""
    simulate_ross_macdonald(model::RossMacdonaldModel;
                            tspan = (0.0, 200.0), dt = 0.05,
                            u0 = nothing, clamp_nonnegative = false) -> RossMacdonaldSimulation

Integrate [`RossMacdonaldModel`](@ref) with the built-in fixed-step RK4 integrator.
"""
function simulate_ross_macdonald(model::RossMacdonaldModel;
                                 tspan::Tuple{Real,Real}=(0.0, 200.0),
                                 dt::Real=0.05,
                                 u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                 clamp_nonnegative::Bool=false)
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    length(init) == length(model.initial_state) ||
        throw(DimensionMismatch("u0 length $(length(init)) != state dimension $(length(model.initial_state))"))
    times, states = _rk4_integrate(_RossMacdonaldRHSWrap(model), init, tspan, dt;
                                   clamp_nonnegative)
    m = length(model.host_names)
    has_eip = isfinite(model.nu_v)
    host_prev = states[:, 1:m]
    ev = has_eip ? copy(states[:, m + 1]) : nothing
    z = has_eip ? copy(states[:, m + 2]) : copy(states[:, m + 1])
    return RossMacdonaldSimulation(times, host_prev, ev, z, states, model)
end

# ==============================================================================
# 2. Chronic Wasting Disease (CWD) Direct + Environmental Soil-Prion Model
#    (Miller et al. 2006; Almberg et al. 2011)
# ==============================================================================

"""
    CWDPrionModel(; a = 0.45, K = 1000.0, mu = 0.15, alpha = 0.55,
                  beta_direct = 0.0005, gamma_env = 0.0008,
                  transmission_mode = :density,
                  epsilon_live = 0.35, epsilon_carcass = 1.5, tau_E = 0.15,
                  env_half_saturation = 0.0,
                  harvest_susceptible = 0.0, harvest_infected = 0.0,
                  vaccination_rate = 0.0, carcass_removal = 0.0,
                  recruitment_mode = :logistic, recruitment = nothing,
                  S0 = nothing, I0 = 5.0, V0 = 0.0, E0 = 0.0)

Immutable Chronic Wasting Disease (CWD) cervid–prion ODE model (Miller et al. 2006; Almberg
et al. 2011) tracking state `[S, I, V, E]` (susceptible hosts, infected hosts, vaccinated
immune hosts, and long-lived environmental soil-prion load):

```math
\\frac{dS}{dt} = B(N) - \\lambda S - (\\mu + h_S + \\nu) S,
```
```math
\\frac{dI}{dt} = \\lambda S - (\\mu + \\alpha + h_I) I,
```
```math
\\frac{dV}{dt} = \\nu S - (\\mu + h_S) V,
```
```math
\\frac{dE}{dt} = \\bigl(\\epsilon_{\\text{live}} + (1 - \\phi_{\\text{carcass}}) \\epsilon_{\\text{carcass}} (\\mu + \\alpha)\\bigr) I - \\tau_E E,
```

where `N = S + I + V`, `λ = λ_direct + γ_env * E / (1 + κ * E)`, `h_S = harvest_susceptible`,
`h_I = harvest_infected` (allowing selective culling when `h_I > h_S`), `ν = vaccination_rate`,
and `ϕ_carcass = carcass_removal ∈ [0, 1]` reduces environmental prion deposition from
infected carcasses.
"""
struct CWDPrionModel
    a::Float64
    K::Float64
    mu::Float64
    alpha::Float64
    beta_direct::Float64
    gamma_env::Float64
    transmission_mode::Symbol
    epsilon_live::Float64
    epsilon_carcass::Float64
    tau_E::Float64
    env_half_saturation::Float64
    harvest_susceptible::Float64
    harvest_infected::Float64
    vaccination_rate::Float64
    carcass_removal::Float64
    recruitment_mode::Symbol
    recruitment::Float64
    initial_state::Vector{Float64}
end

function CWDPrionModel(;
                       a::Real=0.45,
                       K::Real=1000.0,
                       mu::Real=0.15,
                       alpha::Real=0.55,
                       beta_direct::Real=0.0005,
                       gamma_env::Real=0.0008,
                       transmission_mode::Symbol=:density,
                       epsilon_live::Real=0.35,
                       epsilon_carcass::Real=1.5,
                       tau_E::Real=0.15,
                       env_half_saturation::Real=0.0,
                       harvest_susceptible::Real=0.0,
                       harvest_infected::Real=0.0,
                       vaccination_rate::Real=0.0,
                       carcass_removal::Real=0.0,
                       recruitment_mode::Symbol=:logistic,
                       recruitment::Union{Nothing,Real}=nothing,
                       S0::Union{Nothing,Real}=nothing,
                       I0::Real=5.0,
                       V0::Real=0.0,
                       E0::Real=0.0)
    transmission_mode in (:density, :frequency) ||
        throw(ArgumentError("transmission_mode must be :density or :frequency, got :$transmission_mode"))
    recruitment_mode in (:logistic, :constant) ||
        throw(ArgumentError("recruitment_mode must be :logistic or :constant, got :$recruitment_mode"))

    af, Kf, muf, alf = Float64(a), Float64(K), Float64(mu), Float64(alpha)
    bdf, gef = Float64(beta_direct), Float64(gamma_env)
    elf, ecf, tauf, kapf = Float64(epsilon_live), Float64(epsilon_carcass), Float64(tau_E),
                           Float64(env_half_saturation)
    hsf, hif, nuf, phif = Float64(harvest_susceptible), Float64(harvest_infected),
                          Float64(vaccination_rate), Float64(carcass_removal)

    (isfinite(af) && af > 0.0) ||
        throw(TransmissionDomainError("birth rate a must be positive, got $a";
                                      parameter=:a))
    (isfinite(Kf) && Kf > 0.0) ||
        throw(TransmissionDomainError("carrying capacity K must be positive, got $K";
                                      parameter=:K))
    (isfinite(muf) && muf > 0.0) ||
        throw(TransmissionDomainError("natural mortality mu must be positive, got $mu";
                                      parameter=:mu))
    (isfinite(alf) && alf >= 0.0) ||
        throw(TransmissionDomainError("disease mortality alpha must be nonnegative, got $alpha";
                                      parameter=:alpha))
    (isfinite(bdf) && bdf >= 0.0 && isfinite(gef) && gef >= 0.0) ||
        throw(TransmissionDomainError("beta_direct and gamma_env must be nonnegative";
                                      parameter=:beta_direct))
    (isfinite(elf) && elf >= 0.0 && isfinite(ecf) && ecf >= 0.0) ||
        throw(TransmissionDomainError("epsilon_live and epsilon_carcass must be nonnegative";
                                      parameter=:epsilon_live))
    (isfinite(tauf) && tauf > 0.0) ||
        throw(TransmissionDomainError("prion decay rate tau_E must be positive, got $tau_E";
                                      parameter=:tau_E))
    (isfinite(kapf) && kapf >= 0.0) ||
        throw(TransmissionDomainError("env_half_saturation must be nonnegative, got $env_half_saturation";
                                      parameter=:env_half_saturation))
    (isfinite(hsf) && hsf >= 0.0 && isfinite(hif) && hif >= 0.0) ||
        throw(TransmissionDomainError("harvest rates must be nonnegative";
                                      parameter=:harvest_susceptible))
    (isfinite(nuf) && nuf >= 0.0) ||
        throw(TransmissionDomainError("vaccination_rate must be nonnegative, got $vaccination_rate";
                                      parameter=:vaccination_rate))
    (isfinite(phif) && 0.0 <= phif <= 1.0) ||
        throw(TransmissionDomainError("carcass_removal must lie in [0, 1], got $carcass_removal";
                                      parameter=:carcass_removal))

    rec_f = if recruitment !== nothing
        Float64(recruitment)
    else
        muf * Kf * max(0.0, 1.0 - muf / af)
    end
    (isfinite(rec_f) && rec_f >= 0.0) ||
        throw(TransmissionDomainError("recruitment must be finite and nonnegative, got $rec_f";
                                      parameter=:recruitment))

    i0f, v0f, e0f = Float64(I0), Float64(V0), Float64(E0)
    (isfinite(i0f) && i0f >= 0.0 && isfinite(v0f) && v0f >= 0.0 && isfinite(e0f) &&
     e0f >= 0.0) ||
        throw(TransmissionDomainError("I0, V0, E0 must be finite and nonnegative";
                                      parameter=:I0))

    s0f = if S0 !== nothing
        Float64(S0)
    else
        n_eq = recruitment_mode === :logistic ? (Kf * max(0.0, 1.0 - muf / af)) :
               (rec_f / muf)
        max(0.0, n_eq - i0f - v0f)
    end
    (isfinite(s0f) && s0f >= 0.0) ||
        throw(TransmissionDomainError("S0 must be finite and nonnegative, got $s0f";
                                      parameter=:S0))

    return CWDPrionModel(af, Kf, muf, alf, bdf, gef, transmission_mode, elf, ecf, tauf,
                         kapf, hsf, hif, nuf, phif, recruitment_mode, rec_f,
                         Float64[s0f, i0f, v0f, e0f])
end

"""
    cwd_dfe(model::CWDPrionModel) -> Vector{Float64}

Compute the exact disease-free equilibrium `[S*, 0, V*, 0]` of [`CWDPrionModel`](@ref)
accounting for harvest `harvest_susceptible` and vaccination `vaccination_rate`.
"""
function cwd_dfe(model::CWDPrionModel)
    mort_S = model.mu + model.harvest_susceptible
    N_star = if model.recruitment_mode === :logistic
        model.a > mort_S ? (model.K * (1.0 - mort_S / model.a)) : 0.0
    else
        model.recruitment / mort_S
    end
    denom = mort_S + model.vaccination_rate
    S_star = denom > 0.0 ? (N_star * mort_S / denom) : N_star
    V_star = denom > 0.0 ? (N_star * model.vaccination_rate / denom) : 0.0
    return Float64[S_star, 0.0, V_star, 0.0]
end

"""
    cwd_ngm(model::CWDPrionModel; dfe = nothing) -> NextGenerationMatrix

Compute the exact Next-Generation Matrix of [`CWDPrionModel`](@ref) on infected
compartments `[:I, :E]` at `dfe` (default [`cwd_dfe`](@ref)`(model)`).

Yields `R_0 = R_{0,direct} + R_{0,env}`, where:
```math
R_{0,\\text{direct}} = \\frac{\\beta_{\\text{eff}} S^*}{\\mu + \\alpha + h_I},
\\qquad
R_{0,\\text{env}} = \\frac{\\gamma_e \\bigl(\\epsilon_{\\text{live}} + (1 - \\phi_{\\text{carcass}}) \\epsilon_{\\text{carcass}} (\\mu + \\alpha)\\bigr) S^*}{(\\mu + \\alpha + h_I) \\tau_E}.
```
"""
function cwd_ngm(model::CWDPrionModel; dfe::Union{Nothing,AbstractVector{<:Real}}=nothing)
    u_dfe = dfe === nothing ? cwd_dfe(model) : Float64.(dfe)
    S_star = u_dfe[1]
    N_star = u_dfe[1] + u_dfe[2] + u_dfe[3]
    beta_eff = if model.transmission_mode === :frequency
        N_star > 0.0 ? (model.beta_direct / N_star) : 0.0
    else
        model.beta_direct
    end
    eps_eff = model.epsilon_live +
              (1.0 - model.carcass_removal) * model.epsilon_carcass *
              (model.mu + model.alpha)
    inf_exit = model.mu + model.alpha + model.harvest_infected
    F = Float64[beta_eff * S_star model.gamma_env * S_star;
                0.0 0.0]
    V = Float64[inf_exit 0.0;
                -eps_eff model.tau_E]
    return next_generation_matrix(F, V; names=[:I, :E])
end

"""
    cwd_rhs(model::CWDPrionModel, u::AbstractVector, t::Real = 0.0) -> Vector

Right-hand side `du/dt` of [`CWDPrionModel`](@ref) for state `[S, I, V, E]`, compatible
with `ForwardDiff` automatic differentiation.
"""
function cwd_rhs(model::CWDPrionModel, u::AbstractVector, t::Real=0.0)
    _ = t
    length(u) == 4 ||
        throw(DimensionMismatch("CWDPrionModel state must have length 4 ([S, I, V, E]), got $(length(u))"))
    S, I_c, V_c, E = u[1], u[2], u[3], u[4]
    N = S + I_c + V_c
    births = if model.recruitment_mode === :logistic
        model.a * N * (one(N) - N / model.K)
    else
        oftype(N, model.recruitment)
    end
    foi_dir = if model.transmission_mode === :frequency
        N > zero(N) ? (model.beta_direct * I_c / N) : zero(N)
    else
        model.beta_direct * I_c
    end
    foi_env = model.env_half_saturation > 0.0 ?
              (model.gamma_env * E / (one(E) + model.env_half_saturation * E)) :
              (model.gamma_env * E)
    foi = foi_dir + foi_env
    mort_S = model.mu + model.harvest_susceptible
    inf_exit = model.mu + model.alpha + model.harvest_infected
    eps_eff = model.epsilon_live +
              (1.0 - model.carcass_removal) * model.epsilon_carcass *
              (model.mu + model.alpha)

    dS = births - foi * S - (mort_S + model.vaccination_rate) * S
    dI = foi * S - inf_exit * I_c
    dV = model.vaccination_rate * S - mort_S * V_c
    dE = eps_eff * I_c - model.tau_E * E
    return [dS, dI, dV, dE]
end

"""
    CWDSimulation

Immutable output of [`simulate_cwd`](@ref).

Fields:
- `times::Vector{Float64}`: time grid (years).
- `S::Vector{Float64}`: susceptible host density.
- `I::Vector{Float64}`: CWD-infected host density.
- `V::Vector{Float64}`: vaccinated host density.
- `E::Vector{Float64}`: environmental soil-prion load.
- `N::Vector{Float64}`: total host density `S + I + V`.
- `prevalence::Vector{Float64}`: infection prevalence `I / max(N, eps())`.
- `states::Matrix{Float64}`: full state trajectory (`n_times × 4`).
- `model::CWDPrionModel`: immutable model specification.
"""
struct CWDSimulation
    times::Vector{Float64}
    S::Vector{Float64}
    I::Vector{Float64}
    V::Vector{Float64}
    E::Vector{Float64}
    N::Vector{Float64}
    prevalence::Vector{Float64}
    states::Matrix{Float64}
    model::CWDPrionModel
end

struct _CWDRHSWrap
    model::CWDPrionModel
end
(w::_CWDRHSWrap)(u, t) = cwd_rhs(w.model, u, t)

"""
    simulate_cwd(model::CWDPrionModel; tspan = (0.0, 50.0), dt = 0.02,
                 u0 = nothing, clamp_nonnegative = false) -> CWDSimulation

Integrate [`CWDPrionModel`](@ref) using the built-in fixed-step RK4 integrator.
"""
function simulate_cwd(model::CWDPrionModel;
                      tspan::Tuple{Real,Real}=(0.0, 50.0),
                      dt::Real=0.02,
                      u0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                      clamp_nonnegative::Bool=false)
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    length(init) == 4 ||
        throw(DimensionMismatch("u0 length $(length(init)) != 4"))
    times, states = _rk4_integrate(_CWDRHSWrap(model), init, tspan, dt; clamp_nonnegative)
    S = copy(states[:, 1])
    I_c = copy(states[:, 2])
    V_c = copy(states[:, 3])
    E = copy(states[:, 4])
    N = S .+ I_c .+ V_c
    prev = Float64[N[k] > 0.0 ? I_c[k] / N[k] : 0.0 for k in eachindex(times)]
    return CWDSimulation(times, S, I_c, V_c, E, N, prev, states, model)
end
