# Disease management interventions, DiseaseManagementProblem, EcologicalInterfaces adapter
# verbs, weak-dependency extension stubs (zero method overwrites), sentinel surveillance
# helpers, Tables.jl row tables, and Base.show displays.

# ------------------------------------------------------------------------------
# 1. Typed Disease Management Actions (EcologicalInterfaces.AbstractEcologicalAction)
# ------------------------------------------------------------------------------

"""
    VaccinationAction(name, rate; species = nothing, efficacy = 1.0)
    VaccinationAction(rate; name = :vaccination, species = nothing, efficacy = 1.0)

An `EcologicalInterfaces.AbstractEcologicalAction` applying continuous vaccination at
effective rate `rate * efficacy` (`>= 0`) to a [`MultiHostEnvModel`](@ref) (either all
species when `species === nothing` or selected species indices/names) or a
[`CWDPrionModel`](@ref).
"""
struct VaccinationAction <: AbstractEcologicalAction
    name::Symbol
    rate::Float64
    efficacy::Float64
    species::Union{Nothing, Vector{Union{Int, Symbol}}}
    function VaccinationAction(
            name::Union{Symbol, AbstractString}, rate::Real;
            species = nothing, efficacy::Real = 1.0
        )
        rf = Float64(rate)
        ef = Float64(efficacy)
        (isfinite(rf) && rf >= 0.0) ||
            throw(
            TransmissionDomainError(
                "vaccination rate must be finite and nonnegative, got $rate";
                parameter = :rate
            )
        )
        (isfinite(ef) && 0.0 < ef <= 1.0) ||
            throw(
            TransmissionDomainError(
                "vaccine efficacy must lie in (0, 1], got $efficacy";
                parameter = :efficacy
            )
        )
        sp = _normalise_target_species(species)
        return new(Symbol(name), rf, ef, sp)
    end
end

function VaccinationAction(
        rate::Real; name::Union{Symbol, AbstractString} = :vaccination,
        species = nothing, efficacy::Real = 1.0
    )
    return VaccinationAction(name, rate; species, efficacy)
end

"""
    CullingAction(name, rate; selective = false, bycatch_rate = 0.0, species = nothing)
    CullingAction(rate; name = :culling, selective = false, bycatch_rate = 0.0, species = nothing)

An `EcologicalInterfaces.AbstractEcologicalAction` applying wildlife culling / harvest at
rate `rate >= 0`:
- `selective = false`: non-selective harvest across all host compartments.
- `selective = true`: selective removal targeting infectious hosts at `rate` (with optional
  susceptible bycatch harvest `bycatch_rate >= 0`, default `0.0`).
"""
struct CullingAction <: AbstractEcologicalAction
    name::Symbol
    rate::Float64
    selective::Bool
    bycatch_rate::Float64
    species::Union{Nothing, Vector{Union{Int, Symbol}}}
    function CullingAction(
            name::Union{Symbol, AbstractString}, rate::Real;
            selective::Bool = false, bycatch_rate::Real = 0.0, species = nothing
        )
        rf = Float64(rate)
        bf = Float64(bycatch_rate)
        (isfinite(rf) && rf >= 0.0) ||
            throw(
            TransmissionDomainError(
                "culling rate must be finite and nonnegative, got $rate";
                parameter = :rate
            )
        )
        (isfinite(bf) && bf >= 0.0) ||
            throw(
            TransmissionDomainError(
                "bycatch_rate must be finite and nonnegative, got $bycatch_rate";
                parameter = :bycatch_rate
            )
        )
        sp = _normalise_target_species(species)
        return new(Symbol(name), rf, selective, bf, sp)
    end
end

function CullingAction(
        rate::Real; name::Union{Symbol, AbstractString} = :culling,
        selective::Bool = false, bycatch_rate::Real = 0.0, species = nothing
    )
    return CullingAction(name, rate; selective, bycatch_rate, species)
end

"""
    BiosecurityAction(name, reduction)
    BiosecurityAction(reduction; name = :biosecurity)

An `EcologicalInterfaces.AbstractEcologicalAction` reducing environmental shedding, carcass
deposition, vector density, or network contact transmission by fraction `reduction ∈ [0, 1]`.
"""
struct BiosecurityAction <: AbstractEcologicalAction
    name::Symbol
    reduction::Float64
    function BiosecurityAction(name::Union{Symbol, AbstractString}, reduction::Real)
        rf = Float64(reduction)
        (isfinite(rf) && 0.0 <= rf <= 1.0) ||
            throw(
            TransmissionDomainError(
                "biosecurity reduction must lie in [0, 1], got $reduction";
                parameter = :reduction
            )
        )
        return new(Symbol(name), rf)
    end
end

function BiosecurityAction(reduction::Real; name::Union{Symbol, AbstractString} = :biosecurity)
    return BiosecurityAction(name, reduction)
end

"""
    TreatmentAction(name, rate; species = nothing)
    TreatmentAction(rate; name = :treatment, species = nothing)

An `EcologicalInterfaces.AbstractEcologicalAction` applying therapeutic / anthelmintic
treatment at rate `rate >= 0` (enhancing recovery in [`MultiHostEnvModel`](@ref),
[`RossMacdonaldModel`](@ref), and [`NetworkEpidemicModel`](@ref), or adult parasite
mortality in [`AndersonMayMacroparasiteModel`](@ref)).
"""
struct TreatmentAction <: AbstractEcologicalAction
    name::Symbol
    rate::Float64
    species::Union{Nothing, Vector{Union{Int, Symbol}}}
    function TreatmentAction(
            name::Union{Symbol, AbstractString}, rate::Real;
            species = nothing
        )
        rf = Float64(rate)
        (isfinite(rf) && rf >= 0.0) ||
            throw(
            TransmissionDomainError(
                "treatment rate must be finite and nonnegative, got $rate";
                parameter = :rate
            )
        )
        sp = _normalise_target_species(species)
        return new(Symbol(name), rf, sp)
    end
end

function TreatmentAction(
        rate::Real; name::Union{Symbol, AbstractString} = :treatment,
        species = nothing
    )
    return TreatmentAction(name, rate; species)
end

"""
    CompositeDiseaseAction(name, actions)

An `EcologicalInterfaces.AbstractEcologicalAction` applying an ordered portfolio of
disease-management actions (for example combined vaccination and carcass-removal
biosecurity) sequentially to a model.
"""
struct CompositeDiseaseAction <: AbstractEcologicalAction
    name::Symbol
    actions::Vector{AbstractEcologicalAction}
    function CompositeDiseaseAction(
            name::Union{Symbol, AbstractString},
            actions::AbstractVector{<:AbstractEcologicalAction}
        )
        isempty(actions) &&
            throw(ArgumentError("CompositeDiseaseAction requires at least one action"))
        return new(Symbol(name), AbstractEcologicalAction[a for a in actions])
    end
end

function _normalise_target_species(species)
    species === nothing && return nothing
    if species isa Integer
        return Union{Int, Symbol}[Int(species)]
    elseif species isa Symbol
        return Union{Int, Symbol}[species]
    elseif species isa AbstractVector
        out = Union{Int, Symbol}[]
        for s in species
            if s isa Integer
                push!(out, Int(s))
            elseif s isa Symbol
                push!(out, s)
            else
                throw(ArgumentError("species selector entries must be Integer or Symbol, got $(typeof(s))"))
            end
        end
        isempty(out) && throw(ArgumentError("species selector must not be empty"))
        return out
    end
    return throw(ArgumentError("species must be nothing, Integer, Symbol, or vector thereof"))
end

function _resolve_species_mask(species, nms::Vector{Symbol})
    m = length(nms)
    species === nothing && return trues(m)
    mask = falses(m)
    for s in species
        idx = if s isa Int
            s
        else
            k = findfirst(==(s), nms)
            k === nothing &&
                throw(ArgumentError("species :$s not found in $nms"))
            k
        end
        (1 <= idx <= m) || throw(BoundsError(nms, idx))
        mask[idx] = true
    end
    return mask
end

# ------------------------------------------------------------------------------
# 2. Sentinel Surveillance & Freedom-from-Disease Core Helper
# ------------------------------------------------------------------------------

function _log_binom_pmf(n::Int, k::Int, p::Float64)
    if p <= 0.0
        return k == 0 ? 0.0 : -Inf
    elseif p >= 1.0
        return k == n ? 0.0 : -Inf
    end
    lc = loggamma(n + 1.0) - loggamma(k + 1.0) - loggamma(n - k + 1.0)
    return lc + k * log(p) + (n - k) * log1p(-p)
end

"""
    sentinel_detection_probabilities(prevalence::Real, n_sampled::Integer;
                                     sensitivity = 1.0, specificity = 1.0) -> NamedTuple

Compute exact Rogan–Gladen (1978) apparent test positivity and binomial sentinel
surveillance detection probabilities for `n_sampled` tested wildlife hosts at true
prevalence `prevalence ∈ [0, 1]` with diagnostic `sensitivity ∈ [0, 1]` and
`specificity ∈ [0, 1]`:

- `apparent_prevalence = prevalence * sensitivity + (1 - prevalence) * (1 - specificity)`
- `prob_zero_positive = (1 - apparent_prevalence)^n_sampled`
- `prob_any_positive = 1 - prob_zero_positive` (herd sensitivity / outbreak detection probability)
- `count_pmf`: exact vector of `P(Y = k)` for `k = 0..n_sampled`.
"""
function sentinel_detection_probabilities(
        prevalence::Real, n_sampled::Integer;
        sensitivity::Real = 1.0,
        specificity::Real = 1.0
    )
    p = Float64(prevalence)
    se = Float64(sensitivity)
    sp = Float64(specificity)
    n = Int(n_sampled)
    (isfinite(p) && 0.0 <= p <= 1.0) ||
        throw(
        TransmissionDomainError(
            "prevalence must lie in [0, 1], got $prevalence";
            parameter = :prevalence
        )
    )
    (isfinite(se) && 0.0 <= se <= 1.0) ||
        throw(
        TransmissionDomainError(
            "sensitivity must lie in [0, 1], got $sensitivity";
            parameter = :sensitivity
        )
    )
    (isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(
        TransmissionDomainError(
            "specificity must lie in [0, 1], got $specificity";
            parameter = :specificity
        )
    )
    n >= 1 || throw(ArgumentError("n_sampled must be >= 1, got $n_sampled"))

    p_app = clamp(p * se + (1.0 - p) * (1.0 - sp), 0.0, 1.0)
    pmf = Vector{Float64}(undef, n + 1)
    for k in 0:n
        pmf[k + 1] = exp(_log_binom_pmf(n, k, p_app))
    end
    pmf ./= sum(pmf)
    p0 = pmf[1]
    p_any = clamp(1.0 - p0, 0.0, 1.0)
    return (;
        apparent_prevalence = p_app, prob_zero_positive = p0, prob_any_positive = p_any,
        count_pmf = pmf,
    )
end

# ------------------------------------------------------------------------------
# 3. DiseaseManagementProblem & EcologicalInterfaces Adapter Verbs
# ------------------------------------------------------------------------------

function _normalise_named_list(items, label::AbstractString)
    if items isa NamedTuple
        out = Pair{Symbol, Any}[Symbol(k) => v for (k, v) in pairs(items)]
        isempty(out) && throw(ArgumentError("$label must not be empty"))
        return out
    end
    out = Pair{Symbol, Any}[]
    for item in items
        item isa Pair ||
            throw(ArgumentError("$label must be a NamedTuple or collection of `name => value` pairs"))
        push!(out, Symbol(first(item)) => last(item))
    end
    isempty(out) && throw(ArgumentError("$label must not be empty"))
    nms = Symbol[first(p) for p in out]
    allunique(nms) || throw(ArgumentError("$label names must be distinct: $nms"))
    return out
end

"""
    DiseaseManagementProblem(model, actions, scenarios;
                             weights = nothing, tspan = (0.0, 50.0), dt = 0.05,
                             action_costs = nothing, utility = :final_host_density)

Immutable wildlife disease management decision specification bundling:
- `model`: a [`MultiHostEnvModel`](@ref), [`CWDPrionModel`](@ref),
  [`AndersonMayMacroparasiteModel`](@ref), [`RossMacdonaldModel`](@ref), or
  [`NetworkEpidemicModel`](@ref).
- `actions`: collection of `name => action` pairs (or `NamedTuple`) where each `action` is
  [`VaccinationAction`](@ref), [`CullingAction`](@ref), [`BiosecurityAction`](@ref),
  [`TreatmentAction`](@ref), [`CompositeDiseaseAction`](@ref), `NoIntervention`, or a
  parameter override `NamedTuple`.
- `scenarios`: collection of `name => θ::NamedTuple` pairs (or `NamedTuple` of
  `NamedTuple`s) representing uncertain epidemiological states of nature.
- `weights`: optional nonnegative prior weights over `scenarios` (normalised to sum to 1).
- `tspan`, `dt`: simulation horizon and RK4 step size.
- `action_costs`: optional `Dict`/`NamedTuple`/pairs mapping action names to intervention
  costs deducted from utility when constructing a `DecisionAnalysis.DecisionProblem`.
- `utility`: outcome field `Symbol` or callable `f(sim) -> Real` (or `f(sim, action_cost)`).

Implements all six `EcologicalInterfaces` verbs (`with_parameters`, `apply_action`,
`simulate`, `outcome`, `parameter_draws`, `draw_weights`) and converts directly into a
`DecisionAnalysis.DecisionProblem` via [`disease_decision_problem`](@ref).
"""
struct DiseaseManagementProblem{M, U}
    model::M
    actions::Vector{Pair{Symbol, Any}}
    scenarios::Vector{Pair{Symbol, NamedTuple}}
    weights::Vector{Float64}
    tspan::Tuple{Float64, Float64}
    dt::Float64
    action_costs::Dict{Symbol, Float64}
    utility::U
end

function DiseaseManagementProblem(
        model::M, actions, scenarios;
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        tspan::Tuple{Real, Real} = (0.0, 50.0),
        dt::Real = 0.05,
        action_costs = nothing,
        utility::U = :final_host_density
    ) where {M, U}
    act_pairs = _normalise_named_list(actions, "actions")
    sc_raw = _normalise_named_list(scenarios, "scenarios")
    sc_pairs = Pair{Symbol, NamedTuple}[]
    for (nm, val) in sc_raw
        val isa NamedTuple ||
            throw(ArgumentError("scenario :$nm must map to a NamedTuple of parameter overrides"))
        push!(sc_pairs, nm => val)
    end
    nS = length(sc_pairs)
    w = if weights === nothing
        fill(1.0 / nS, nS)
    else
        length(weights) == nS ||
            throw(DimensionMismatch("weights length $(length(weights)) != number of scenarios $nS"))
        wf = Float64.(weights)
        (all(isfinite, wf) && minimum(wf) >= 0.0 && sum(wf) > 0.0) ||
            throw(
            TransmissionDomainError(
                "scenario weights must be finite, nonnegative, and sum to > 0";
                parameter = :weights
            )
        )
        wf ./ sum(wf)
    end
    t0, t1, dt_f = _validate_tspan_dt(tspan, dt)
    costs = Dict{Symbol, Float64}()
    if action_costs !== nothing
        cost_pairs = action_costs isa AbstractDict ?
            Pair{Symbol, Any}[Symbol(k) => v for (k, v) in pairs(action_costs)] :
            _normalise_named_list(action_costs, "action_costs")
        for (nm, c) in cost_pairs
            cf = Float64(c)
            isfinite(cf) ||
                throw(
                TransmissionDomainError(
                    "action cost for :$nm must be finite";
                    parameter = :action_costs
                )
            )
            costs[nm] = cf
        end
    end
    return DiseaseManagementProblem{M, U}(
        model, act_pairs, sc_pairs, w, (t0, t1), dt_f,
        costs, utility
    )
end

# --- MultiHostEnvModel adapter verbs ---

function with_parameters(model::MultiHostEnvModel, θ::NamedTuple)
    isempty(θ) && return model
    return MultiHostEnvModel(;
        beta = get(θ, :beta, model.beta),
        gamma = get(θ, :gamma, model.gamma),
        species_names = model.species_names,
        compartment_type = model.compartment_type,
        transmission_mode = get(
            θ, :transmission_mode,
            model.transmission_mode
        ),
        sigma = get(θ, :sigma, model.sigma),
        omega = get(θ, :omega, model.omega),
        mu = get(θ, :mu, model.mu),
        recruitment = get(θ, :recruitment, model.recruitment),
        alpha = get(θ, :alpha, model.alpha),
        vaccination_rate = get(
            θ, :vaccination_rate,
            model.vaccination_rate
        ),
        culling_rate = get(θ, :culling_rate, model.culling_rate),
        selective_culling_rate = get(
            θ, :selective_culling_rate,
            model.selective_culling_rate
        ),
        treatment_rate = get(θ, :treatment_rate, model.treatment_rate),
        shedding = get(θ, :shedding, model.shedding),
        env_transmission = get(
            θ, :env_transmission,
            model.env_transmission
        ),
        env_decay = get(θ, :env_decay, model.env_decay),
        biosecurity_reduction = get(
            θ, :biosecurity_reduction,
            model.biosecurity_reduction
        ),
        has_environment = model.has_environment,
        initial_state = get(θ, :initial_state, model.initial_state),
        beta_fn = get(θ, :beta_fn, model.beta_fn),
        env_decay_fn = get(θ, :env_decay_fn, model.env_decay_fn),
        host_demography = get(θ, :host_demography, model.host_demography),
        intrinsic_growth = get(θ, :intrinsic_growth, model.intrinsic_growth),
        carrying_capacity = get(θ, :carrying_capacity, model.carrying_capacity),
        allee_threshold = get(θ, :allee_threshold, model.allee_threshold),
        allee_a = get(θ, :allee_a, model.allee_a),
        allee_h = get(θ, :allee_h, model.allee_h)
    )
end

function apply_action(model::MultiHostEnvModel, action::VaccinationAction)
    mask = _resolve_species_mask(action.species, model.species_names)
    v = copy(model.vaccination_rate)
    eff_r = action.rate * action.efficacy
    for i in eachindex(v)
        mask[i] && (v[i] = eff_r)
    end
    return with_parameters(model, (; vaccination_rate = v))
end

function apply_action(model::MultiHostEnvModel, action::CullingAction)
    mask = _resolve_species_mask(action.species, model.species_names)
    if action.selective
        sc = copy(model.selective_culling_rate)
        nc = copy(model.culling_rate)
        for i in eachindex(sc)
            if mask[i]
                sc[i] = action.rate
                if action.bycatch_rate > 0.0
                    nc[i] = action.bycatch_rate
                end
            end
        end
        return with_parameters(model, (; selective_culling_rate = sc, culling_rate = nc))
    end
    nc = copy(model.culling_rate)
    for i in eachindex(nc)
        mask[i] && (nc[i] = action.rate)
    end
    return with_parameters(model, (; culling_rate = nc))
end

function apply_action(model::MultiHostEnvModel, action::BiosecurityAction)
    return with_parameters(model, (; biosecurity_reduction = action.reduction))
end

function apply_action(model::MultiHostEnvModel, action::TreatmentAction)
    mask = _resolve_species_mask(action.species, model.species_names)
    tr = copy(model.treatment_rate)
    for i in eachindex(tr)
        mask[i] && (tr[i] = action.rate)
    end
    return with_parameters(model, (; treatment_rate = tr))
end

function apply_action(model::MultiHostEnvModel, action::CompositeDiseaseAction)
    cur = model
    for sub in action.actions
        cur = apply_action(cur, sub)
    end
    return cur
end

apply_action(model::MultiHostEnvModel, action::NamedTuple) = with_parameters(model, action)

function simulate(
        model::MultiHostEnvModel; rng::AbstractRNG = Xoshiro(1),
        tspan::Tuple{Real, Real} = (0.0, 100.0), dt::Real = 0.05
    )
    _ = rng
    return simulate_multihost(model; tspan, dt)
end

function outcome(sim::MultiHostSimulation)
    final_N = sum(view(sim.total_population, size(sim.total_population, 1), :))
    final_I = sum(view(sim.I, size(sim.I, 1), :))
    tot_I_series = vec(sum(sim.I; dims = 2))
    peak_I = maximum(tot_I_series)
    final_prev = final_N > 0.0 ? (final_I / final_N) : 0.0
    r0 = multihost_ngm(sim.model).r0
    final_W = sim.W === nothing ? 0.0 : sim.W[end]
    return (;
        final_host_density = final_N, final_infected = final_I, peak_infected = peak_I,
        final_prevalence = final_prev, final_environment = final_W, r0,
    )
end

function parameter_draws(model::MultiHostEnvModel)
    return (;
        max_beta = [maximum(model.beta)], mean_gamma = [mean(model.gamma)],
        env_decay = [model.env_decay],
        biosecurity_reduction = [model.biosecurity_reduction],
    )
end

draw_weights(::MultiHostEnvModel) = Float64[1.0]

function _resolve_multihost_species_idx(sim::MultiHostSimulation, species::Integer)
    m = length(sim.model.species_names)
    idx = Int(species)
    (1 <= idx <= m) || throw(BoundsError(sim.model.species_names, idx))
    return idx
end

function _resolve_multihost_species_idx(sim::MultiHostSimulation, species::Symbol)
    idx = findfirst(==(species), sim.model.species_names)
    idx === nothing &&
        throw(ArgumentError("species :$species not found in $(sim.model.species_names)"))
    return idx
end

function _multihost_compartment_matrix(sim::MultiHostSimulation, compartment::Symbol)
    if compartment === :I
        return sim.I
    elseif compartment === :S
        return sim.S
    elseif compartment === :R
        return sim.R
    elseif compartment === :E
        sim.E === nothing &&
            throw(ArgumentError("compartment :E is only available for :SEIR MultiHostSimulation"))
        return sim.E
    elseif compartment === :total || compartment === :N
        return sim.total_population
    end
    return throw(ArgumentError("compartment must be :I, :S, :E, :R, :total, or :N, got :$compartment"))
end

function species_trajectory(
        sim::MultiHostSimulation, species::Union{Integer, Symbol};
        compartment::Symbol = :I
    )
    if species === :W
        sim.W === nothing &&
            throw(ArgumentError("environmental reservoir :W is not enabled in this MultiHostSimulation"))
        return copy(sim.W)
    end
    idx = _resolve_multihost_species_idx(sim, species)
    mat = _multihost_compartment_matrix(sim, compartment)
    return copy(mat[:, idx])
end

function final_abundance(
        sim::MultiHostSimulation, species::Union{Integer, Symbol};
        compartment::Symbol = :I
    )
    if species === :W
        sim.W === nothing &&
            throw(ArgumentError("environmental reservoir :W is not enabled in this MultiHostSimulation"))
        return sim.W[end]
    end
    idx = _resolve_multihost_species_idx(sim, species)
    mat = _multihost_compartment_matrix(sim, compartment)
    return mat[end, idx]
end

function final_abundance(sim::MultiHostSimulation; compartment::Symbol = :I)
    mat = _multihost_compartment_matrix(sim, compartment)
    nms = sim.model.species_names
    out = Dict{Symbol, Float64}()
    sizehint!(out, length(nms))
    for i in eachindex(nms)
        out[nms[i]] = mat[end, i]
    end
    return out
end

# --- SymbiontHostModel adapter verbs & trajectory accessors ---

function with_parameters(model::SymbiontHostModel, θ::NamedTuple)
    isempty(θ) && return model
    return SymbiontHostModel(;
        beta = get(θ, :beta, model.beta),
        gamma = get(θ, :gamma, model.gamma),
        dosing_rate = get(θ, :dosing_rate, model.dosing_rate),
        beta_p = get(θ, :beta_p, model.beta_p),
        delta_p = get(θ, :delta_p, model.delta_p),
        efficacy = get(θ, :efficacy, model.efficacy),
        transmission_mode = get(
            θ, :transmission_mode,
            model.transmission_mode
        ),
        mu = get(θ, :mu, model.mu),
        recruitment = get(θ, :recruitment, model.recruitment),
        alpha = get(θ, :alpha, model.alpha),
        shedding = get(θ, :shedding, model.shedding),
        env_transmission = get(
            θ, :env_transmission,
            model.env_transmission
        ),
        env_decay = get(θ, :env_decay, model.env_decay),
        has_environment = model.has_environment,
        pathogen_tpc = get(θ, :pathogen_tpc, model.pathogen_tpc),
        probiotic_tpc = get(θ, :probiotic_tpc, model.probiotic_tpc),
        temperature = get(θ, :temperature, model.temperature),
        initial_state = get(θ, :initial_state, model.initial_state)
    )
end

function apply_action(model::SymbiontHostModel, action::TreatmentAction)
    return with_parameters(model, (; gamma = model.gamma + action.rate))
end

function apply_action(model::SymbiontHostModel, action::BiosecurityAction)
    return with_parameters(model, (; shedding = model.shedding * (1.0 - action.reduction)))
end

function apply_action(model::SymbiontHostModel, action::CompositeDiseaseAction)
    cur = model
    for sub in action.actions
        cur = apply_action(cur, sub)
    end
    return cur
end

apply_action(model::SymbiontHostModel, action::NamedTuple) = with_parameters(model, action)

function simulate(
        model::SymbiontHostModel; rng::AbstractRNG = Xoshiro(1),
        tspan::Tuple{Real, Real} = (0.0, 100.0), dt::Real = 0.05
    )
    _ = rng
    return simulate_symbiont_host(model; tspan, dt)
end

function outcome(sim::SymbiontHostSimulation)
    final_N = sim.total_population[end]
    final_I = sim.I[end]
    final_P = sim.P[end]
    final_prev = final_N > 0.0 ? (final_I / final_N) : 0.0
    final_E = sim.E === nothing ? 0.0 : sim.E[end]
    r0 = symbiont_invasion_r0(sim.model).r0
    return (;
        final_host_density = final_N, final_colonised = final_P,
        final_symbiont_fraction = sim.symbiont_fraction[end],
        final_infected = final_I, peak_infected = maximum(sim.I),
        final_prevalence = final_prev, final_environment = final_E, r0,
    )
end

function parameter_draws(model::SymbiontHostModel)
    return (;
        beta = [model.beta], gamma = [model.gamma], dosing_rate = [model.dosing_rate],
        efficacy = [model.efficacy], temperature = [model.temperature],
    )
end

draw_weights(::SymbiontHostModel) = Float64[1.0]

function species_trajectory(sim::SymbiontHostSimulation, comp::Symbol)
    if comp === :S
        return copy(sim.S)
    elseif comp === :P
        return copy(sim.P)
    elseif comp === :I
        return copy(sim.I)
    elseif comp === :E
        sim.E === nothing &&
            throw(ArgumentError("environmental pool :E is not enabled in this SymbiontHostSimulation"))
        return copy(sim.E)
    elseif comp === :total || comp === :N || comp === :host
        return copy(sim.total_population)
    end
    return throw(ArgumentError("unknown SymbiontHostSimulation compartment :$comp; expected :S, :P, :I, :E, :total, :N, or :host"))
end

function species_trajectory(sim::SymbiontHostSimulation, idx::Integer)
    dim = size(sim.states, 2)
    i = Int(idx)
    (1 <= i <= dim) || throw(BoundsError(1:dim, i))
    return copy(sim.states[:, i])
end

function final_abundance(sim::SymbiontHostSimulation, comp::Symbol)
    if comp === :S
        return sim.S[end]
    elseif comp === :P
        return sim.P[end]
    elseif comp === :I
        return sim.I[end]
    elseif comp === :E
        sim.E === nothing &&
            throw(ArgumentError("environmental pool :E is not enabled in this SymbiontHostSimulation"))
        return sim.E[end]
    elseif comp === :total || comp === :N || comp === :host
        return sim.total_population[end]
    end
    return throw(ArgumentError("unknown SymbiontHostSimulation compartment :$comp; expected :S, :P, :I, :E, :total, :N, or :host"))
end

function final_abundance(sim::SymbiontHostSimulation, idx::Integer)
    dim = size(sim.states, 2)
    i = Int(idx)
    (1 <= i <= dim) || throw(BoundsError(1:dim, i))
    return sim.states[end, i]
end

function final_abundance(sim::SymbiontHostSimulation)
    out = Dict{Symbol, Float64}(:S => sim.S[end], :P => sim.P[end], :I => sim.I[end])
    if sim.E !== nothing
        out[:E] = sim.E[end]
    end
    return out
end

# --- CWDPrionModel adapter verbs ---

function with_parameters(model::CWDPrionModel, θ::NamedTuple)
    isempty(θ) && return model
    u0 = get(θ, :initial_state, model.initial_state)
    return CWDPrionModel(;
        a = get(θ, :a, model.a),
        K = get(θ, :K, model.K),
        mu = get(θ, :mu, model.mu),
        alpha = get(θ, :alpha, model.alpha),
        beta_direct = get(θ, :beta_direct, model.beta_direct),
        gamma_env = get(θ, :gamma_env, model.gamma_env),
        transmission_mode = get(
            θ, :transmission_mode,
            model.transmission_mode
        ),
        epsilon_live = get(θ, :epsilon_live, model.epsilon_live),
        epsilon_carcass = get(θ, :epsilon_carcass, model.epsilon_carcass),
        tau_E = get(θ, :tau_E, model.tau_E),
        env_half_saturation = get(
            θ, :env_half_saturation,
            model.env_half_saturation
        ),
        harvest_susceptible = get(
            θ, :harvest_susceptible,
            model.harvest_susceptible
        ),
        harvest_infected = get(θ, :harvest_infected, model.harvest_infected),
        vaccination_rate = get(θ, :vaccination_rate, model.vaccination_rate),
        carcass_removal = get(θ, :carcass_removal, model.carcass_removal),
        recruitment_mode = get(θ, :recruitment_mode, model.recruitment_mode),
        recruitment = get(θ, :recruitment, model.recruitment),
        S0 = get(θ, :S0, u0[1]),
        I0 = get(θ, :I0, u0[2]),
        V0 = get(θ, :V0, u0[3]),
        E0 = get(θ, :E0, u0[4])
    )
end

function apply_action(model::CWDPrionModel, action::VaccinationAction)
    return with_parameters(model, (; vaccination_rate = action.rate * action.efficacy))
end

function apply_action(model::CWDPrionModel, action::CullingAction)
    if action.selective
        return with_parameters(
            model,
            (;
                harvest_infected = action.rate,
                harvest_susceptible = action.bycatch_rate,
            )
        )
    end
    return with_parameters(
        model,
        (;
            harvest_susceptible = action.rate,
            harvest_infected = action.rate,
        )
    )
end

function apply_action(model::CWDPrionModel, action::BiosecurityAction)
    return with_parameters(model, (; carcass_removal = action.reduction))
end

function apply_action(model::CWDPrionModel, action::CompositeDiseaseAction)
    cur = model
    for sub in action.actions
        cur = apply_action(cur, sub)
    end
    return cur
end

apply_action(model::CWDPrionModel, action::NamedTuple) = with_parameters(model, action)

function simulate(
        model::CWDPrionModel; rng::AbstractRNG = Xoshiro(1),
        tspan::Tuple{Real, Real} = (0.0, 50.0), dt::Real = 0.02
    )
    _ = rng
    return simulate_cwd(model; tspan, dt)
end

function outcome(sim::CWDSimulation)
    r0 = cwd_ngm(sim.model).r0
    return (;
        final_host_density = sim.N[end], final_healthy = sim.S[end] + sim.V[end],
        final_infected = sim.I[end], peak_infected = maximum(sim.I),
        final_prevalence = sim.prevalence[end], peak_prevalence = maximum(sim.prevalence),
        final_prion_load = sim.E[end], r0,
    )
end

function parameter_draws(model::CWDPrionModel)
    return (;
        beta_direct = [model.beta_direct], gamma_env = [model.gamma_env],
        tau_E = [model.tau_E], carcass_removal = [model.carcass_removal],
    )
end

draw_weights(::CWDPrionModel) = Float64[1.0]

# --- AndersonMayMacroparasiteModel adapter verbs ---

function with_parameters(model::AndersonMayMacroparasiteModel, θ::NamedTuple)
    isempty(θ) && return model
    return AndersonMayMacroparasiteModel(;
        a = get(θ, :a, model.a),
        b = get(θ, :b, model.b),
        alpha = get(θ, :alpha, model.alpha),
        delta = get(θ, :delta, model.delta),
        lambda = get(θ, :lambda, model.lambda),
        mu = get(θ, :mu, model.mu),
        gamma = get(θ, :gamma, model.gamma),
        beta = get(θ, :beta, model.beta),
        k = get(θ, :k, model.k),
        carrying_capacity = get(
            θ, :carrying_capacity,
            model.carrying_capacity
        ),
        include_larvae = model.include_larvae,
        H0 = get(θ, :H0, model.initial_state[1]),
        M0 = get(θ, :M0, model.initial_state[2]),
        L0 = model.include_larvae ?
            get(θ, :L0, model.initial_state[3]) : nothing
    )
end

function apply_action(model::AndersonMayMacroparasiteModel, action::TreatmentAction)
    return with_parameters(model, (; mu = model.mu + action.rate))
end

function apply_action(model::AndersonMayMacroparasiteModel, action::BiosecurityAction)
    return with_parameters(model, (; beta = model.beta * (1.0 - action.reduction)))
end

function apply_action(model::AndersonMayMacroparasiteModel, action::CompositeDiseaseAction)
    cur = model
    for sub in action.actions
        cur = apply_action(cur, sub)
    end
    return cur
end

function apply_action(model::AndersonMayMacroparasiteModel, action::NamedTuple)
    return with_parameters(model, action)
end

function simulate(
        model::AndersonMayMacroparasiteModel; rng::AbstractRNG = Xoshiro(1),
        tspan::Tuple{Real, Real} = (0.0, 50.0), dt::Real = 0.01
    )
    _ = rng
    return simulate_macroparasite(model; tspan, dt)
end

function outcome(sim::MacroparasiteSimulation)
    return (;
        final_host_density = sim.H[end], min_host_density = minimum(sim.H),
        final_mean_burden = sim.M[end], peak_mean_burden = maximum(sim.M),
        final_prevalence = sim.prevalence[end], r0 = macroparasite_r0(sim.model),
    )
end

function parameter_draws(model::AndersonMayMacroparasiteModel)
    return (;
        alpha = [model.alpha], delta = [model.delta], k = [model.k],
        lambda = [model.lambda],
    )
end

draw_weights(::AndersonMayMacroparasiteModel) = Float64[1.0]

# --- RossMacdonaldModel adapter verbs ---

function with_parameters(model::RossMacdonaldModel, θ::NamedTuple)
    isempty(θ) && return model
    m = length(model.host_names)
    has_eip = isfinite(model.nu_v)
    return RossMacdonaldModel(;
        a = get(θ, :a, model.a),
        b = get(θ, :b, model.b),
        c = get(θ, :c, model.c),
        r = get(θ, :r, model.r),
        mu_v = get(θ, :mu_v, model.mu_v),
        nu_v = get(θ, :nu_v, model.nu_v),
        M = get(θ, :M, model.M),
        H = get(θ, :H, model.H),
        blood_meal_preference = get(
            θ, :blood_meal_preference,
            model.blood_meal_preference
        ),
        host_names = model.host_names,
        x0 = get(θ, :x0, model.initial_state[1:m]),
        e_v0 = has_eip ? get(θ, :e_v0, model.initial_state[m + 1]) :
            0.0,
        z0 = get(
            θ, :z0,
            has_eip ? model.initial_state[m + 2] :
                model.initial_state[m + 1]
        )
    )
end

function apply_action(model::RossMacdonaldModel, action::BiosecurityAction)
    # Vector habitat / abundance control reducing M by fraction reduction
    new_M = max(1.0e-9, model.M * (1.0 - action.reduction))
    return with_parameters(model, (; M = new_M))
end

function apply_action(model::RossMacdonaldModel, action::TreatmentAction)
    return with_parameters(model, (; r = model.r .+ action.rate))
end

function apply_action(model::RossMacdonaldModel, action::CompositeDiseaseAction)
    cur = model
    for sub in action.actions
        cur = apply_action(cur, sub)
    end
    return cur
end

apply_action(model::RossMacdonaldModel, action::NamedTuple) = with_parameters(model, action)

function simulate(
        model::RossMacdonaldModel; rng::AbstractRNG = Xoshiro(1),
        tspan::Tuple{Real, Real} = (0.0, 200.0), dt::Real = 0.05
    )
    _ = rng
    return simulate_ross_macdonald(model; tspan, dt)
end

function outcome(sim::RossMacdonaldSimulation)
    final_host_prev = mean(view(sim.host_prevalence, size(sim.host_prevalence, 1), :))
    peak_host_prev = maximum(sim.host_prevalence)
    r0 = ross_macdonald_r0(sim.model).r0_ngm
    return (;
        final_host_prevalence = final_host_prev, peak_host_prevalence = peak_host_prev,
        final_vector_prevalence = sim.vector_infectious[end],
        final_host_density = sum(sim.model.H) * (1.0 - final_host_prev), r0,
    )
end

function parameter_draws(model::RossMacdonaldModel)
    return (; a = [model.a], mu_v = [model.mu_v], M = [model.M])
end

draw_weights(::RossMacdonaldModel) = Float64[1.0]

# --- NetworkEpidemicModel adapter verbs ---

function with_parameters(model::NetworkEpidemicModel, θ::NamedTuple)
    isempty(θ) && return model
    return NetworkEpidemicModel(
        model.graph;
        weights = get(θ, :weights, model.weights),
        model_type = model.model_type,
        beta = get(θ, :beta, model.beta),
        gamma = get(θ, :gamma, model.gamma),
        initial_infected = get(
            θ, :initial_infected,
            model.initial_infected
        ),
        initial_prob = get(θ, :initial_prob, model.initial_prob)
    )
end

function apply_action(model::NetworkEpidemicModel, action::BiosecurityAction)
    return with_parameters(model, (; beta = model.beta * (1.0 - action.reduction)))
end

function apply_action(model::NetworkEpidemicModel, action::TreatmentAction)
    return with_parameters(model, (; gamma = model.gamma + action.rate))
end

function apply_action(model::NetworkEpidemicModel, action::CompositeDiseaseAction)
    cur = model
    for sub in action.actions
        cur = apply_action(cur, sub)
    end
    return cur
end

function apply_action(model::NetworkEpidemicModel, action::NamedTuple)
    return with_parameters(model, action)
end

function simulate(
        model::NetworkEpidemicModel; rng::AbstractRNG = Xoshiro(1),
        tspan::Tuple{Real, Real} = (0.0, 50.0), dt::Real = 0.02
    )
    _ = dt
    return simulate_network_ssa(model; tmax = Float64(tspan[2]), rng)
end

function outcome(sim::NetworkSSASimulation)
    n = nv(sim.model.graph)
    return (;
        final_size = Float64(sim.final_size),
        attack_rate = sim.final_size / n,
        peak_infected = Float64(sim.peak_infected),
        final_host_density = Float64(n - sim.final_size),
        r0 = network_epidemic_threshold(sim.model).r0_spectral,
    )
end

function outcome(sim::NetworkODESimulation)
    n = nv(sim.model.graph)
    final_S = sum(view(sim.S, size(sim.S, 1), :))
    return (;
        final_host_density = final_S,
        expected_final_infected = sim.expected_infected[end],
        expected_final_recovered = sim.expected_recovered[end],
        peak_expected_infected = maximum(sim.expected_infected),
        r0 = network_epidemic_threshold(sim.model).r0_spectral,
    )
end

function parameter_draws(model::NetworkEpidemicModel)
    return (; beta = [model.beta], gamma = [model.gamma])
end

draw_weights(::NetworkEpidemicModel) = Float64[1.0]

# --- DiseaseManagementProblem adapter verbs ---

function with_parameters(prob::DiseaseManagementProblem, θ::NamedTuple)
    return DiseaseManagementProblem(
        with_parameters(prob.model, θ), prob.actions,
        prob.scenarios; weights = prob.weights, tspan = prob.tspan,
        dt = prob.dt, action_costs = prob.action_costs,
        utility = prob.utility
    )
end

apply_action(prob::DiseaseManagementProblem, ::NoIntervention) = prob

function apply_action(prob::DiseaseManagementProblem, action::AbstractEcologicalAction)
    return DiseaseManagementProblem(
        apply_action(prob.model, action), prob.actions,
        prob.scenarios; weights = prob.weights, tspan = prob.tspan,
        dt = prob.dt, action_costs = prob.action_costs,
        utility = prob.utility
    )
end

function apply_action(prob::DiseaseManagementProblem, action::NamedTuple)
    return DiseaseManagementProblem(
        apply_action(prob.model, action), prob.actions,
        prob.scenarios; weights = prob.weights, tspan = prob.tspan,
        dt = prob.dt, action_costs = prob.action_costs,
        utility = prob.utility
    )
end

function apply_action(prob::DiseaseManagementProblem, action_name::Symbol)
    idx = findfirst(p -> first(p) === action_name, prob.actions)
    idx === nothing &&
        throw(ArgumentError("action :$action_name not found in problem actions $(first.(prob.actions))"))
    return apply_action(prob, last(prob.actions[idx]))
end

function simulate(prob::DiseaseManagementProblem; rng::AbstractRNG = Xoshiro(1))
    return simulate(prob.model; rng, tspan = prob.tspan, dt = prob.dt)
end

outcome(::DiseaseManagementProblem, sim) = outcome(sim)

function parameter_draws(prob::DiseaseManagementProblem)
    all_keys = Symbol[]
    for (_, θ) in prob.scenarios
        for k in keys(θ)
            k in all_keys || push!(all_keys, k)
        end
    end
    isempty(all_keys) && return (; scenario = Symbol[first(p) for p in prob.scenarios])
    cols = Any[]
    for k in all_keys
        vals = [haskey(θ, k) ? getproperty(θ, k) : missing for (_, θ) in prob.scenarios]
        push!(cols, vals)
    end
    return NamedTuple{Tuple(all_keys)}(Tuple(cols))
end

draw_weights(prob::DiseaseManagementProblem) = copy(prob.weights)

# ------------------------------------------------------------------------------
# 4. Weak-Dependency Extension Stubs (Zero Precompilation Method Overwrites)
# ------------------------------------------------------------------------------

"""
    epidemic_ode_problem(model; tspan = nothing, u0 = nothing)

Convert a wildlife disease model ([`MultiHostEnvModel`](@ref),
[`AndersonMayMacroparasiteModel`](@ref), [`RossMacdonaldModel`](@ref),
[`CWDPrionModel`](@ref), [`CoinfectionModel`](@ref), or [`NetworkEpidemicModel`](@ref))
into a `SciMLBase.ODEProblem` ready for `OrdinaryDiffEq.jl` or `DynamicalResilience.jl`.

Implemented by `WildlifeEpidemiologySciMLBaseExt` when `SciMLBase` is loaded; throws
[`MissingEpidemiologyExtensionError`](@ref) otherwise.
"""
function epidemic_ode_problem(
        model::Union{
            MultiHostEnvModel, AndersonMayMacroparasiteModel,
            RossMacdonaldModel, CWDPrionModel,
            CoinfectionModel, NetworkEpidemicModel,
        };
        tspan::Union{Nothing, Tuple{Real, Real}} = nothing,
        u0::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    ext = Base.get_extension(WildlifeEpidemiology, :WildlifeEpidemiologySciMLBaseExt)
    ext === nothing &&
        throw(MissingEpidemiologyExtensionError(:epidemic_ode_problem, :SciMLBase))
    return ext._epidemic_ode_problem(model; tspan, u0)
end

"""
    disease_decision_problem(prob::DiseaseManagementProblem;
                             utility = nothing, belief = nothing, baseline = nothing)
    disease_decision_problem(model, actions, scenarios;
                             utility = :final_host_density, tspan = (0.0, 50.0), dt = 0.05,
                             weights = nothing, action_costs = nothing,
                             belief = nothing, baseline = nothing)

Evaluate candidate disease-management interventions across uncertain epidemiological
scenarios and construct a `DecisionAnalysis.DecisionProblem` for decision rules
(`MaxExpectedUtility`, `Maximin`, `MinimaxRegret`, `EAdmissible`) and Value of Information
(`evpi`, `evsi`).

Implemented by `WildlifeEpidemiologyDecisionAnalysisExt` when `DecisionAnalysis` is loaded;
throws [`MissingEpidemiologyExtensionError`](@ref) otherwise.
"""
function disease_decision_problem(
        prob::DiseaseManagementProblem;
        utility = nothing,
        belief = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing
    )
    ext = Base.get_extension(WildlifeEpidemiology, :WildlifeEpidemiologyDecisionAnalysisExt)
    ext === nothing &&
        throw(
        MissingEpidemiologyExtensionError(
            :disease_decision_problem,
            :DecisionAnalysis
        )
    )
    return ext._disease_decision_problem(prob; utility, belief, baseline)
end

function disease_decision_problem(
        model, actions, scenarios;
        utility = :final_host_density,
        tspan::Tuple{Real, Real} = (0.0, 50.0),
        dt::Real = 0.05,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        action_costs = nothing,
        belief = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing
    )
    prob = DiseaseManagementProblem(
        model, actions, scenarios; weights, tspan, dt,
        action_costs, utility
    )
    return disease_decision_problem(prob; belief, baseline)
end

"""
    sentinel_surveillance_channel(prevalences; n_sampled, sensitivity = 1.0,
                                  specificity = 1.0, state_names = nothing,
                                  obs_mode = :any_positive,
                                  state_name = :outbreak_state,
                                  obs_name = :surveillance_result)

Construct an `EcologicalMonitoring.ObservationChannel` mapping discrete outbreak prevalence
states (`prevalences`, either a `NamedTuple`/`Vector{Pair}` of `state => prevalence` or a
vector of prevalences paired with `state_names`) to imperfect sentinel diagnostic test
outcomes (`n_sampled` hosts tested with diagnostic `sensitivity` and `specificity`).

- `obs_mode = :any_positive` (default): binary early-detection / freedom-from-disease
  alphabet `[:none_detected, :detected]` with `P(:none_detected | θ) = (1 - p_pos(θ))^n`.
- `obs_mode = :counts`: full binomial test-positive count alphabet `[:pos_0, ..., :pos_n]`.

Preserves exact `Rational` likelihood matrices when `prevalences`, `sensitivity`, and
`specificity` are exact `Rational` / `Integer` values. Compatible directly with
`EcologicalMonitoring.posterior_belief`, `shannon_mutual_information`, and
`DecisionAnalysis.Experiment` / `evsi`.

Implemented by `WildlifeEpidemiologyEcologicalMonitoringExt` when `EcologicalMonitoring` is
loaded; throws [`MissingEpidemiologyExtensionError`](@ref) otherwise.
"""
function sentinel_surveillance_channel(
        prevalences;
        n_sampled::Integer,
        sensitivity::Real = 1.0,
        specificity::Real = 1.0,
        state_names::Union{Nothing, AbstractVector} = nothing,
        obs_mode::Symbol = :any_positive,
        state_name::Symbol = :outbreak_state,
        obs_name::Symbol = :surveillance_result
    )
    ext = Base.get_extension(
        WildlifeEpidemiology,
        :WildlifeEpidemiologyEcologicalMonitoringExt
    )
    ext === nothing &&
        throw(
        MissingEpidemiologyExtensionError(
            :sentinel_surveillance_channel,
            :EcologicalMonitoring
        )
    )
    return ext._sentinel_surveillance_channel(
        prevalences; n_sampled, sensitivity,
        specificity, state_names, obs_mode,
        state_name, obs_name
    )
end

# ------------------------------------------------------------------------------
# 5. Tables.jl Row Interfaces
# ------------------------------------------------------------------------------

Tables.istable(::Type{ThermalR0Curve}) = true
Tables.rowaccess(::Type{ThermalR0Curve}) = true
function Tables.rows(c::ThermalR0Curve)
    return [
        (; temperature = c.temperatures[k], r0 = c.r0[k], relative_r0 = c.relative_r0[k])
            for k in eachindex(c.temperatures)
    ]
end

Tables.istable(::Type{MultiHostSimulation}) = true
Tables.rowaccess(::Type{MultiHostSimulation}) = true
function Tables.rows(sim::MultiHostSimulation)
    W = sim.W
    if W === nothing
        return [
            (;
                time = sim.times[k],
                total_S = sum(view(sim.S, k, :)),
                total_I = sum(view(sim.I, k, :)),
                total_R = sum(view(sim.R, k, :)),
                total_N = sum(view(sim.total_population, k, :)),
                W = 0.0,
            ) for k in eachindex(sim.times)
        ]
    end
    return [
        (;
            time = sim.times[k],
            total_S = sum(view(sim.S, k, :)),
            total_I = sum(view(sim.I, k, :)),
            total_R = sum(view(sim.R, k, :)),
            total_N = sum(view(sim.total_population, k, :)),
            W = W[k],
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{SymbiontHostSimulation}) = true
Tables.rowaccess(::Type{SymbiontHostSimulation}) = true
function Tables.rows(sim::SymbiontHostSimulation)
    E = sim.E
    if E === nothing
        return [
            (;
                time = sim.times[k], S = sim.S[k], P = sim.P[k], I = sim.I[k],
                E = 0.0,
                total_population = sim.total_population[k],
                symbiont_fraction = sim.symbiont_fraction[k],
            ) for k in eachindex(sim.times)
        ]
    end
    return [
        (;
            time = sim.times[k], S = sim.S[k], P = sim.P[k], I = sim.I[k],
            E = E[k],
            total_population = sim.total_population[k],
            symbiont_fraction = sim.symbiont_fraction[k],
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{DilutionSweepResult}) = true
Tables.rowaccess(::Type{DilutionSweepResult}) = true
function Tables.rows(d::DilutionSweepResult)
    return [
        (;
            label = d.labels[k], gradient = d.gradient[k], r0 = d.r0[k],
            focal_type_reproduction = d.focal_type_reproduction[k],
        )
            for k in eachindex(d.gradient)
    ]
end

Tables.istable(::Type{MacroparasiteSimulation}) = true
Tables.rowaccess(::Type{MacroparasiteSimulation}) = true
function Tables.rows(sim::MacroparasiteSimulation)
    return [
        (;
            time = sim.times[k], H = sim.H[k], M = sim.M[k], P = sim.P[k], L = sim.L[k],
            prevalence = sim.prevalence[k],
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{RossMacdonaldSimulation}) = true
Tables.rowaccess(::Type{RossMacdonaldSimulation}) = true
function Tables.rows(sim::RossMacdonaldSimulation)
    return [
        (;
            time = sim.times[k],
            mean_host_prevalence = mean(view(sim.host_prevalence, k, :)),
            vector_infectious = sim.vector_infectious[k],
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{CWDSimulation}) = true
Tables.rowaccess(::Type{CWDSimulation}) = true
function Tables.rows(sim::CWDSimulation)
    return [
        (;
            time = sim.times[k], S = sim.S[k], I = sim.I[k], V = sim.V[k], E = sim.E[k],
            N = sim.N[k], prevalence = sim.prevalence[k],
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{CoinfectionSimulation}) = true
Tables.rowaccess(::Type{CoinfectionSimulation}) = true
function Tables.rows(sim::CoinfectionSimulation)
    return [
        (;
            time = sim.times[k], S = sim.S[k], I1_total = sim.I1_total[k],
            I2_total = sim.I2_total[k], I12 = sim.I12[k],
            total_population = sim.total_population[k],
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{NetworkODESimulation}) = true
Tables.rowaccess(::Type{NetworkODESimulation}) = true
function Tables.rows(sim::NetworkODESimulation)
    return [
        (;
            time = sim.times[k], expected_infected = sim.expected_infected[k],
            expected_recovered = sim.expected_recovered[k],
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{NetworkSSASimulation}) = true
Tables.rowaccess(::Type{NetworkSSASimulation}) = true
function Tables.rows(sim::NetworkSSASimulation)
    return [
        (; time = sim.times[k], S = sim.S_count[k], I = sim.I_count[k], R = sim.R_count[k])
            for k in eachindex(sim.times)
    ]
end

# ------------------------------------------------------------------------------
# 6. Clean Base.show Displays
# ------------------------------------------------------------------------------

_fmt_epi(x::AbstractFloat) = isfinite(x) ? string(round(x; sigdigits = 5)) : string(x)
_fmt_epi(x::Integer) = string(x)
_fmt_epi(x::Symbol) = String(x)
_fmt_epi(x) = string(x)

function Base.show(io::IO, tpc::BriereTPC)
    return print(
        io, "BriereTPC(c=", _fmt_epi(tpc.c), ", Tmin=", _fmt_epi(tpc.Tmin),
        ", Tmax=", _fmt_epi(tpc.Tmax), ", m=", _fmt_epi(tpc.m), ")"
    )
end

function Base.show(io::IO, tpc::QuadraticTPC)
    return print(
        io, "QuadraticTPC(c=", _fmt_epi(tpc.c), ", Tmin=", _fmt_epi(tpc.Tmin),
        ", Tmax=", _fmt_epi(tpc.Tmax), ")"
    )
end

function Base.show(io::IO, tpc::GaussianTPC)
    return print(
        io, "GaussianTPC(rmax=", _fmt_epi(tpc.rmax), ", Topt=",
        _fmt_epi(tpc.Topt), ", width=", _fmt_epi(tpc.width), ")"
    )
end

function Base.show(io::IO, tpc::SharpeSchoolfieldTPC)
    return print(
        io, "SharpeSchoolfieldTPC(r_ref=", _fmt_epi(tpc.r_ref), ", E=",
        _fmt_epi(tpc.E), ", Eh=", _fmt_epi(tpc.Eh), ", Th=", _fmt_epi(tpc.Th),
        ", Tref=", _fmt_epi(tpc.Tref), ")"
    )
end

function Base.show(io::IO, c::ThermalR0Curve)
    return print(
        io, "ThermalR0Curve(Topt=", _fmt_epi(c.Topt), " °C, R0_max=",
        _fmt_epi(c.r0_max), ", persist=[", _fmt_epi(c.Tmin_persistence), ", ",
        _fmt_epi(c.Tmax_persistence), "] °C)"
    )
end

function Base.show(io::IO, ngm::NextGenerationMatrix)
    return print(
        io, "NextGenerationMatrix(", length(ngm.names), "×", length(ngm.names),
        ", R0=", _fmt_epi(ngm.r0), ")"
    )
end

function Base.show(io::IO, tr::TypeReproductionResult)
    return print(
        io, "TypeReproductionResult(targets=", tr.target_names, ", T=",
        _fmt_epi(tr.T_type), ", R0=", _fmt_epi(tr.r0), ", controllable=",
        tr.controllable, ", p_c=", _fmt_epi(tr.critical_control_effort), ")"
    )
end

function Base.show(io::IO, sf::SeasonalFloquetResult)
    return print(
        io, "SeasonalFloquetResult(R0=", _fmt_epi(sf.r0), ", time_avg_R0=",
        _fmt_epi(sf.time_averaged_r0), ", period=", _fmt_epi(sf.period), ")"
    )
end

function Base.show(io::IO, m::MultiHostEnvModel)
    return print(
        io, "MultiHostEnvModel(", length(m.species_names), " species, :",
        m.compartment_type, ", :", m.transmission_mode,
        m.host_demography === :logistic ? ", :logistic" : "",
        ", env=", m.has_environment, ")"
    )
end

function Base.show(io::IO, ::MIME"text/plain", d::ApparentCompetitionDiagnostic)
    println(
        io, "ApparentCompetitionDiagnostic(:", d.reservoir_species, " -> :",
        d.vulnerable_species, ", risk=:", d.risk_classification, ")"
    )
    println(
        io, "  vulnerable density: ", _fmt_epi(d.baseline_vulnerable_density),
        " -> ", _fmt_epi(d.cooccurring_vulnerable_density),
        " (suppression=", round(100.0 * d.indirect_suppression; digits = 1), "%)"
    )
    println(
        io, "  R0 amplification:   ", _fmt_epi(d.baseline_r0),
        " -> ", _fmt_epi(d.community_r0),
        " (ratio=", _fmt_epi(d.reservoir_amplification_ratio), ")"
    )
    return print(
        io, "  apparent_extinction=", d.apparent_extinction,
        ", below_allee=", d.below_allee_threshold,
        ", sign_dual_inversion_risk=", d.sign_dual_inversion_risk
    )
end

function Base.show(io::IO, p::PulseEvent)
    return print(io, "PulseEvent(time=", _fmt_epi(p.time), ")")
end

function Base.show(io::IO, m::SymbiontHostModel)
    return print(
        io, "SymbiontHostModel(:", m.transmission_mode, ", beta=",
        _fmt_epi(m.beta), ", gamma=", _fmt_epi(m.gamma), ", efficacy=",
        _fmt_epi(m.efficacy), ", T=", _fmt_epi(m.temperature), " °C, env=",
        m.has_environment, ")"
    )
end

function Base.show(io::IO, s::SymbiontHostSimulation)
    return print(
        io, "SymbiontHostSimulation(", length(s.times), " steps, t=[",
        _fmt_epi(s.times[1]), ", ", _fmt_epi(s.times[end]), "], final_I=",
        _fmt_epi(s.I[end]), ", final_P_frac=",
        _fmt_epi(s.symbiont_fraction[end]), ")"
    )
end

function Base.show(io::IO, m::AndersonMayMacroparasiteModel)
    return print(
        io, "AndersonMayMacroparasiteModel(k=", _fmt_epi(m.k), ", alpha=",
        _fmt_epi(m.alpha), ", delta=", _fmt_epi(m.delta), ", larvae=",
        m.include_larvae, ")"
    )
end

function Base.show(io::IO, m::RossMacdonaldModel)
    return print(
        io, "RossMacdonaldModel(", length(m.host_names), " hosts, a=",
        _fmt_epi(m.a), ", mu_v=", _fmt_epi(m.mu_v), ", nu_v=", _fmt_epi(m.nu_v),
        ")"
    )
end

function Base.show(io::IO, m::CWDPrionModel)
    return print(
        io, "CWDPrionModel(:", m.transmission_mode, ", tau_E=", _fmt_epi(m.tau_E),
        ", carcass_removal=", _fmt_epi(m.carcass_removal), ")"
    )
end

function Base.show(io::IO, m::CoinfectionModel)
    return print(
        io, "CoinfectionModel(:", m.variant, ", sigma12=", _fmt_epi(m.sigma12),
        ", sigma21=", _fmt_epi(m.sigma21), ", alpha12=", _fmt_epi(m.alpha12), ")"
    )
end

function Base.show(io::IO, m::NetworkEpidemicModel)
    return print(
        io, "NetworkEpidemicModel(:", m.model_type, ", N=", nv(m.graph), ", E=",
        ne(m.graph), ", beta=", _fmt_epi(m.beta), ", gamma=", _fmt_epi(m.gamma),
        ")"
    )
end
