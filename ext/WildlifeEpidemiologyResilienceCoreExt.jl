module WildlifeEpidemiologyResilienceCoreExt

using ForwardDiff: ForwardDiff
using LinearAlgebra: norm
using ResilienceCore: ResilienceCore, ContinuousJacobian, DerivationEvent, ModelLedger
using WildlifeEpidemiology: WildlifeEpidemiology, AndersonMayMacroparasiteModel,
                            CWDPrionModel, CoinfectionModel, MultiHostEnvModel,
                            NextGenerationMatrix, RossMacdonaldModel, coinfection_rhs,
                            cwd_dfe, cwd_ngm, cwd_rhs, macroparasite_r0, macroparasite_rhs,
                            macroparasite_thresholds, multihost_dfe, multihost_ngm,
                            multihost_rhs, ross_macdonald_ngm, ross_macdonald_r0,
                            ross_macdonald_rhs

function _check_epi_equilibrium(res::AbstractVector{Float64}, u::AbstractVector{Float64},
                                tol::Float64, label::AbstractString)
    r_inf = norm(res, Inf)
    scale = max(1.0, norm(u, Inf))
    r_inf <= tol * scale ||
        throw(ArgumentError("$label state u is not an equilibrium (‖f(u)‖∞ = $r_inf > $(tol * scale)); pass check = false to linearise anyway"))
    return nothing
end

function ResilienceCore.linearise(model::MultiHostEnvModel,
                                  u::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  t::Real=0.0,
                                  tol::Real=1e-7,
                                  check::Bool=true,
                                  equilibrium::Union{Nothing,AbstractVector{<:Real}}=nothing)
    u_vec = u === nothing ? multihost_dfe(model) : Float64.(u)
    tf = Float64(t)
    if check
        res = Float64.(multihost_rhs(model, u_vec, tf))
        _check_epi_equilibrium(res, u_vec, Float64(tol), "MultiHostEnvModel")
    end
    J = ForwardDiff.jacobian(x -> multihost_rhs(model, x, tf), u_vec)
    eq = equilibrium === nothing ? u_vec : Float64.(equilibrium)
    return ContinuousJacobian(Matrix{Float64}(J), eq)
end

function ResilienceCore.linearise(model::AndersonMayMacroparasiteModel,
                                  u::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  t::Real=0.0,
                                  tol::Real=1e-7,
                                  check::Bool=true,
                                  equilibrium::Union{Nothing,AbstractVector{<:Real}}=nothing)
    u_vec = if u !== nothing
        Float64.(u)
    else
        th = macroparasite_thresholds(model)
        if th.equilibrium_exists
            model.include_larvae ? Float64[th.H_star, th.M_star, th.L_star] :
            Float64[th.H_star, th.M_star]
        elseif isfinite(model.carrying_capacity)
            model.include_larvae ? Float64[model.carrying_capacity, 0.0, 0.0] :
            Float64[model.carrying_capacity, 0.0]
        else
            throw(ArgumentError("AndersonMayMacroparasiteModel has no finite default equilibrium; pass an explicit state `u`"))
        end
    end
    tf = Float64(t)
    if check
        res = Float64.(macroparasite_rhs(model, u_vec, tf))
        _check_epi_equilibrium(res, u_vec, Float64(tol), "AndersonMayMacroparasiteModel")
    end
    J = ForwardDiff.jacobian(x -> macroparasite_rhs(model, x, tf), u_vec)
    eq = equilibrium === nothing ? u_vec : Float64.(equilibrium)
    return ContinuousJacobian(Matrix{Float64}(J), eq)
end

function ResilienceCore.linearise(model::RossMacdonaldModel,
                                  u::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  t::Real=0.0,
                                  tol::Real=1e-7,
                                  check::Bool=true,
                                  equilibrium::Union{Nothing,AbstractVector{<:Real}}=nothing)
    u_vec = u === nothing ? zeros(Float64, length(model.initial_state)) : Float64.(u)
    tf = Float64(t)
    if check
        res = Float64.(ross_macdonald_rhs(model, u_vec, tf))
        _check_epi_equilibrium(res, u_vec, Float64(tol), "RossMacdonaldModel")
    end
    J = ForwardDiff.jacobian(x -> ross_macdonald_rhs(model, x, tf), u_vec)
    eq = equilibrium === nothing ? u_vec : Float64.(equilibrium)
    return ContinuousJacobian(Matrix{Float64}(J), eq)
end

function ResilienceCore.linearise(model::CWDPrionModel,
                                  u::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  t::Real=0.0,
                                  tol::Real=1e-7,
                                  check::Bool=true,
                                  equilibrium::Union{Nothing,AbstractVector{<:Real}}=nothing)
    u_vec = u === nothing ? cwd_dfe(model) : Float64.(u)
    tf = Float64(t)
    if check
        res = Float64.(cwd_rhs(model, u_vec, tf))
        _check_epi_equilibrium(res, u_vec, Float64(tol), "CWDPrionModel")
    end
    J = ForwardDiff.jacobian(x -> cwd_rhs(model, x, tf), u_vec)
    eq = equilibrium === nothing ? u_vec : Float64.(equilibrium)
    return ContinuousJacobian(Matrix{Float64}(J), eq)
end

function ResilienceCore.linearise(model::CoinfectionModel,
                                  u::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  t::Real=0.0,
                                  tol::Real=1e-7,
                                  check::Bool=true,
                                  equilibrium::Union{Nothing,AbstractVector{<:Real}}=nothing)
    u_vec = if u !== nothing
        Float64.(u)
    else
        st = zeros(Float64, length(model.initial_state))
        st[1] = model.mu > 0.0 ? (model.recruitment / model.mu) : model.N0
        st
    end
    tf = Float64(t)
    if check
        res = Float64.(coinfection_rhs(model, u_vec, tf))
        _check_epi_equilibrium(res, u_vec, Float64(tol), "CoinfectionModel")
    end
    J = ForwardDiff.jacobian(x -> coinfection_rhs(model, x, tf), u_vec)
    eq = equilibrium === nothing ? u_vec : Float64.(equilibrium)
    return ContinuousJacobian(Matrix{Float64}(J), eq)
end

# ------------------------------------------------------------------------------
# Provenance Derivation Events & Ledgers
# ------------------------------------------------------------------------------

function ResilienceCore.derivation_events(ngm::NextGenerationMatrix;
                                          name::Symbol=:next_generation_matrix,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:dimension => length(ngm.names),
                               :r0 => ngm.r0,
                               :max_F => maximum(ngm.F),
                               :elasticity_sum => sum(ngm.elasticity))
    summary_note = isempty(note) ?
                   "Next-Generation Matrix ($(length(ngm.names))×$(length(ngm.names)), R_0 = $(round(ngm.r0; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:F_matrix, :V_matrix],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(ngm::NextGenerationMatrix;
                                          name::Symbol=:next_generation_matrix,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(ngm; name, note)
    meta = Dict{Symbol,Any}(:source => :next_generation_matrix,
                            :dimension => length(ngm.names),
                            :r0 => ngm.r0)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(model::MultiHostEnvModel;
                                          name::Symbol=:multihost_env_model,
                                          note::AbstractString="")
    ngm = multihost_ngm(model)
    dfe = multihost_dfe(model)
    drift = norm(multihost_rhs(model, dfe, 0.0), Inf)
    witness = Dict{Symbol,Any}(:n_species => length(model.species_names),
                               :compartment_type => model.compartment_type,
                               :transmission_mode => model.transmission_mode,
                               :has_environment => model.has_environment,
                               :r0 => ngm.r0,
                               :dfe_residual_inf => drift)
    summary_note = isempty(note) ?
                   "MultiHostEnvModel ($(length(model.species_names)) spp, :$(model.compartment_type), R_0 = $(round(ngm.r0; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:transmission_matrix, :demography],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=drift,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(model::MultiHostEnvModel;
                                          name::Symbol=:multihost_env_model,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(model; name, note)
    meta = Dict{Symbol,Any}(:source => :multihost_env_model,
                            :n_species => length(model.species_names))
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(model::AndersonMayMacroparasiteModel;
                                          name::Symbol=:macroparasite_model,
                                          note::AbstractString="")
    th = macroparasite_thresholds(model)
    witness = Dict{Symbol,Any}(:k => model.k,
                               :clumping_factor => th.clumping_factor,
                               :r0 => th.r0,
                               :can_persist => th.can_persist,
                               :can_regulate => th.can_regulate,
                               :stability_margin => th.stability_margin)
    summary_note = isempty(note) ?
                   "AndersonMayMacroparasiteModel (k = $(round(model.k; digits=3)), R_0 = $(round(th.r0; digits=4)), regulate = $(th.can_regulate))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:host_demography, :parasite_aggregation],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(model::AndersonMayMacroparasiteModel;
                                          name::Symbol=:macroparasite_model,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(model; name, note)
    meta = Dict{Symbol,Any}(:source => :macroparasite_model, :k => model.k)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(model::RossMacdonaldModel;
                                          name::Symbol=:ross_macdonald_model,
                                          note::AbstractString="")
    rm = ross_macdonald_r0(model)
    witness = Dict{Symbol,Any}(:n_hosts => length(model.host_names),
                               :r0_ngm => rm.r0_ngm,
                               :r0_cycle => rm.r0_cycle,
                               :vectorial_capacity => rm.vectorial_capacity,
                               :eip_survival => rm.eip_survival)
    summary_note = isempty(note) ?
                   "RossMacdonaldModel ($(length(model.host_names)) hosts, R_0 = $(round(rm.r0_ngm; digits=4)), V_c = $(round(rm.vectorial_capacity; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:vector_traits, :host_community],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(model::RossMacdonaldModel;
                                          name::Symbol=:ross_macdonald_model,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(model; name, note)
    meta = Dict{Symbol,Any}(:source => :ross_macdonald_model,
                            :n_hosts => length(model.host_names))
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(model::CWDPrionModel;
                                          name::Symbol=:cwd_prion_model,
                                          note::AbstractString="")
    ngm = cwd_ngm(model)
    dfe = cwd_dfe(model)
    drift = norm(cwd_rhs(model, dfe, 0.0), Inf)
    witness = Dict{Symbol,Any}(:transmission_mode => model.transmission_mode,
                               :tau_E => model.tau_E,
                               :carcass_removal => model.carcass_removal,
                               :r0 => ngm.r0,
                               :dfe_residual_inf => drift)
    summary_note = isempty(note) ?
                   "CWDPrionModel (tau_E = $(round(model.tau_E; digits=3)), R_0 = $(round(ngm.r0; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:cervid_demography, :prion_pool],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=drift,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(model::CWDPrionModel;
                                          name::Symbol=:cwd_prion_model,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(model; name, note)
    meta = Dict{Symbol,Any}(:source => :cwd_prion_model, :tau_E => model.tau_E)
    return ModelLedger(name, evs, meta)
end

end # module WildlifeEpidemiologyResilienceCoreExt
