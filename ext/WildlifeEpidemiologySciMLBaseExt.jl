module WildlifeEpidemiologySciMLBaseExt

using SciMLBase: SciMLBase
using WildlifeEpidemiology: WildlifeEpidemiology, AndersonMayMacroparasiteModel,
                            CWDPrionModel, CoinfectionModel, MultiHostEnvModel,
                            NetworkEpidemicModel, RossMacdonaldModel, coinfection_rhs,
                            cwd_rhs, macroparasite_rhs, multihost_rhs, network_ode_rhs,
                            ross_macdonald_rhs

function _multihost_iip!(du, u, p, t)
    du .= multihost_rhs(p, u, t)
    return nothing
end

function _macroparasite_iip!(du, u, p, t)
    du .= macroparasite_rhs(p, u, t)
    return nothing
end

function _ross_macdonald_iip!(du, u, p, t)
    du .= ross_macdonald_rhs(p, u, t)
    return nothing
end

function _cwd_iip!(du, u, p, t)
    du .= cwd_rhs(p, u, t)
    return nothing
end

function _coinfection_iip!(du, u, p, t)
    du .= coinfection_rhs(p, u, t)
    return nothing
end

function _network_iip!(du, u, p, t)
    du .= network_ode_rhs(p, u, t)
    return nothing
end

function _epidemic_ode_problem(model::MultiHostEnvModel;
                               tspan::Union{Nothing,Tuple{Real,Real}}=nothing,
                               u0::Union{Nothing,AbstractVector{<:Real}}=nothing)
    ts = tspan === nothing ? (0.0, 100.0) : (Float64(tspan[1]), Float64(tspan[2]))
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    return SciMLBase.ODEProblem(_multihost_iip!, init, ts, model)
end

function _epidemic_ode_problem(model::AndersonMayMacroparasiteModel;
                               tspan::Union{Nothing,Tuple{Real,Real}}=nothing,
                               u0::Union{Nothing,AbstractVector{<:Real}}=nothing)
    ts = tspan === nothing ? (0.0, 50.0) : (Float64(tspan[1]), Float64(tspan[2]))
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    return SciMLBase.ODEProblem(_macroparasite_iip!, init, ts, model)
end

function _epidemic_ode_problem(model::RossMacdonaldModel;
                               tspan::Union{Nothing,Tuple{Real,Real}}=nothing,
                               u0::Union{Nothing,AbstractVector{<:Real}}=nothing)
    ts = tspan === nothing ? (0.0, 200.0) : (Float64(tspan[1]), Float64(tspan[2]))
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    return SciMLBase.ODEProblem(_ross_macdonald_iip!, init, ts, model)
end

function _epidemic_ode_problem(model::CWDPrionModel;
                               tspan::Union{Nothing,Tuple{Real,Real}}=nothing,
                               u0::Union{Nothing,AbstractVector{<:Real}}=nothing)
    ts = tspan === nothing ? (0.0, 50.0) : (Float64(tspan[1]), Float64(tspan[2]))
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    return SciMLBase.ODEProblem(_cwd_iip!, init, ts, model)
end

function _epidemic_ode_problem(model::CoinfectionModel;
                               tspan::Union{Nothing,Tuple{Real,Real}}=nothing,
                               u0::Union{Nothing,AbstractVector{<:Real}}=nothing)
    ts = tspan === nothing ? (0.0, 100.0) : (Float64(tspan[1]), Float64(tspan[2]))
    init = u0 === nothing ? copy(model.initial_state) : Float64.(u0)
    return SciMLBase.ODEProblem(_coinfection_iip!, init, ts, model)
end

function _epidemic_ode_problem(model::NetworkEpidemicModel;
                               tspan::Union{Nothing,Tuple{Real,Real}}=nothing,
                               u0::Union{Nothing,AbstractVector{<:Real}}=nothing)
    ts = tspan === nothing ? (0.0, 30.0) : (Float64(tspan[1]), Float64(tspan[2]))
    init = if u0 !== nothing
        Float64.(u0)
    elseif model.model_type === :SIS
        copy(model.initial_prob)
    else
        vcat(1.0 .- model.initial_prob, copy(model.initial_prob))
    end
    return SciMLBase.ODEProblem(_network_iip!, init, ts, model)
end

end # module WildlifeEpidemiologySciMLBaseExt
