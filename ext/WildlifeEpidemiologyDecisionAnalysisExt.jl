module WildlifeEpidemiologyDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis
using Random: Xoshiro
using WildlifeEpidemiology: WildlifeEpidemiology, DiseaseManagementProblem, NoIntervention,
                            apply_action, outcome, simulate, with_parameters

function _eval_disease_utility(sim, u_spec)
    if u_spec isa Function
        return Float64(u_spec(sim))
    elseif u_spec isa Symbol
        o = outcome(sim)
        hasproperty(o, u_spec) ||
            throw(ArgumentError("outcome $(keys(o)) has no field :$u_spec; pass a valid field Symbol or callable f(sim) -> Real"))
        return Float64(getproperty(o, u_spec))
    end
    return throw(ArgumentError("utility must be a Symbol or callable f(sim) -> Real, got $(typeof(u_spec))"))
end

function _disease_decision_problem(prob::DiseaseManagementProblem;
                                   utility=nothing,
                                   belief=nothing,
                                   baseline::Union{Nothing,Symbol,AbstractString}=nothing)
    u_spec = utility === nothing ? prob.utility : utility
    act_names = Symbol[first(p) for p in prob.actions]
    sc_names = Symbol[first(p) for p in prob.scenarios]
    nA = length(act_names)
    nS = length(sc_names)
    Q = Matrix{Float64}(undef, nA, nS)

    for s in 1:nS
        θ = last(prob.scenarios[s])
        m_s = with_parameters(prob.model, θ)
        for a in 1:nA
            act = last(prob.actions[a])
            m_as = act isa NoIntervention ? m_s : apply_action(m_s, act)
            sim = simulate(m_as; rng=Xoshiro(1000 * s + a), tspan=prob.tspan, dt=prob.dt)
            cost = get(prob.action_costs, act_names[a], 0.0)
            Q[a, s] = _eval_disease_utility(sim, u_spec) - cost
        end
    end

    pt = DecisionAnalysis.PayoffTable(act_names, sc_names, Q)
    bel = belief === nothing ? DecisionAnalysis.FiniteBelief(sc_names, copy(prob.weights)) :
          belief
    base_sym = baseline === nothing ? nothing : Symbol(baseline)
    return DecisionAnalysis.DecisionProblem(pt, bel; baseline=base_sym)
end

end # module WildlifeEpidemiologyDecisionAnalysisExt
