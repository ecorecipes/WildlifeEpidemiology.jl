module WildlifeEpidemiologyEcologicalMonitoringExt

using EcologicalMonitoring: EcologicalMonitoring, ObservationChannel
using WildlifeEpidemiology: WildlifeEpidemiology, TransmissionDomainError,
                            sentinel_detection_probabilities

function _extract_prevalence_pairs(prevalences, state_names)
    if prevalences isa NamedTuple
        st = Symbol[Symbol(k) for k in keys(prevalences)]
        vals = [v for v in values(prevalences)]
        return st, vals
    elseif prevalences isa AbstractVector{<:Pair}
        st = Symbol[Symbol(first(p)) for p in prevalences]
        vals = [last(p) for p in prevalences]
        return st, vals
    elseif prevalences isa AbstractVector{<:Real}
        n = length(prevalences)
        st = if state_names === nothing
            Symbol[Symbol("state_", i) for i in 1:n]
        else
            length(state_names) == n ||
                throw(DimensionMismatch("state_names length $(length(state_names)) != prevalences length $n"))
            Symbol[Symbol(s) for s in state_names]
        end
        return st, collect(prevalences)
    end
    return throw(ArgumentError("prevalences must be a NamedTuple, Vector{Pair}, or Vector{<:Real}"))
end

function _is_exact_prob(x)
    return x isa Integer || x isa Rational
end

function _exact_binomial_pmf(n::Int, p::Rational{T}) where {T<:Integer}
    R = Rational{T}
    q = one(R) - p
    out = Vector{R}(undef, n + 1)
    for k in 0:n
        c = T(binomial(big(n), big(k)))
        out[k + 1] = c * (p^k) * (q^(n - k))
    end
    return out
end

function _sentinel_surveillance_channel(prevalences;
                                        n_sampled::Integer,
                                        sensitivity::Real=1.0,
                                        specificity::Real=1.0,
                                        state_names::Union{Nothing,AbstractVector}=nothing,
                                        obs_mode::Symbol=:any_positive,
                                        state_name::Symbol=:outbreak_state,
                                        obs_name::Symbol=:surveillance_result)
    obs_mode in (:any_positive, :counts) ||
        throw(ArgumentError("obs_mode must be :any_positive or :counts, got :$obs_mode"))
    n = Int(n_sampled)
    n >= 1 || throw(ArgumentError("n_sampled must be >= 1, got $n_sampled"))

    st_names, prev_vals = _extract_prevalence_pairs(prevalences, state_names)
    isempty(st_names) &&
        throw(TransmissionDomainError("prevalences must be non-empty";
                                      parameter=:prevalences))
    for p in prev_vals
        (isfinite(float(p)) && 0 <= p <= 1) ||
            throw(TransmissionDomainError("prevalences must lie in [0, 1], got $p";
                                          parameter=:prevalences))
    end
    (isfinite(float(sensitivity)) && 0 <= sensitivity <= 1) ||
        throw(TransmissionDomainError("sensitivity must lie in [0, 1], got $sensitivity";
                                      parameter=:sensitivity))
    (isfinite(float(specificity)) && 0 <= specificity <= 1) ||
        throw(TransmissionDomainError("specificity must lie in [0, 1], got $specificity";
                                      parameter=:specificity))

    obs_names = obs_mode === :any_positive ? Symbol[:none_detected, :detected] :
                Symbol[Symbol("pos_", k) for k in 0:n]
    nS = length(st_names)
    nO = length(obs_names)

    all_exact = _is_exact_prob(sensitivity) && _is_exact_prob(specificity) &&
                all(_is_exact_prob, prev_vals)

    if all_exact
        I_type = n > 8 ? BigInt : Int
        R = Rational{I_type}
        se = R(sensitivity)
        sp = R(specificity)
        L = Matrix{R}(undef, nO, nS)
        for j in 1:nS
            pj = R(prev_vals[j])
            p_pos = pj * se + (one(R) - pj) * (one(R) - sp)
            if obs_mode === :any_positive
                p0 = (one(R) - p_pos)^n
                L[1, j] = p0
                L[2, j] = one(R) - p0
            else
                pmf = _exact_binomial_pmf(n, p_pos)
                for i in 1:nO
                    L[i, j] = pmf[i]
                end
            end
        end
        return ObservationChannel(st_names, obs_names, L; state_name, obs_name)
    end

    L = Matrix{Float64}(undef, nO, nS)
    for j in 1:nS
        det = sentinel_detection_probabilities(Float64(prev_vals[j]), n;
                                               sensitivity=Float64(sensitivity),
                                               specificity=Float64(specificity))
        if obs_mode === :any_positive
            L[1, j] = det.prob_zero_positive
            L[2, j] = det.prob_any_positive
        else
            for i in 1:nO
                L[i, j] = det.count_pmf[i]
            end
        end
    end
    return ObservationChannel(st_names, obs_names, L; state_name, obs_name)
end

end # module WildlifeEpidemiologyEcologicalMonitoringExt
