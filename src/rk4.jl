# Internal fixed-step RK4 integrator, discrete pulse events, and spectral helpers.

"""
    PulseEvent(time::Real, affect!)

Discrete impulsive intervention applied at exact simulation timestamp `time` during
fixed-step RK4 integration (for example pulsed vaccination, antimicrobial or probiotic
dosing, or instantaneous culling).

When integration spans `(t0, t1]` containing `time`, the solver splits the interval at
`time`, advances up to `time`, invokes `affect!(u)` in place on the state vector `u`
(enforcing finite nonnegative compartment invariants), and resumes integration from `time`.
"""
struct PulseEvent{F}
    time::Float64
    affect!::F
    function PulseEvent(time::Real, affect!::F) where {F}
        tf = Float64(time)
        isfinite(tf) ||
            throw(ArgumentError("PulseEvent time must be finite, got $time"))
        return new{F}(tf, affect!)
    end
end

function _validate_tspan_dt(tspan::Tuple{Real, Real}, dt::Real)
    t0 = Float64(tspan[1])
    t1 = Float64(tspan[2])
    h = Float64(dt)
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(ArgumentError("tspan must be finite with t1 > t0, got ($t0, $t1)"))
    (isfinite(h) && h > 0.0) ||
        throw(ArgumentError("dt must be finite and positive, got $h"))
    return t0, t1, h
end

function _rk4_step!(
        u::Vector{Float64}, u_tmp::Vector{Float64}, rhs_fn, t::Float64,
        h::Float64, clamp_nonnegative::Bool
    )
    dim = length(u)
    k1 = rhs_fn(u, t)
    @inbounds for j in 1:dim
        u_tmp[j] = u[j] + 0.5 * h * k1[j]
    end
    k2 = rhs_fn(u_tmp, t + 0.5 * h)
    @inbounds for j in 1:dim
        u_tmp[j] = u[j] + 0.5 * h * k2[j]
    end
    k3 = rhs_fn(u_tmp, t + 0.5 * h)
    @inbounds for j in 1:dim
        u_tmp[j] = u[j] + h * k3[j]
    end
    k4 = rhs_fn(u_tmp, t + h)
    @inbounds for j in 1:dim
        val = u[j] + (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
        u[j] = clamp_nonnegative ? max(0.0, val) : val
    end
    return u
end

function _pulse_time(p::PulseEvent)
    return p.time
end

function _rk4_integrate(
        rhs_fn, u0::AbstractVector{<:Real}, tspan::Tuple{Real, Real},
        dt::Real; clamp_nonnegative::Bool = false,
        pulses::AbstractVector{<:PulseEvent} = PulseEvent[]
    )
    t0, t1, h_req = _validate_tspan_dt(tspan, dt)
    dim = length(u0)

    # Collect active pulses strictly inside (t0, t1] sorted stably by time
    active = PulseEvent[]
    if !isempty(pulses)
        for p in pulses
            if t0 < p.time <= t1
                push!(active, p)
            end
        end
    end

    # Fast path when no active pulses fall in (t0, t1] (bit-identical to unpulsed RK4)
    if isempty(active)
        n_steps = max(1, ceil(Int, (t1 - t0) / h_req))
        h = (t1 - t0) / n_steps
        times = Vector{Float64}(undef, n_steps + 1)
        states = Matrix{Float64}(undef, n_steps + 1, dim)
        u = Float64.(u0)
        times[1] = t0
        for j in 1:dim
            states[1, j] = u[j]
        end
        u_tmp = Vector{Float64}(undef, dim)
        for step in 1:n_steps
            t = t0 + (step - 1) * h
            _rk4_step!(u, u_tmp, rhs_fn, t, h, clamp_nonnegative)
            @inbounds for j in 1:dim
                states[step + 1, j] = u[j]
            end
            times[step + 1] = step == n_steps ? t1 : (t0 + step * h)
        end
        return times, states
    end

    sort!(active; by = _pulse_time, alg = MergeSort)

    # Group simultaneous pulses within floating-point tolerance
    event_times = Float64[]
    event_groups = Vector{Vector{PulseEvent}}()
    for p in active
        if isempty(event_times) ||
                abs(p.time - event_times[end]) > 1.0e-14 * max(1.0, abs(event_times[end]))
            push!(event_times, p.time)
            push!(event_groups, PulseEvent[p])
        else
            push!(event_groups[end], p)
        end
    end

    # Build sub-interval schedule (a, b, pulse_group_index_or_0)
    seg_a = Float64[]
    seg_b = Float64[]
    seg_grp = Int[]
    t_cur = t0
    for (g_idx, t_ev) in enumerate(event_times)
        if t_ev > t_cur
            push!(seg_a, t_cur)
            push!(seg_b, t_ev)
            push!(seg_grp, g_idx)
            t_cur = t_ev
        end
    end
    if t_cur < t1
        push!(seg_a, t_cur)
        push!(seg_b, t1)
        push!(seg_grp, 0)
    end

    seg_steps = Int[
        max(1, ceil(Int, (seg_b[k] - seg_a[k]) / h_req))
            for k in eachindex(seg_a)
    ]
    total_steps = sum(seg_steps)

    times = Vector{Float64}(undef, total_steps + 1)
    states = Matrix{Float64}(undef, total_steps + 1, dim)
    u = Float64.(u0)
    u_tmp = Vector{Float64}(undef, dim)

    row = 1
    times[1] = t0
    @inbounds for j in 1:dim
        states[1, j] = u[j]
    end

    for k in eachindex(seg_a)
        a = seg_a[k]
        b = seg_b[k]
        ns = seg_steps[k]
        h = (b - a) / ns
        grp_idx = seg_grp[k]
        for step in 1:ns
            t = a + (step - 1) * h
            _rk4_step!(u, u_tmp, rhs_fn, t, h, clamp_nonnegative)
            if step == ns && grp_idx > 0
                for p in event_groups[grp_idx]
                    p.affect!(u)
                    all(isfinite, u) ||
                        throw(
                        TransmissionDomainError(
                            "PulseEvent at t=$(p.time) produced non-finite state";
                            parameter = :pulses
                        )
                    )
                    @inbounds for j in 1:dim
                        if u[j] < 0.0
                            u[j] = 0.0
                        end
                    end
                end
            end
            row += 1
            times[row] = step == ns ? b : (a + step * h)
            @inbounds for j in 1:dim
                states[row, j] = u[j]
            end
        end
    end
    return times, states
end

function _spectral_radius(A::AbstractMatrix{<:Real})
    isempty(A) && return 0.0
    vals = eigvals(Matrix{Float64}(A))
    return maximum(abs, vals)
end

function _spectral_abscissa(A::AbstractMatrix{<:Real})
    isempty(A) && return -Inf
    vals = eigvals(Matrix{Float64}(A))
    return maximum(real, vals)
end

function _perron_vectors(K::Matrix{Float64})
    n = size(K, 1)
    n == 0 && return 0.0, Float64[], Float64[]
    F = eigen(K)
    # For a nonnegative matrix (including imprimitive/bipartite NGMs such as Ross-Macdonald
    # where -R0 and +R0 tie in modulus), the Perron-Frobenius root is the real nonnegative
    # eigenvalue with maximal real part (not arbitrary argmax(abs)).
    idx = argmax(real.(F.values))
    r0 = max(0.0, real(F.values[idx]))
    w_raw = real.(F.vectors[:, idx])
    if sum(w_raw) < 0.0
        w_raw = -w_raw
    end
    # Zero tiny floating-point noise opposite the Perron cone sign
    w = [abs(x) < 1.0e-14 ? 0.0 : x for x in w_raw]
    sw = sum(w)
    if sw > 0.0
        w ./= sw
    else
        w = fill(1.0 / n, n)
    end

    # Left Perron eigenvector from transpose K' using the matching Perron root
    Ft = eigen(Matrix{Float64}(K'))
    idx_t = argmax(real.(Ft.values))
    v_raw = real.(Ft.vectors[:, idx_t])
    if dot(v_raw, w) < 0.0
        v_raw = -v_raw
    end
    v = [abs(x) < 1.0e-14 ? 0.0 : x for x in v_raw]
    vw = dot(v, w)
    if abs(vw) > 1.0e-14
        v ./= vw
    else
        v = ones(Float64, n)
        v ./= max(dot(v, w), 1.0e-14)
    end
    return r0, w, v
end
