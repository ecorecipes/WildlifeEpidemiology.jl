# Internal fixed-step RK4 integrator and spectral helpers (solver-free core).

function _validate_tspan_dt(tspan::Tuple{Real,Real}, dt::Real)
    t0 = Float64(tspan[1])
    t1 = Float64(tspan[2])
    h = Float64(dt)
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(ArgumentError("tspan must be finite with t1 > t0, got ($t0, $t1)"))
    (isfinite(h) && h > 0.0) ||
        throw(ArgumentError("dt must be finite and positive, got $h"))
    return t0, t1, h
end

function _rk4_integrate(rhs_fn, u0::AbstractVector{<:Real}, tspan::Tuple{Real,Real},
                        dt::Real; clamp_nonnegative::Bool=false)
    t0, t1, h_req = _validate_tspan_dt(tspan, dt)
    n_steps = max(1, ceil(Int, (t1 - t0) / h_req))
    h = (t1 - t0) / n_steps
    dim = length(u0)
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
            states[step + 1, j] = u[j]
        end
        times[step + 1] = step == n_steps ? t1 : (t0 + step * h)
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
    mags = abs.(F.values)
    idx = argmax(mags)
    r0 = real(F.values[idx])
    if r0 < 0.0 && abs(F.values[idx]) > 1e-14
        r0 = abs(F.values[idx])
    end
    r0 = max(0.0, r0)
    w_raw = real.(F.vectors[:, idx])
    if sum(w_raw) < 0.0
        w_raw = -w_raw
    end
    # Zero tiny floating-point noise opposite the Perron cone sign
    w = [abs(x) < 1e-14 ? 0.0 : x for x in w_raw]
    sw = sum(w)
    if sw > 0.0
        w ./= sw
    else
        w = fill(1.0 / n, n)
    end

    # Left Perron eigenvector from transpose K'
    Ft = eigen(Matrix{Float64}(K'))
    idx_t = argmax(abs.(Ft.values))
    v_raw = real.(Ft.vectors[:, idx_t])
    if dot(v_raw, w) < 0.0
        v_raw = -v_raw
    end
    v = [abs(x) < 1e-14 ? 0.0 : x for x in v_raw]
    vw = dot(v, w)
    if abs(vw) > 1e-14
        v ./= vw
    else
        v = ones(Float64, n)
        v ./= max(dot(v, w), 1e-14)
    end
    return r0, w, v
end
