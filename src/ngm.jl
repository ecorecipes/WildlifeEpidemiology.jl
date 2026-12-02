# Next-Generation Matrix (Diekmann, Heesterbeek & Roberts 2010),
# Type-Reproduction Numbers (Roberts & Heesterbeek 2003; Heesterbeek & Roberts 2007),
# Seasonal Floquet R0 (Bacaër & Guernaoui 2006; Wang & Zhao 2008),
# and critical control thresholds.

"""
    NextGenerationMatrix

Immutable result of a Next-Generation Matrix decomposition `J_inf = F - V`
(Diekmann, Heesterbeek & Roberts 2010).

Fields:
- `F::Matrix{Float64}`: nonnegative new-infection rate matrix (`F >= 0`).
- `V::Matrix{Float64}`: nonsingular M-matrix of transitions and removals (`V⁻¹ >= 0`).
- `K::Matrix{Float64}`: next-generation matrix `K = F * inv(V)`.
- `r0::Float64`: basic reproduction number `R_0 = ρ(K)`.
- `dominant_eigenvector::Vector{Float64}`: normalised nonnegative right Perron eigenvector `w` (`sum(w) == 1`).
- `left_eigenvector::Vector{Float64}`: nonnegative left Perron eigenvector `v` (`dot(v, w) == 1`).
- `elasticity::Matrix{Float64}`: exact NGM elasticity matrix `E[i, j] = (K[i, j] / R_0) * v[i] * w[j]`.
- `names::Vector{Symbol}`: infected compartment labels.
"""
struct NextGenerationMatrix
    F::Matrix{Float64}
    V::Matrix{Float64}
    K::Matrix{Float64}
    r0::Float64
    dominant_eigenvector::Vector{Float64}
    left_eigenvector::Vector{Float64}
    elasticity::Matrix{Float64}
    names::Vector{Symbol}
end

"""
    next_generation_matrix(F::AbstractMatrix{<:Real}, V::AbstractMatrix{<:Real};
                           names = nothing) -> NextGenerationMatrix

Compute the exact Next-Generation Matrix `K = F * V⁻¹`, basic reproduction number
`R_0 = ρ(K)`, Perron eigenvectors, and NGM elasticity matrix from a valid positive-cone
splitting `(F, V)` where `F >= 0` and `V` is nonsingular with `V⁻¹ >= 0` (Diekmann,
Heesterbeek & Roberts 2010; van den Driessche & Watmough 2002).

Throws [`TransmissionDomainError`](@ref) if `F` has negative entries, `V` is singular, or
`V⁻¹` has negative entries.
"""
function next_generation_matrix(
        F::AbstractMatrix{<:Real}, V::AbstractMatrix{<:Real};
        names::Union{Nothing, AbstractVector} = nothing
    )
    n, m = size(F)
    (n == m && n >= 1) ||
        throw(
        TransmissionDomainError(
            "F must be a non-empty square matrix, got $(size(F))";
            parameter = :F
        )
    )
    size(V) == (n, n) ||
        throw(
        TransmissionDomainError(
            "V size $(size(V)) does not match F size $(size(F))";
            parameter = :V
        )
    )
    Fm = Matrix{Float64}(F)
    Vm = Matrix{Float64}(V)
    all(isfinite, Fm) ||
        throw(TransmissionDomainError("F must contain only finite entries"; parameter = :F))
    all(isfinite, Vm) ||
        throw(TransmissionDomainError("V must contain only finite entries"; parameter = :V))
    minimum(Fm) >= -1.0e-13 ||
        throw(
        TransmissionDomainError(
            "F must be entrywise nonnegative, got minimum $(minimum(Fm))";
            parameter = :F
        )
    )
    Fm = max.(Fm, 0.0)

    fac = lu(Vm; check = false)
    issuccess(fac) ||
        throw(
        TransmissionDomainError(
            "transition/removal matrix V is singular";
            parameter = :V
        )
    )
    Vinv = inv(fac)
    minimum(Vinv) >= -1.0e-11 ||
        throw(
        TransmissionDomainError(
            "V is not inverse-positive (min(V⁻¹) = $(minimum(Vinv)) < 0)";
            parameter = :V
        )
    )
    Vinv_clean = [abs(x) < 1.0e-14 && x < 0.0 ? 0.0 : x for x in Vinv]
    K = Fm * Vinv_clean
    K = [abs(x) < 1.0e-15 && x < 0.0 ? 0.0 : x for x in K]

    r0, w, v = _perron_vectors(K)
    elast = zeros(Float64, n, n)
    if r0 > 0.0
        for i in 1:n, j in 1:n
            elast[i, j] = (K[i, j] / r0) * v[i] * w[j]
        end
    end

    nms = if names === nothing
        Symbol[Symbol("inf_", i) for i in 1:n]
    else
        length(names) == n ||
            throw(DimensionMismatch("names length $(length(names)) does not match NGM dimension $n"))
        Symbol[Symbol(x) for x in names]
    end
    return NextGenerationMatrix(Fm, Vm, K, r0, w, v, elast, nms)
end

"""
    TypeReproductionResult

Immutable result of a Roberts & Heesterbeek (2003) / Heesterbeek & Roberts (2007)
type-reproduction number calculation targeting host/compartment subset `target_indices`.

Fields:
- `target_indices::Vector{Int}`: 1-based indices of targeted host/infected types.
- `target_names::Vector{Symbol}`: names of targeted types.
- `T_type::Float64`: type-reproduction number `T_target = ρ(P K (I - (I - P) K)⁻¹)`, or
  `Inf` when untargeted types alone can sustain transmission (`untargeted_r0 >= 1`).
- `r0::Float64`: community-wide `R_0 = ρ(K)`.
- `untargeted_r0::Float64`: spectral radius `ρ((I - P) K)` of the untargeted subcommunity.
- `controllable::Bool`: `true` iff `untargeted_r0 < 1`, meaning targeting only
  `target_indices` can eradicate the pathogen.
- `critical_control_effort::Float64`: minimum control/vaccination fraction `1 - 1 / T_type`
  required on `target_indices` (`0.0` if `T_type <= 1`, `Inf` if `!controllable`).
"""
struct TypeReproductionResult
    target_indices::Vector{Int}
    target_names::Vector{Symbol}
    T_type::Float64
    r0::Float64
    untargeted_r0::Float64
    controllable::Bool
    critical_control_effort::Float64
end

function _resolve_target_indices(target, n::Int, nms::Vector{Symbol})
    raw = if target isa Integer
        Int[Int(target)]
    elseif target isa Symbol
        idx = findfirst(==(target), nms)
        idx === nothing &&
            throw(ArgumentError("target :$target not found in compartment names $nms"))
        Int[idx]
    elseif target isa AbstractVector{<:Integer}
        Int[Int(i) for i in target]
    elseif target isa AbstractVector{Symbol}
        out = Int[]
        for s in target
            idx = findfirst(==(s), nms)
            idx === nothing &&
                throw(ArgumentError("target :$s not found in compartment names $nms"))
            push!(out, idx)
        end
        out
    else
        throw(ArgumentError("target_indices must be an Int, Symbol, or vector thereof"))
    end
    isempty(raw) &&
        throw(ArgumentError("target_indices must be non-empty"))
    idxs = sort(unique(raw))
    all(i -> 1 <= i <= n, idxs) ||
        throw(BoundsError(1:n, idxs))
    return idxs
end

"""
    type_reproduction_number(K::AbstractMatrix{<:Real}, target_indices;
                             names = nothing) -> TypeReproductionResult
    type_reproduction_number(ngm::NextGenerationMatrix, target_indices) -> TypeReproductionResult

Compute the exact **Roberts & Heesterbeek (2003)** / **Heesterbeek & Roberts (2007)**
type-reproduction number targeting compartment subset `target_indices`:

```math
T_{\\text{target}} = \\rho\\!\\left(P K (I - (I - P) K)^{-1}\\right),
```

where `P` is the diagonal projection onto `target_indices`. Whenever the untargeted
subcommunity cannot independently maintain transmission (`ρ((I - P) K) < 1`),
`T_target` is finite, obeys the exact threshold equivalence `T_target > 1 ⟺ R_0 > 1`, and
determines the exact critical control/vaccination coverage `p_c = 1 - 1 / T_target` needed
when interventions target only `target_indices`. If `ρ((I - P) K) >= 1`, returns
`T_type = Inf` and `controllable = false`.
"""
function type_reproduction_number(
        K::AbstractMatrix{<:Real}, target_indices;
        names::Union{Nothing, AbstractVector} = nothing
    )
    n, m = size(K)
    (n == m && n >= 1) ||
        throw(
        TransmissionDomainError(
            "K must be a non-empty square matrix, got $(size(K))";
            parameter = :K
        )
    )
    Km = Matrix{Float64}(K)
    (all(isfinite, Km) && minimum(Km) >= -1.0e-13) ||
        throw(
        TransmissionDomainError(
            "K must be finite and entrywise nonnegative";
            parameter = :K
        )
    )
    Km = max.(Km, 0.0)
    nms = if names === nothing
        Symbol[Symbol("inf_", i) for i in 1:n]
    else
        length(names) == n ||
            throw(DimensionMismatch("names length $(length(names)) does not match K dimension $n"))
        Symbol[Symbol(x) for x in names]
    end
    idxs = _resolve_target_indices(target_indices, n, nms)
    p_diag = zeros(Float64, n)
    for i in idxs
        p_diag[i] = 1.0
    end
    P = Diagonal(p_diag)
    IminusP = Diagonal(1.0 .- p_diag)

    r0 = _spectral_radius(Km)
    Q = Matrix{Float64}(IminusP * Km)
    untargeted_r0 = _spectral_radius(Q)

    if untargeted_r0 >= 1.0 - 1.0e-13
        return TypeReproductionResult(idxs, nms[idxs], Inf, r0, untargeted_r0, false, Inf)
    end

    M = Matrix{Float64}(P * Km) * inv(Matrix{Float64}(I, n, n) - Q)
    T_type = _spectral_radius(M)
    p_crit = T_type > 1.0 ? (1.0 - 1.0 / T_type) : 0.0
    return TypeReproductionResult(idxs, nms[idxs], T_type, r0, untargeted_r0, true, p_crit)
end

function type_reproduction_number(ngm::NextGenerationMatrix, target_indices)
    return type_reproduction_number(ngm.K, target_indices; names = ngm.names)
end

# ------------------------------------------------------------------------------
# Seasonal Floquet R0 (Bacaër & Guernaoui 2006; Wang & Zhao 2008)
# ------------------------------------------------------------------------------

"""
    SeasonalFloquetResult

Immutable result of a periodic next-generation Floquet `R_0` calculation
(Bacaër & Guernaoui 2006; Wang & Zhao 2008).

Fields:
- `r0::Float64`: exact periodic basic reproduction number `R_0` solving `ρ(Φ(T; R_0)) = 1`.
- `time_averaged_r0::Float64`: autonomous time-averaged `ρ(F̄ V̄⁻¹)` for seasonal bias comparison.
- `period::Float64`: forcing period `T > 0`.
- `monodromy_at_r0::Matrix{Float64}`: monodromy matrix `Φ(T; R_0)` (spectral radius `1`).
- `monodromy_at_one::Matrix{Float64}`: disease-free monodromy matrix `Φ(T; 1)` (stable iff `ρ < 1 ⟺ R_0 < 1`).
- `converged::Bool`: whether bisection achieved the requested tolerance.
- `iterations::Int`: number of bisection iterations performed.
"""
struct SeasonalFloquetResult
    r0::Float64
    time_averaged_r0::Float64
    period::Float64
    monodromy_at_r0::Matrix{Float64}
    monodromy_at_one::Matrix{Float64}
    converged::Bool
    iterations::Int
end

function _floquet_monodromy(
        F_nodes::Vector{Matrix{Float64}},
        V_nodes::Vector{Matrix{Float64}},
        n_steps::Int, h::Float64, inv_lam::Float64
    )
    n = size(F_nodes[1], 1)
    Phi = Matrix{Float64}(I, n, n)
    A0 = Matrix{Float64}(undef, n, n)
    Am = Matrix{Float64}(undef, n, n)
    A1 = Matrix{Float64}(undef, n, n)
    K1 = Matrix{Float64}(undef, n, n)
    K2 = Matrix{Float64}(undef, n, n)
    K3 = Matrix{Float64}(undef, n, n)
    K4 = Matrix{Float64}(undef, n, n)
    Tmp = Matrix{Float64}(undef, n, n)
    for k in 1:n_steps
        i0 = 2 * k - 1
        im = 2 * k
        i1 = 2 * k + 1
        @. A0 = inv_lam * F_nodes[i0] - V_nodes[i0]
        @. Am = inv_lam * F_nodes[im] - V_nodes[im]
        @. A1 = inv_lam * F_nodes[i1] - V_nodes[i1]

        mul!(K1, A0, Phi)
        @. Tmp = Phi + 0.5 * h * K1
        mul!(K2, Am, Tmp)
        @. Tmp = Phi + 0.5 * h * K2
        mul!(K3, Am, Tmp)
        @. Tmp = Phi + h * K3
        mul!(K4, A1, Tmp)
        @. Phi = Phi + (h / 6.0) * (K1 + 2.0 * K2 + 2.0 * K3 + K4)
    end
    return Phi
end

"""
    seasonal_floquet_r0(F_func, V_func, period::Real;
                        n_steps = 200, tol = 1e-12, max_iter = 120) -> SeasonalFloquetResult

Compute the exact periodic basic reproduction number `R_0` for a `period`-periodic
linearised infected subsystem `dx/dt = (F(t) - V(t)) x` via the **Bacaër & Guernaoui
(2006)** / **Wang & Zhao (2008)** Theorem 2.1 Floquet monodromy criterion: `R_0` is the
unique positive scalar `λ` such that the fundamental matrix solving

```math
\\frac{d\\Phi}{dt} = \\left(\\frac{1}{\\lambda} F(t) - V(t)\\right) \\Phi(t), \\qquad \\Phi(0; \\lambda) = I,
```

satisfies `ρ(Φ(period; λ)) = 1`.

`F_func(t)` and `V_func(t)` return matching square matrices (or scalar `Real` values for 1D
systems). When `F` and `V` are constant in time, `seasonal_floquet_r0` recovers the static
[`next_generation_matrix`](@ref) `R_0 = ρ(F V⁻¹)` to `< 1e-10`.
"""
function seasonal_floquet_r0(
        F_func, V_func, period::Real;
        n_steps::Integer = 200,
        tol::Real = 1.0e-12,
        max_iter::Integer = 120
    )
    T = Float64(period)
    (isfinite(T) && T > 0.0) ||
        throw(
        TransmissionDomainError(
            "period must be finite and positive, got $period";
            parameter = :period
        )
    )
    ns = Int(n_steps)
    ns >= 4 ||
        throw(ArgumentError("n_steps must be >= 4, got $n_steps"))
    tf_tol = Float64(tol)
    (isfinite(tf_tol) && tf_tol > 0.0) ||
        throw(ArgumentError("tol must be positive, got $tol"))

    h = T / ns
    n_nodes = 2 * ns + 1
    F_nodes = Vector{Matrix{Float64}}(undef, n_nodes)
    V_nodes = Vector{Matrix{Float64}}(undef, n_nodes)

    to_mat(M::AbstractMatrix{<:Real}) = Matrix{Float64}(M)
    to_mat(x::Real) = fill(Float64(x), 1, 1)

    for idx in 1:n_nodes
        t = (idx - 1) * (0.5 * h)
        Ft = to_mat(F_func(t))
        Vt = to_mat(V_func(t))
        size(Ft, 1) == size(Ft, 2) ||
            throw(
            TransmissionDomainError(
                "F(t) must be square, got $(size(Ft))";
                parameter = :F
            )
        )
        size(Vt) == size(Ft) ||
            throw(
            TransmissionDomainError(
                "V(t) size $(size(Vt)) != F(t) size $(size(Ft))";
                parameter = :V
            )
        )
        minimum(Ft) >= -1.0e-13 ||
            throw(
            TransmissionDomainError(
                "F($t) must be entrywise nonnegative";
                parameter = :F
            )
        )
        F_nodes[idx] = max.(Ft, 0.0)
        V_nodes[idx] = Vt
    end

    n = size(F_nodes[1], 1)
    # Composite Simpson averages F_bar and V_bar over [0, T]
    F_bar = zeros(Float64, n, n)
    V_bar = zeros(Float64, n, n)
    for k in 1:ns
        i0 = 2 * k - 1
        im = 2 * k
        i1 = 2 * k + 1
        @. F_bar += (F_nodes[i0] + 4.0 * F_nodes[im] + F_nodes[i1])
        @. V_bar += (V_nodes[i0] + 4.0 * V_nodes[im] + V_nodes[i1])
    end
    F_bar ./= (6.0 * ns)
    V_bar ./= (6.0 * ns)

    # Verify -V(t) is exponentially decaying (monodromy at inv_lam = 0 has rho < 1)
    Phi_0 = _floquet_monodromy(F_nodes, V_nodes, ns, h, 0.0)
    rho_0 = _spectral_radius(Phi_0)
    rho_0 < 1.0 - 1.0e-12 ||
        throw(
        TransmissionDomainError(
            "uninfected transition system dΦ/dt = -V(t)Φ is not exponentially stable (ρ = $rho_0 >= 1)";
            parameter = :V
        )
    )

    time_avg_r0 = begin
        fac = lu(V_bar; check = false)
        issuccess(fac) ? _spectral_radius(F_bar * inv(fac)) : NaN
    end

    Phi_one = _floquet_monodromy(F_nodes, V_nodes, ns, h, 1.0)

    # Check trivial F == 0 case
    if maximum(maximum, F_nodes) <= 0.0
        return SeasonalFloquetResult(0.0, 0.0, T, Phi_0, Phi_one, true, 0)
    end

    # Bracket λ with ρ(Φ(T; λ_lo)) > 1 > ρ(Φ(T; λ_hi))
    guess = (isfinite(time_avg_r0) && time_avg_r0 > 1.0e-8) ? time_avg_r0 : 1.0
    lam_lo = guess
    rho_lo = _spectral_radius(_floquet_monodromy(F_nodes, V_nodes, ns, h, 1.0 / lam_lo))
    expand_lo = 0
    while rho_lo <= 1.0 && expand_lo < 60
        lam_lo *= 0.5
        rho_lo = _spectral_radius(_floquet_monodromy(F_nodes, V_nodes, ns, h, 1.0 / lam_lo))
        expand_lo += 1
    end
    if rho_lo <= 1.0
        # Spectral radius remains <= 1 even for tiny λ (e.g. nilpotent F with zero cycle)
        return SeasonalFloquetResult(0.0, time_avg_r0, T, Phi_0, Phi_one, true, 0)
    end

    lam_hi = max(guess, lam_lo * 2.0)
    rho_hi = _spectral_radius(_floquet_monodromy(F_nodes, V_nodes, ns, h, 1.0 / lam_hi))
    expand_hi = 0
    while rho_hi >= 1.0 && expand_hi < 60
        lam_hi *= 2.0
        rho_hi = _spectral_radius(_floquet_monodromy(F_nodes, V_nodes, ns, h, 1.0 / lam_hi))
        expand_hi += 1
    end

    converged = false
    iters = 0
    lam_mid = 0.5 * (lam_lo + lam_hi)
    Phi_mid = Phi_one
    for iter in 1:Int(max_iter)
        iters = iter
        lam_mid = 0.5 * (lam_lo + lam_hi)
        Phi_mid = _floquet_monodromy(F_nodes, V_nodes, ns, h, 1.0 / lam_mid)
        rho_mid = _spectral_radius(Phi_mid)
        if abs(lam_hi - lam_lo) <= tf_tol * (1.0 + abs(lam_mid))
            converged = true
            break
        end
        if rho_mid > 1.0
            lam_lo = lam_mid
        else
            lam_hi = lam_mid
        end
    end

    if !converged
        @warn "seasonal_floquet_r0 did not reach tol=$tf_tol within $max_iter iterations" lam_lo lam_hi
    end
    return SeasonalFloquetResult(
        lam_mid, time_avg_r0, T, Phi_mid, Phi_one, converged,
        iters
    )
end

# ------------------------------------------------------------------------------
# Critical vaccination & culling control thresholds
# ------------------------------------------------------------------------------

"""
    critical_vaccination_fraction(r0::Real; efficacy = 1.0) -> Float64
    critical_vaccination_fraction(ngm::NextGenerationMatrix; efficacy = 1.0) -> Float64
    critical_vaccination_fraction(tr::TypeReproductionResult; efficacy = 1.0) -> Float64

Compute the critical vaccination fraction `p_c = max(0, (1 - 1 / R_0) / efficacy)` needed
to drive effective reproduction below `1`. When applied to a [`TypeReproductionResult`](@ref),
uses the targeted type-reproduction number `T_type` (`Inf` if untargeted hosts alone sustain
transmission). Values exceeding `1.0` indicate that imperfect vaccine efficacy cannot
achieve herd immunity alone.
"""
function critical_vaccination_fraction(r0::Real; efficacy::Real = 1.0)
    r = Float64(r0)
    eff = Float64(efficacy)
    (isfinite(eff) && 0.0 < eff <= 1.0) ||
        throw(
        TransmissionDomainError(
            "vaccine efficacy must lie in (0, 1], got $efficacy";
            parameter = :efficacy
        )
    )
    isnan(r) && throw(TransmissionDomainError("r0 cannot be NaN"; parameter = :r0))
    r < 0.0 && throw(
        TransmissionDomainError(
            "r0 must be nonnegative, got $r0";
            parameter = :r0
        )
    )
    isinf(r) && return Inf
    r <= 1.0 && return 0.0
    return (1.0 - 1.0 / r) / eff
end

function critical_vaccination_fraction(ngm::NextGenerationMatrix; efficacy::Real = 1.0)
    return critical_vaccination_fraction(ngm.r0; efficacy)
end

function critical_vaccination_fraction(tr::TypeReproductionResult; efficacy::Real = 1.0)
    tr.controllable || return Inf
    return critical_vaccination_fraction(tr.T_type; efficacy)
end

"""
    critical_culling_threshold(; beta, gamma, mu = 0.0, alpha = 0.0) -> Float64
    critical_culling_threshold(r0::Real, N::Real) -> NamedTuple

Compute the critical host density threshold `N_T` below which a density-dependent pathogen
cannot invade (`R_0 < 1`):

- Keyword form returns `N_T = (gamma + mu + alpha) / beta`.
- Two-argument form `(r0, N)` returns `(; critical_density = N / r0, cull_fraction = max(0, 1 - 1 / r0), r0)`
  assuming linear scaling of `R_0` with density `N` (density-dependent transmission).
"""
function critical_culling_threshold(;
        beta::Real, gamma::Real, mu::Real = 0.0,
        alpha::Real = 0.0
    )
    bf, gf, mf, af = Float64(beta), Float64(gamma), Float64(mu), Float64(alpha)
    (isfinite(bf) && bf > 0.0) ||
        throw(
        TransmissionDomainError(
            "beta must be finite and positive, got $beta";
            parameter = :beta
        )
    )
    (isfinite(gf) && gf >= 0.0 && isfinite(mf) && mf >= 0.0 && isfinite(af) && af >= 0.0) ||
        throw(
        TransmissionDomainError(
            "gamma, mu, and alpha must be finite and nonnegative";
            parameter = :gamma
        )
    )
    tot = gf + mf + af
    tot > 0.0 ||
        throw(
        TransmissionDomainError(
            "gamma + mu + alpha must be strictly positive";
            parameter = :gamma
        )
    )
    return tot / bf
end

function critical_culling_threshold(r0::Real, N::Real)
    rf, nf = Float64(r0), Float64(N)
    (isfinite(rf) && rf > 0.0) ||
        throw(
        TransmissionDomainError(
            "r0 must be finite and positive, got $r0";
            parameter = :r0
        )
    )
    (isfinite(nf) && nf > 0.0) ||
        throw(
        TransmissionDomainError(
            "host density N must be finite and positive, got $N";
            parameter = :N
        )
    )
    crit_N = nf / rf
    cull_frac = rf > 1.0 ? (1.0 - 1.0 / rf) : 0.0
    return (; critical_density = crit_N, cull_fraction = cull_frac, r0 = rf)
end
