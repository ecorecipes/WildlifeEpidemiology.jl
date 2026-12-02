# Thermal Performance Curves (TPCs) and climate-driven R0(T) curves
# (Brière et al. 1999; Schoolfield et al. 1981; Mordecai et al. 2013, 2017; Padfield et al. 2021).

const _KELVIN_OFFSET = 273.15
const _RTPC_BOLTZMANN_EV = 8.62e-5  # eV K^-1 matching Schoolfield (1981) / rTPC 1.1.0

"""
    AbstractTPC

Abstract supertype for unimodal thermal performance curves (TPCs) mapping temperature `T`
(°C) to a nonnegative biological trait rate. Concrete subtypes are [`BriereTPC`](@ref),
[`QuadraticTPC`](@ref), [`GaussianTPC`](@ref), and [`SharpeSchoolfieldTPC`](@ref).

All subtypes are callable (`tpc(T) == evaluate_tpc(tpc, T)`).
"""
abstract type AbstractTPC end

(tpc::AbstractTPC)(T::Real) = evaluate_tpc(tpc, T)

"""
    BriereTPC(c, Tmin, Tmax; m = 2.0)

Asymmetric Brière (1999) thermal performance curve with compact support `[Tmin, Tmax]` (°C):

```math
r(T) = c \\, T \\, (T - T_{\\min}) \\, (T_{\\max} - T)^{1/m}, \\qquad T_{\\min} < T < T_{\\max},
```

and `0` outside `(Tmin, Tmax)` (or when `T <= 0`). Setting `m = 2.0` (the default) yields
the classic Brière-1 curve (`sqrt(Tmax - T)`) used across Mordecai et al. (2013, 2017) and
matches `rTPC::briere2_1999(temp, tmin, tmax, a = c, b = m)`.
"""
struct BriereTPC <: AbstractTPC
    c::Float64
    Tmin::Float64
    Tmax::Float64
    m::Float64
    function BriereTPC(c::Real, Tmin::Real, Tmax::Real; m::Real = 2.0)
        cf, tmin, tmax, mf = Float64(c), Float64(Tmin), Float64(Tmax), Float64(m)
        (isfinite(cf) && cf > 0.0) ||
            throw(
            ThermalDomainError(
                "scale c must be finite and positive, got $c";
                parameter = :c
            )
        )
        (isfinite(tmin) && isfinite(tmax) && tmax > tmin) ||
            throw(
            ThermalDomainError(
                "require finite Tmax > Tmin, got Tmin=$Tmin, Tmax=$Tmax";
                parameter = :Tmax
            )
        )
        tmax > 0.0 ||
            throw(
            ThermalDomainError(
                "BriereTPC requires Tmax > 0 °C, got $Tmax";
                parameter = :Tmax
            )
        )
        (isfinite(mf) && mf > 0.0) ||
            throw(
            ThermalDomainError(
                "exponent parameter m must be finite and positive, got $m";
                parameter = :m
            )
        )
        return new(cf, tmin, tmax, mf)
    end
end

BriereTPC(; c::Real, Tmin::Real, Tmax::Real, m::Real = 2.0) = BriereTPC(c, Tmin, Tmax; m)

"""
    QuadraticTPC(c, Tmin, Tmax)

Symmetric concave quadratic thermal performance curve (Mordecai et al. 2013, 2017) with
compact support `[Tmin, Tmax]` (°C):

```math
r(T) = c \\, (T - T_{\\min}) \\, (T_{\\max} - T), \\qquad T_{\\min} < T < T_{\\max},
```

and `0` outside `(Tmin, Tmax)`. Matches `rTPC::quadratic_2008` inside `[Tmin, Tmax]` with
expanded coefficients `a = -c*Tmin*Tmax`, `b = c*(Tmin + Tmax)`, and `c_quad = -c`.
"""
struct QuadraticTPC <: AbstractTPC
    c::Float64
    Tmin::Float64
    Tmax::Float64
    function QuadraticTPC(c::Real, Tmin::Real, Tmax::Real)
        cf, tmin, tmax = Float64(c), Float64(Tmin), Float64(Tmax)
        (isfinite(cf) && cf > 0.0) ||
            throw(
            ThermalDomainError(
                "scale c must be finite and positive, got $c";
                parameter = :c
            )
        )
        (isfinite(tmin) && isfinite(tmax) && tmax > tmin) ||
            throw(
            ThermalDomainError(
                "require finite Tmax > Tmin, got Tmin=$Tmin, Tmax=$Tmax";
                parameter = :Tmax
            )
        )
        return new(cf, tmin, tmax)
    end
end

QuadraticTPC(; c::Real, Tmin::Real, Tmax::Real) = QuadraticTPC(c, Tmin, Tmax)

"""
    GaussianTPC(rmax, Topt, width)

Symmetric Gaussian thermal performance curve (Lynch & Gabriel 1987; `rTPC::gaussian_1987`):

```math
r(T) = r_{\\max} \\exp\\!\\left(-\\frac{1}{2}\\left(\\frac{T - T_{\\text{opt}}}{\\text{width}}\\right)^2\\right).
```
"""
struct GaussianTPC <: AbstractTPC
    rmax::Float64
    Topt::Float64
    width::Float64
    function GaussianTPC(rmax::Real, Topt::Real, width::Real)
        rf, topt, wf = Float64(rmax), Float64(Topt), Float64(width)
        (isfinite(rf) && rf > 0.0) ||
            throw(
            ThermalDomainError(
                "rmax must be finite and positive, got $rmax";
                parameter = :rmax
            )
        )
        isfinite(topt) ||
            throw(ThermalDomainError("Topt must be finite, got $Topt"; parameter = :Topt))
        (isfinite(wf) && wf > 0.0) ||
            throw(
            ThermalDomainError(
                "width must be finite and positive, got $width";
                parameter = :width
            )
        )
        return new(rf, topt, wf)
    end
end

GaussianTPC(; rmax::Real, Topt::Real, width::Real) = GaussianTPC(rmax, Topt, width)

"""
    SharpeSchoolfieldTPC(r_ref, E, Eh, Th, Tref; boltzmann = 8.62e-5)

Sharpe–Schoolfield (1981) Boltzmann–Arrhenius thermal performance curve with
high-temperature enzyme inactivation (`rTPC::sharpeschoolhigh_1981`, Padfield et al. 2021):

```math
r(T) = \\frac{r_{\\text{ref}} \\exp\\!\\left(\\frac{E}{k_B}\\left(\\frac{1}{T_{\\text{ref}} + 273.15} - \\frac{1}{T + 273.15}\\right)\\right)}
             {1 + \\exp\\!\\left(\\frac{E_h}{k_B}\\left(\\frac{1}{T_h + 273.15} - \\frac{1}{T + 273.15}\\right)\\right)}.
```

Requires `Eh > E > 0` so that the curve is strictly unimodal with a unique finite optimum
`Topt`. Default `boltzmann = 8.62e-5` eV K⁻¹ matches `rTPC 1.1.0` (`sharpeschoolhigh_1981`).
"""
struct SharpeSchoolfieldTPC <: AbstractTPC
    r_ref::Float64
    E::Float64
    Eh::Float64
    Th::Float64
    Tref::Float64
    boltzmann::Float64
    function SharpeSchoolfieldTPC(
            r_ref::Real, E::Real, Eh::Real, Th::Real, Tref::Real;
            boltzmann::Real = _RTPC_BOLTZMANN_EV
        )
        rf, ef, ehf = Float64(r_ref), Float64(E), Float64(Eh)
        thf, treff, kbf = Float64(Th), Float64(Tref), Float64(boltzmann)
        (isfinite(rf) && rf > 0.0) ||
            throw(
            ThermalDomainError(
                "r_ref must be finite and positive, got $r_ref";
                parameter = :r_ref
            )
        )
        (isfinite(ef) && ef > 0.0) ||
            throw(
            ThermalDomainError(
                "activation energy E must be finite and positive, got $E";
                parameter = :E
            )
        )
        (isfinite(ehf) && ehf > ef) ||
            throw(
            ThermalDomainError(
                "deactivation energy Eh must exceed E ($ef), got $Eh";
                parameter = :Eh
            )
        )
        (isfinite(thf) && thf > -_KELVIN_OFFSET) ||
            throw(ThermalDomainError("Th must exceed -273.15 °C, got $Th"; parameter = :Th))
        (isfinite(treff) && treff > -_KELVIN_OFFSET) ||
            throw(
            ThermalDomainError(
                "Tref must exceed -273.15 °C, got $Tref";
                parameter = :Tref
            )
        )
        (isfinite(kbf) && kbf > 0.0) ||
            throw(
            ThermalDomainError(
                "boltzmann constant must be positive, got $boltzmann";
                parameter = :boltzmann
            )
        )
        return new(rf, ef, ehf, thf, treff, kbf)
    end
end

function SharpeSchoolfieldTPC(;
        r_ref::Real, E::Real, Eh::Real, Th::Real, Tref::Real,
        boltzmann::Real = _RTPC_BOLTZMANN_EV
    )
    return SharpeSchoolfieldTPC(r_ref, E, Eh, Th, Tref; boltzmann)
end

"""
    evaluate_tpc(tpc::AbstractTPC, T::Real)
    evaluate_tpc(tpc::AbstractTPC, Ts::AbstractVector{<:Real}) -> Vector{Float64}

Evaluate thermal performance curve `tpc` at temperature `T` (°C) or elementwise across a
vector of temperatures `Ts`. Compatible with `ForwardDiff.Dual` numbers on the smooth
interior.
"""
function evaluate_tpc(tpc::BriereTPC, T::Real)
    Tf = float(T)
    if Tf <= tpc.Tmin || Tf >= tpc.Tmax || Tf <= zero(Tf)
        return zero(Tf)
    end
    return tpc.c * Tf * (Tf - tpc.Tmin) * (tpc.Tmax - Tf)^(1.0 / tpc.m)
end

function evaluate_tpc(tpc::QuadraticTPC, T::Real)
    Tf = float(T)
    if Tf <= tpc.Tmin || Tf >= tpc.Tmax
        return zero(Tf)
    end
    return tpc.c * (Tf - tpc.Tmin) * (tpc.Tmax - Tf)
end

function evaluate_tpc(tpc::GaussianTPC, T::Real)
    Tf = float(T)
    z = (Tf - tpc.Topt) / tpc.width
    return tpc.rmax * exp(-0.5 * z * z)
end

function evaluate_tpc(tpc::SharpeSchoolfieldTPC, T::Real)
    Tf = float(T)
    Tk = Tf + _KELVIN_OFFSET
    Tk > zero(Tk) ||
        throw(
        ThermalDomainError(
            "temperature T must exceed -273.15 °C, got $T";
            parameter = :T
        )
    )
    Tref_k = tpc.Tref + _KELVIN_OFFSET
    Th_k = tpc.Th + _KELVIN_OFFSET
    inv_k = 1.0 / tpc.boltzmann
    a_exp = (tpc.E * inv_k) * (1.0 / Tref_k - 1.0 / Tk)
    h_exp = (tpc.Eh * inv_k) * (1.0 / Th_k - 1.0 / Tk)
    # Numerically stable evaluation even for large positive h_exp
    if h_exp > 50.0
        return tpc.r_ref * exp(a_exp - h_exp) / (exp(-h_exp) + one(Tf))
    end
    return tpc.r_ref * exp(a_exp) / (one(Tf) + exp(h_exp))
end

function evaluate_tpc(tpc::AbstractTPC, Ts::AbstractVector{<:Real})
    return Float64[Float64(evaluate_tpc(tpc, T)) for T in Ts]
end

"""
    tpc_derivative(tpc::AbstractTPC, T::Real) -> Float64

Compute the exact thermal slope `dr/dT` of `tpc` at temperature `T` (°C) via
`ForwardDiff.derivative` (positive on the warming flank below `Topt`, zero at `Topt`,
negative on the supra-optimal flank above `Topt`).
"""
function tpc_derivative(tpc::AbstractTPC, T::Real)
    return Float64(ForwardDiff.derivative(tpc, Float64(T)))
end

"""
    tpc_optimum(tpc::AbstractTPC) -> NamedTuple

Return the exact analytical thermal optimum `(; Topt, rmax)` of `tpc`, where `Topt` (°C) is
the unique interior maximiser and `rmax = evaluate_tpc(tpc, Topt)`.
"""
function tpc_optimum(tpc::BriereTPC)
    m = tpc.m
    tmin = tpc.Tmin
    tmax = tpc.Tmax
    A = 2.0 * m + 1.0
    B = 2.0 * m * tmax + (m + 1.0) * tmin
    C = m * tmin * tmax
    disc = max(0.0, B * B - 4.0 * A * C)
    Topt = (B + sqrt(disc)) / (2.0 * A)
    return (; Topt, rmax = Float64(evaluate_tpc(tpc, Topt)))
end

function tpc_optimum(tpc::QuadraticTPC)
    Topt = 0.5 * (tpc.Tmin + tpc.Tmax)
    return (; Topt, rmax = Float64(evaluate_tpc(tpc, Topt)))
end

function tpc_optimum(tpc::GaussianTPC)
    return (; Topt = tpc.Topt, rmax = tpc.rmax)
end

function tpc_optimum(tpc::SharpeSchoolfieldTPC)
    Th_k = tpc.Th + _KELVIN_OFFSET
    inv_Topt_k = 1.0 / Th_k + (tpc.boltzmann / tpc.Eh) * log(tpc.Eh / tpc.E - 1.0)
    Topt = 1.0 / inv_Topt_k - _KELVIN_OFFSET
    return (; Topt, rmax = Float64(evaluate_tpc(tpc, Topt)))
end

function _bisect_monotone(
        f, lo::Float64, hi::Float64, target::Float64, increasing::Bool;
        tol::Float64 = 1.0e-11, max_iter::Int = 100
    )
    a = lo
    b = hi
    for _ in 1:max_iter
        mid = 0.5 * (a + b)
        val = Float64(f(mid))
        if abs(b - a) <= tol * (1.0 + abs(mid))
            return mid
        end
        if increasing
            if val < target
                a = mid
            else
                b = mid
            end
        else
            if val > target
                a = mid
            else
                b = mid
            end
        end
    end
    return 0.5 * (a + b)
end

"""
    tpc_thermal_breadth(tpc::AbstractTPC; fraction = 0.5, tol = 1e-10) -> NamedTuple

Compute the thermal performance breadth at `fraction ∈ (0, 1)` of peak performance `rmax`
(default `0.5`, full width at half maximum). Returns `(; fraction, Tlow, Thigh, breadth,
Topt, rmax)` where `evaluate_tpc(tpc, T) >= fraction * rmax` for `T ∈ [Tlow, Thigh]` and
`breadth = Thigh - Tlow`.
"""
function tpc_thermal_breadth(tpc::QuadraticTPC; fraction::Real = 0.5, tol::Real = 1.0e-10)
    _ = tol
    f = Float64(fraction)
    (0.0 < f < 1.0) ||
        throw(
        ThermalDomainError(
            "fraction must lie strictly in (0, 1), got $fraction";
            parameter = :fraction
        )
    )
    opt = tpc_optimum(tpc)
    half_w = 0.5 * (tpc.Tmax - tpc.Tmin) * sqrt(1.0 - f)
    Tlow = opt.Topt - half_w
    Thigh = opt.Topt + half_w
    return (; fraction = f, Tlow, Thigh, breadth = Thigh - Tlow, opt.Topt, opt.rmax)
end

function tpc_thermal_breadth(tpc::GaussianTPC; fraction::Real = 0.5, tol::Real = 1.0e-10)
    _ = tol
    f = Float64(fraction)
    (0.0 < f < 1.0) ||
        throw(
        ThermalDomainError(
            "fraction must lie strictly in (0, 1), got $fraction";
            parameter = :fraction
        )
    )
    half_w = tpc.width * sqrt(-2.0 * log(f))
    Tlow = tpc.Topt - half_w
    Thigh = tpc.Topt + half_w
    return (; fraction = f, Tlow, Thigh, breadth = Thigh - Tlow, Topt = tpc.Topt, rmax = tpc.rmax)
end

function tpc_thermal_breadth(tpc::BriereTPC; fraction::Real = 0.5, tol::Real = 1.0e-10)
    f = Float64(fraction)
    (0.0 < f < 1.0) ||
        throw(
        ThermalDomainError(
            "fraction must lie strictly in (0, 1), got $fraction";
            parameter = :fraction
        )
    )
    opt = tpc_optimum(tpc)
    target = f * opt.rmax
    lo_bound = max(0.0, tpc.Tmin)
    Tlow = _bisect_monotone(tpc, lo_bound, opt.Topt, target, true; tol = Float64(tol))
    Thigh = _bisect_monotone(tpc, opt.Topt, tpc.Tmax, target, false; tol = Float64(tol))
    return (; fraction = f, Tlow, Thigh, breadth = Thigh - Tlow, opt.Topt, opt.rmax)
end

function tpc_thermal_breadth(tpc::SharpeSchoolfieldTPC; fraction::Real = 0.5, tol::Real = 1.0e-10)
    f = Float64(fraction)
    (0.0 < f < 1.0) ||
        throw(
        ThermalDomainError(
            "fraction must lie strictly in (0, 1), got $fraction";
            parameter = :fraction
        )
    )
    opt = tpc_optimum(tpc)
    target = f * opt.rmax
    # Bracket below Topt (bounded above -273.14 °C)
    lo = opt.Topt - 5.0
    step = 5.0
    while lo > -270.0 && evaluate_tpc(tpc, lo) > target
        step *= 2.0
        lo = max(-270.0, opt.Topt - step)
    end
    # Bracket above Topt
    hi = opt.Topt + 5.0
    step_hi = 5.0
    while hi < 500.0 && evaluate_tpc(tpc, hi) > target
        step_hi *= 2.0
        hi = opt.Topt + step_hi
    end
    Tlow = _bisect_monotone(tpc, lo, opt.Topt, target, true; tol = Float64(tol))
    Thigh = _bisect_monotone(tpc, opt.Topt, hi, target, false; tol = Float64(tol))
    return (; fraction = f, Tlow, Thigh, breadth = Thigh - Tlow, opt.Topt, opt.rmax)
end

# ------------------------------------------------------------------------------
# Climate-driven thermal R0(T) curves (Mordecai et al. 2013, 2017)
# ------------------------------------------------------------------------------

"""
    ThermalR0Curve

Immutable summary of a climate-driven thermal basic reproduction number curve `R_0(T)`
evaluated across `temperatures` (°C).

Fields:
- `temperatures::Vector{Float64}`: temperature grid (°C).
- `r0::Vector{Float64}`: `R_0(T)` values on `temperatures`.
- `relative_r0::Vector{Float64}`: `R_0(T) / r0_max` normalised to `[0, 1]`.
- `Topt::Float64`: refined temperature (°C) maximising `R_0(T)`.
- `r0_max::Float64`: maximum `R_0(Topt)`.
- `Tmin_persistence::Float64`: lower persistence limit where `R_0(T) = 1` (`NaN` if never `>= 1`).
- `Tmax_persistence::Float64`: upper persistence limit where `R_0(T) = 1` (`NaN` if never `>= 1`).
- `Tmin_positive::Float64`: lowest grid temperature with `R_0(T) > 0` (`NaN` if identically 0).
- `Tmax_positive::Float64`: highest grid temperature with `R_0(T) > 0` (`NaN` if identically 0).
- `breadth_half_max::Float64`: temperature span (°C) with `R_0(T) >= 0.5 * r0_max`.
"""
struct ThermalR0Curve
    temperatures::Vector{Float64}
    r0::Vector{Float64}
    relative_r0::Vector{Float64}
    Topt::Float64
    r0_max::Float64
    Tmin_persistence::Float64
    Tmax_persistence::Float64
    Tmin_positive::Float64
    Tmax_positive::Float64
    breadth_half_max::Float64
end

_eval_trait(x::Real, ::Float64) = Float64(x)
_eval_trait(x::AbstractTPC, T::Float64) = Float64(evaluate_tpc(x, T))
_eval_trait(x, T::Float64) = Float64(x(T))

function _golden_section_max(
        f, a::Float64, b::Float64; tol::Float64 = 1.0e-9,
        max_iter::Int = 100
    )
    gr = 0.5 * (sqrt(5.0) - 1.0)
    lo = a
    hi = b
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = Float64(f(c))
    fd = Float64(f(d))
    for _ in 1:max_iter
        abs(hi - lo) <= tol * (1.0 + abs(lo) + abs(hi)) && break
        if fc < fd
            lo = c
            c = d
            fc = fd
            d = lo + gr * (hi - lo)
            fd = Float64(f(d))
        else
            hi = d
            d = c
            fd = fc
            c = hi - gr * (hi - lo)
            fc = Float64(f(c))
        end
    end
    xstar = 0.5 * (lo + hi)
    return xstar, Float64(f(xstar))
end

function _find_threshold_crossings(
        r0_fn, Ts::Vector{Float64}, vals::Vector{Float64},
        threshold::Float64, Topt::Float64, r0_max::Float64
    )
    if r0_max < threshold
        return NaN, NaN
    end
    # Lower crossing: scan left from peak
    idx_peak = argmax(vals)
    Tlow = Ts[1]
    if vals[1] < threshold
        k = idx_peak
        while k > 1 && vals[k] >= threshold
            k -= 1
        end
        Tlow = _bisect_monotone(r0_fn, Ts[k], min(Topt, Ts[k + 1]), threshold, true)
    end
    # Upper crossing: scan right from peak
    Thigh = Ts[end]
    if vals[end] < threshold
        k = idx_peak
        while k < length(Ts) && vals[k] >= threshold
            k += 1
        end
        Thigh = _bisect_monotone(r0_fn, max(Topt, Ts[k - 1]), Ts[k], threshold, false)
    end
    return Tlow, Thigh
end

struct _MordecaiR0Callable{FA, FBC, FPDR, FMU, FLF, FEFD, FPEA, FMDR}
    a::FA
    bc::FBC
    pdr::FPDR
    mu_v::FMU
    lifespan::FLF
    EFD::FEFD
    pEA::FPEA
    MDR::FMDR
    m_ratio::Float64
    r_h::Float64
    density_scale::Float64
    sqrt_convention::Bool
end

function (fn::_MordecaiR0Callable)(T::Real)
    Tf = Float64(T)
    a_val = _eval_trait(fn.a, Tf)
    bc_val = _eval_trait(fn.bc, Tf)
    pdr_val = _eval_trait(fn.pdr, Tf)
    (a_val > 0.0 && bc_val > 0.0 && pdr_val > 0.0) || return 0.0

    mu_val = if fn.lifespan !== nothing
        lf = _eval_trait(fn.lifespan, Tf)
        lf > 0.0 ? (1.0 / lf) : Inf
    else
        _eval_trait(fn.mu_v, Tf)
    end
    (isfinite(mu_val) && mu_val > 0.0) || return 0.0

    eip_surv = exp(-mu_val / pdr_val)
    eip_surv > 0.0 || return 0.0

    m_eff = if fn.EFD !== nothing && fn.pEA !== nothing && fn.MDR !== nothing
        efd = _eval_trait(fn.EFD, Tf)
        pea = _eval_trait(fn.pEA, Tf)
        mdr = _eval_trait(fn.MDR, Tf)
        (efd > 0.0 && pea > 0.0 && mdr > 0.0) || return 0.0
        fn.density_scale * (efd * pea * mdr) / (mu_val * mu_val)
    else
        fn.m_ratio
    end
    m_eff > 0.0 || return 0.0

    r0_sq = (a_val * a_val * bc_val * eip_surv * m_eff) / (fn.r_h * mu_val)
    r0_sq > 0.0 || return 0.0
    return fn.sqrt_convention ? sqrt(r0_sq) : r0_sq
end

"""
    thermal_r0_curve(r0_fn::Function, temperatures::AbstractVector{<:Real}) -> ThermalR0Curve
    thermal_r0_curve(temperatures::AbstractVector{<:Real};
                     a, bc, pdr, mu_v = nothing, lifespan = nothing,
                     m_ratio = 1.0, EFD = nothing, pEA = nothing, MDR = nothing,
                     density_scale = 1.0, r_h = 0.14,
                     generation_convention = :next_generation) -> ThermalR0Curve

Compute a climate-driven thermal basic reproduction number curve `R_0(T)` across
`temperatures` (°C) with golden-section refinement of `Topt` and exact bisection of the
thermal persistence limits `R_0(T) = 1` (Mordecai et al. 2013, 2017).

In the keyword form, each vector/pathogen trait may be an [`AbstractTPC`](@ref), a callable
`T -> Real`, or a constant `Real`:
- `a`: biting rate `a(T)` (day⁻¹).
- `bc`: vector competence `b(T) c(T)` (dimensionless).
- `pdr`: parasite/pathogen development rate `1 / EIP(T)` (day⁻¹).
- `mu_v` (or `lifespan = 1 / mu_v`): adult vector mortality rate (day⁻¹) or lifespan (day).
- Either fixed vector-to-host ratio `m_ratio` (`M / H`), or Mordecai dynamic mosquito
  abundance `M(T) / H = density_scale * EFD(T) * pEA(T) * MDR(T) / mu_v(T)^2` when `EFD`,
  `pEA`, and `MDR` are all supplied.
- `r_h`: host recovery rate (day⁻¹).
- `generation_convention`: `:next_generation` (default, geometric mean `sqrt(R0_cycle)`
  matching Diekmann NGM and Mordecai et al. 2013/2017) or `:cycle` (`R0_cycle`).
"""
function thermal_r0_curve(r0_fn, temperatures::AbstractVector{<:Real})
    length(temperatures) >= 3 ||
        throw(
        ThermalDomainError(
            "temperatures must contain at least 3 points";
            parameter = :temperatures
        )
    )
    Ts = Float64.(temperatures)
    all(isfinite, Ts) ||
        throw(
        ThermalDomainError(
            "temperatures must all be finite";
            parameter = :temperatures
        )
    )
    issorted(Ts; lt = (<=)) ||
        throw(
        ThermalDomainError(
            "temperatures must be strictly increasing";
            parameter = :temperatures
        )
    )

    vals = Float64[max(0.0, Float64(r0_fn(T))) for T in Ts]
    idx_max = argmax(vals)
    r0_max = vals[idx_max]
    Topt = Ts[idx_max]

    if r0_max > 0.0 && 1 < idx_max < length(Ts)
        Topt_ref, r0_ref = _golden_section_max(r0_fn, Ts[idx_max - 1], Ts[idx_max + 1])
        if r0_ref >= r0_max
            Topt = Topt_ref
            r0_max = r0_ref
        end
    end

    rel = r0_max > 0.0 ? (vals ./ r0_max) : zeros(Float64, length(vals))
    Tmin_p, Tmax_p = _find_threshold_crossings(r0_fn, Ts, vals, 1.0, Topt, r0_max)
    half_lo, half_hi = _find_threshold_crossings(
        r0_fn, Ts, vals, 0.5 * r0_max, Topt,
        r0_max
    )
    breadth = (r0_max > 0.0 && isfinite(half_lo) && isfinite(half_hi)) ?
        (half_hi - half_lo) : 0.0

    pos_idx = findall(>(0.0), vals)
    Tmin_pos = isempty(pos_idx) ? NaN : Ts[first(pos_idx)]
    Tmax_pos = isempty(pos_idx) ? NaN : Ts[last(pos_idx)]

    return ThermalR0Curve(
        Ts, vals, rel, Topt, r0_max, Tmin_p, Tmax_p, Tmin_pos, Tmax_pos,
        breadth
    )
end

function thermal_r0_curve(
        temperatures::AbstractVector{<:Real};
        a,
        bc,
        pdr,
        mu_v = nothing,
        lifespan = nothing,
        m_ratio::Real = 1.0,
        EFD = nothing,
        pEA = nothing,
        MDR = nothing,
        density_scale::Real = 1.0,
        r_h::Real = 0.14,
        generation_convention::Symbol = :next_generation
    )
    (mu_v !== nothing || lifespan !== nothing) ||
        throw(ThermalDomainError("provide either `mu_v` or `lifespan`"; parameter = :mu_v))
    (isfinite(Float64(r_h)) && Float64(r_h) > 0.0) ||
        throw(
        ThermalDomainError(
            "host recovery rate r_h must be positive, got $r_h";
            parameter = :r_h
        )
    )
    (isfinite(Float64(m_ratio)) && Float64(m_ratio) > 0.0) ||
        throw(
        ThermalDomainError(
            "m_ratio must be positive, got $m_ratio";
            parameter = :m_ratio
        )
    )
    (isfinite(Float64(density_scale)) && Float64(density_scale) > 0.0) ||
        throw(
        ThermalDomainError(
            "density_scale must be positive, got $density_scale";
            parameter = :density_scale
        )
    )
    generation_convention in (:next_generation, :cycle) ||
        throw(ArgumentError("generation_convention must be :next_generation or :cycle, got :$generation_convention"))

    fn = _MordecaiR0Callable(
        a, bc, pdr, mu_v, lifespan, EFD, pEA, MDR, Float64(m_ratio),
        Float64(r_h), Float64(density_scale),
        generation_convention === :next_generation
    )
    return thermal_r0_curve(fn, temperatures)
end

# ------------------------------------------------------------------------------
# Pathogen-vs-probiotic thermal mismatch & thermal refuge analysis
# ------------------------------------------------------------------------------

struct _ThermalMarginCallable{FP, FB}
    pathogen_tpc::FP
    probiotic_tpc::FB
    path_scale::Float64
    prob_scale::Float64
end

function (fn::_ThermalMarginCallable)(T::Real)
    Tf = Float64(T)
    p_path = max(0.0, Float64(_eval_trait(fn.pathogen_tpc, Tf)))
    p_prob = max(0.0, Float64(_eval_trait(fn.probiotic_tpc, Tf)))
    return p_prob * fn.prob_scale - p_path * fn.path_scale
end

function _tpc_peak_info(tpc::AbstractTPC, ::AbstractVector{Float64})
    opt = tpc_optimum(tpc)
    return opt.Topt, opt.rmax
end

function _tpc_peak_info(tpc, Ts::AbstractVector{Float64})
    vals = Float64[max(0.0, Float64(_eval_trait(tpc, T))) for T in Ts]
    idx = argmax(vals)
    return Ts[idx], vals[idx]
end

"""
    thermal_mismatch(pathogen_tpc, probiotic_tpc, T::Real;
                     normalize = true,
                     pathogen_rmax = nothing,
                     probiotic_rmax = nothing) -> NamedTuple

Quantify pathogen-versus-probiotic thermal performance mismatch at temperature `T` (°C)
for thermal performance curves `pathogen_tpc` and `probiotic_tpc` (each an
[`AbstractTPC`](@ref) or callable `T -> Real`), capturing cold- or warm-temperature
thermal refuges where a pathogen outperforms a protective skin or gut probiotic (for
example cold-adapted *Batrachochytrium salamandrivorans* at ~12.4 °C versus mesophilic
amphibian skin probiotics).

Returns a `NamedTuple` with fields:
- `temperature::Float64`: evaluation temperature `T` (°C).
- `pathogen_performance::Float64`: raw pathogen performance `r_path(T) >= 0`.
- `probiotic_performance::Float64`: raw probiotic performance `r_prob(T) >= 0`.
- `relative_pathogen::Float64`: peak-normalised pathogen performance `r_path(T) / r_path_max`.
- `relative_probiotic::Float64`: peak-normalised probiotic performance `r_prob(T) / r_prob_max`.
- `advantage::Float64`: raw probiotic minus pathogen performance `r_prob(T) - r_path(T)`.
- `relative_margin::Float64`: normalised margin `relative_probiotic - relative_pathogen`.
- `mismatch_index::Float64`: bounded index in `[-1, 1]` equal to
  `(b - a) / (b + a)` (using normalised performances when `normalize = true`, or raw
  performances when `normalize = false`); `+1` indicates pure probiotic advantage, `-1`
  indicates an unopposed pathogen thermal refuge, and `0` indicates thermal parity.
- `performance_ratio::Float64`: raw ratio `r_prob(T) / r_path(T)` (`Inf` when `r_path == 0`
  and `r_prob > 0`; `1.0` when both are `0`).
- `pathogen_refuge::Bool`: `true` when the pathogen strictly outperforms the probiotic at
  `T` (on the normalised scale if `normalize = true`, or raw scale if `normalize = false`).
"""
function thermal_mismatch(
        pathogen_tpc, probiotic_tpc, T::Real;
        normalize::Bool = true,
        pathogen_rmax::Union{Nothing, Real} = nothing,
        probiotic_rmax::Union{Nothing, Real} = nothing
    )
    Tf = Float64(T)
    isfinite(Tf) ||
        throw(ThermalDomainError("temperature T must be finite, got $T"; parameter = :T))
    p_path = max(0.0, Float64(_eval_trait(pathogen_tpc, Tf)))
    p_prob = max(0.0, Float64(_eval_trait(probiotic_tpc, Tf)))

    rmax_path = if pathogen_rmax !== nothing
        v = Float64(pathogen_rmax)
        (isfinite(v) && v > 0.0) ||
            throw(
            ThermalDomainError(
                "pathogen_rmax must be finite and positive, got $pathogen_rmax";
                parameter = :pathogen_rmax
            )
        )
        v
    elseif pathogen_tpc isa AbstractTPC
        tpc_optimum(pathogen_tpc).rmax
    else
        1.0
    end

    rmax_prob = if probiotic_rmax !== nothing
        v = Float64(probiotic_rmax)
        (isfinite(v) && v > 0.0) ||
            throw(
            ThermalDomainError(
                "probiotic_rmax must be finite and positive, got $probiotic_rmax";
                parameter = :probiotic_rmax
            )
        )
        v
    elseif probiotic_tpc isa AbstractTPC
        tpc_optimum(probiotic_tpc).rmax
    else
        1.0
    end

    rel_path = rmax_path > 0.0 ? (p_path / rmax_path) : 0.0
    rel_prob = rmax_prob > 0.0 ? (p_prob / rmax_prob) : 0.0
    adv = p_prob - p_path
    rel_margin = rel_prob - rel_path

    a_cmp = normalize ? rel_path : p_path
    b_cmp = normalize ? rel_prob : p_prob
    denom = a_cmp + b_cmp
    idx = denom > 0.0 ? ((b_cmp - a_cmp) / denom) : 0.0
    ratio = p_path > 0.0 ? (p_prob / p_path) : (p_prob > 0.0 ? Inf : 1.0)
    refuge = (a_cmp > b_cmp + 1.0e-15) && (a_cmp > 0.0)

    return (;
        temperature = Tf,
        pathogen_performance = p_path,
        probiotic_performance = p_prob,
        relative_pathogen = rel_path,
        relative_probiotic = rel_prob,
        advantage = adv,
        relative_margin = rel_margin,
        mismatch_index = idx,
        performance_ratio = ratio,
        pathogen_refuge = refuge,
    )
end

"""
    thermal_mismatch_curve(pathogen_tpc, probiotic_tpc, Ts::AbstractVector{<:Real};
                           normalize = true) -> NamedTuple

Evaluate [`thermal_mismatch`](@ref) across a strictly increasing temperature grid `Ts` (°C)
and identify contiguous pathogen thermal-refuge windows where the pathogen outperforms the
probiotic.

Returns a `NamedTuple` with fields:
- `temperatures::Vector{Float64}`: temperature grid (°C).
- `pathogen_performance::Vector{Float64}`: raw pathogen TPC values.
- `probiotic_performance::Vector{Float64}`: raw probiotic TPC values.
- `relative_pathogen::Vector{Float64}`: peak-normalised pathogen performance in `[0, 1]`.
- `relative_probiotic::Vector{Float64}`: peak-normalised probiotic performance in `[0, 1]`.
- `advantage::Vector{Float64}`: raw `probiotic_performance - pathogen_performance`.
- `relative_margin::Vector{Float64}`: `relative_probiotic - relative_pathogen`.
- `mismatch_index::Vector{Float64}`: bounded mismatch index in `[-1, 1]`.
- `performance_ratio::Vector{Float64}`: raw `probiotic / pathogen` ratio.
- `pathogen_refuge_mask::BitVector`: `true` at temperatures where pathogen outperforms probiotic.
- `refuge_windows::Vector{Tuple{Float64,Float64}}`: contiguous `(T_low, T_high)` thermal
  refuge intervals with bisected crossover boundaries.
- `cold_refuge::Union{Nothing,Tuple{Float64,Float64}}`: pathogen refuge window below the
  probiotic optimum `probiotic_Topt` (or `nothing` if absent).
- `warm_refuge::Union{Nothing,Tuple{Float64,Float64}}`: pathogen refuge window above
  `probiotic_Topt` (or `nothing` if absent).
- `crossover_temperatures::Vector{Float64}`: bisected thermal-parity temperatures where
  probiotic and pathogen performance intersect.
- `pathogen_Topt::Float64`: pathogen thermal optimum (°C).
- `probiotic_Topt::Float64`: probiotic thermal optimum (°C).
- `topt_shift::Float64`: `probiotic_Topt - pathogen_Topt` (°C; positive when the pathogen
  is colder-adapted than the probiotic).
- `refuge_fraction::Float64`: fraction of the evaluated temperature span occupied by
  pathogen thermal-refuge windows.
"""
function thermal_mismatch_curve(
        pathogen_tpc, probiotic_tpc,
        Ts::AbstractVector{<:Real};
        normalize::Bool = true
    )
    length(Ts) >= 3 ||
        throw(
        ThermalDomainError(
            "Ts must contain at least 3 temperature points";
            parameter = :Ts
        )
    )
    temps = Float64.(Ts)
    all(isfinite, temps) ||
        throw(ThermalDomainError("Ts must all be finite"; parameter = :Ts))
    issorted(temps; lt = (<=)) ||
        throw(ThermalDomainError("Ts must be strictly increasing"; parameter = :Ts))

    path_topt, path_rmax = _tpc_peak_info(pathogen_tpc, temps)
    prob_topt, prob_rmax = _tpc_peak_info(probiotic_tpc, temps)
    p_rmax = path_rmax > 0.0 ? path_rmax : 1.0
    b_rmax = prob_rmax > 0.0 ? prob_rmax : 1.0

    n = length(temps)
    path_perf = Vector{Float64}(undef, n)
    prob_perf = Vector{Float64}(undef, n)
    rel_path = Vector{Float64}(undef, n)
    rel_prob = Vector{Float64}(undef, n)
    adv = Vector{Float64}(undef, n)
    rel_m = Vector{Float64}(undef, n)
    idx_v = Vector{Float64}(undef, n)
    ratio_v = Vector{Float64}(undef, n)
    refuge_mask = falses(n)
    active_margin = Vector{Float64}(undef, n)

    for k in 1:n
        pt = thermal_mismatch(
            pathogen_tpc, probiotic_tpc, temps[k];
            normalize, pathogen_rmax = p_rmax, probiotic_rmax = b_rmax
        )
        path_perf[k] = pt.pathogen_performance
        prob_perf[k] = pt.probiotic_performance
        rel_path[k] = pt.relative_pathogen
        rel_prob[k] = pt.relative_probiotic
        adv[k] = pt.advantage
        rel_m[k] = pt.relative_margin
        idx_v[k] = pt.mismatch_index
        ratio_v[k] = pt.performance_ratio
        refuge_mask[k] = pt.pathogen_refuge
        active_margin[k] = normalize ? pt.relative_margin : pt.advantage
    end

    margin_fn = _ThermalMarginCallable(
        pathogen_tpc, probiotic_tpc,
        normalize ? (1.0 / p_rmax) : 1.0,
        normalize ? (1.0 / b_rmax) : 1.0
    )

    crossovers = Float64[]
    for k in 1:(n - 1)
        m1 = active_margin[k]
        m2 = active_margin[k + 1]
        if m1 < -1.0e-15 && m2 > 1.0e-15
            push!(
                crossovers,
                _bisect_monotone(margin_fn, temps[k], temps[k + 1], 0.0, true)
            )
        elseif m1 > 1.0e-15 && m2 < -1.0e-15
            push!(
                crossovers,
                _bisect_monotone(margin_fn, temps[k], temps[k + 1], 0.0, false)
            )
        end
    end

    refuge_windows = Tuple{Float64, Float64}[]
    k = 1
    while k <= n
        if refuge_mask[k]
            k_lo = k
            while k < n && refuge_mask[k + 1]
                k += 1
            end
            k_hi = k
            w_lo = if k_lo > 1 && active_margin[k_lo - 1] > 1.0e-15
                _bisect_monotone(margin_fn, temps[k_lo - 1], temps[k_lo], 0.0, false)
            else
                temps[k_lo]
            end
            w_hi = if k_hi < n && active_margin[k_hi + 1] > 1.0e-15
                _bisect_monotone(margin_fn, temps[k_hi], temps[k_hi + 1], 0.0, true)
            else
                temps[k_hi]
            end
            push!(refuge_windows, (w_lo, w_hi))
        end
        k += 1
    end

    t_ref = isfinite(prob_topt) ? prob_topt : 0.5 * (temps[1] + temps[end])
    cold_refuge = nothing
    warm_refuge = nothing
    for w in refuge_windows
        mid = 0.5 * (w[1] + w[2])
        if mid < t_ref
            if cold_refuge === nothing || (w[2] - w[1]) > (cold_refuge[2] - cold_refuge[1])
                cold_refuge = w
            end
        else
            if warm_refuge === nothing || (w[2] - w[1]) > (warm_refuge[2] - warm_refuge[1])
                warm_refuge = w
            end
        end
    end

    span = temps[end] - temps[1]
    ref_width = isempty(refuge_windows) ? 0.0 : sum(w[2] - w[1] for w in refuge_windows)
    ref_frac = span > 0.0 ? clamp(ref_width / span, 0.0, 1.0) : 0.0

    return (;
        temperatures = temps,
        pathogen_performance = path_perf,
        probiotic_performance = prob_perf,
        relative_pathogen = rel_path,
        relative_probiotic = rel_prob,
        advantage = adv,
        relative_margin = rel_m,
        mismatch_index = idx_v,
        performance_ratio = ratio_v,
        pathogen_refuge_mask = refuge_mask,
        refuge_windows = refuge_windows,
        cold_refuge = cold_refuge,
        warm_refuge = warm_refuge,
        crossover_temperatures = crossovers,
        pathogen_Topt = path_topt,
        probiotic_Topt = prob_topt,
        topt_shift = prob_topt - path_topt,
        refuge_fraction = ref_frac,
    )
end
