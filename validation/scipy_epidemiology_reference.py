"""Independent Python (numpy / scipy) cross-validation fixture generator for
WildlifeEpidemiology.jl.

Computes exact reference values for:
1. Next-Generation Matrix K = F V^{-1}, R0, Perron eigenvectors, elasticity, and
   Roberts & Heesterbeek (2003) type-reproduction numbers T_i & p_c.
2. Bacaër & Guernaoui (2006) / Wang & Zhao (2008) seasonal Floquet R0 via
   scipy.integrate.solve_ivp (DOP853, rtol=1e-12, atol=1e-14) + scipy.optimize.brentq.
3. Mordecai et al. (2013/2017) thermal R0(T) peak Topt, r0_max, and persistence limits.
4. Ross-Macdonald vectorial capacity & R0 (fixed-delay vs exponential EIP) and
   2-pathogen coinfection invasion R_{0, 2|1} (SIS and SIR).
5. Rogan-Gladen (1978) sentinel surveillance likelihood matrix and Bayesian freedom-from-
   disease posterior.

Writes test/fixtures/validation/python_epidemiology_reference.json.
"""

import json
import math
import os
import sys
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom


def spectral_radius(A: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def ngm_reference(F: np.ndarray, V: np.ndarray):
    K = F @ np.linalg.inv(V)
    vals, vecs = np.linalg.eig(K)
    idx = int(np.argmax(np.abs(vals)))
    r0 = float(np.real(vals[idx]))
    w = np.real(vecs[:, idx])
    if np.sum(w) < 0:
        w = -w
    w = w / np.sum(w)

    vals_l, vecs_l = np.linalg.eig(K.T)
    idx_l = int(np.argmax(np.abs(vals_l)))
    v = np.real(vecs_l[:, idx_l])
    if np.dot(v, w) < 0:
        v = -v
    v = v / np.dot(v, w)

    elast = (K / r0) * np.outer(v, w) if r0 > 0 else np.zeros_like(K)
    return {
        "K": K.tolist(),
        "r0": r0,
        "w": w.tolist(),
        "v": v.tolist(),
        "elasticity": elast.tolist(),
    }


def type_reproduction_reference(K: np.ndarray, targets):
    n = K.shape[0]
    p_diag = np.zeros(n)
    for t in targets:
        p_diag[t] = 1.0
    P = np.diag(p_diag)
    I_minus_P = np.diag(1.0 - p_diag)
    Q = I_minus_P @ K
    untargeted_r0 = spectral_radius(Q)
    r0 = spectral_radius(K)
    if untargeted_r0 >= 1.0 - 1e-13:
        return {
            "r0": r0,
            "untargeted_r0": untargeted_r0,
            "controllable": False,
            "T_type": None,
            "p_c": None,
        }
    M = P @ K @ np.linalg.inv(np.eye(n) - Q)
    T_type = spectral_radius(M)
    p_c = max(0.0, 1.0 - 1.0 / T_type) if T_type > 1.0 else 0.0
    return {
        "r0": r0,
        "untargeted_r0": untargeted_r0,
        "controllable": True,
        "T_type": T_type,
        "p_c": p_c,
    }


def seasonal_floquet_reference(F_fn, V_fn, period: float):
    n = F_fn(0.0).shape[0]

    def monodromy(lam: float) -> np.ndarray:
        def rhs(t, y):
            A = (1.0 / lam) * F_fn(t) - V_fn(t)
            Phi = y.reshape((n, n))
            return (A @ Phi).ravel()

        sol = solve_ivp(
            rhs,
            (0.0, period),
            np.eye(n).ravel(),
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        return sol.y[:, -1].reshape((n, n))

    def obj(lam: float) -> float:
        return spectral_radius(monodromy(lam)) - 1.0

    # Bracket
    lo, hi = 0.05, 10.0
    while obj(lo) <= 0.0:
        lo *= 0.5
    while obj(hi) >= 0.0:
        hi *= 2.0
    r0 = float(brentq(obj, lo, hi, xtol=1e-13, rtol=1e-13))
    rho_at_one = spectral_radius(monodromy(1.0))

    # Time average via dense Simpson grid
    grid = np.linspace(0.0, period, 1001)
    F_bar = np.trapezoid([F_fn(t) for t in grid], grid, axis=0) / period
    V_bar = np.trapezoid([V_fn(t) for t in grid], grid, axis=0) / period
    r0_avg = spectral_radius(F_bar @ np.linalg.inv(V_bar))
    return {"r0": r0, "time_averaged_r0": r0_avg, "rho_at_one": rho_at_one}


def main():
    # 1. NGM & Roberts-Heesterbeek (2003) 3-host community
    F3 = np.array(
        [
            [0.36, 0.14, 0.02],
            [0.18, 0.22, 0.04],
            [0.10, 0.08, 0.03],
        ]
    )
    V3 = np.diag([0.25, 0.30, 0.40])
    ngm3 = ngm_reference(F3, V3)
    K3 = np.array(ngm3["K"])

    # Also test a community where untargeted reservoir makes target 3 uncontrollable
    F_unc = np.array([[0.50, 0.10], [0.15, 0.05]])
    V_unc = np.diag([0.25, 0.30])
    K_unc = F_unc @ np.linalg.inv(V_unc)

    # 2-host + environmental pool SIRW NGM (matching R deSolve parameters)
    F_sirw = np.array(
        [
            [0.004 * 100.0, 0.001 * 100.0, 0.0005 * 100.0],
            [0.0015 * 60.0, 0.0008 * 60.0, 0.0003 * 60.0],
            [0.0, 0.0, 0.0],
        ]
    )
    V_sirw = np.array(
        [
            [0.25 + 0.02 + 0.05, 0.0, 0.0],
            [0.0, 0.20 + 0.015 + 0.02, 0.0],
            [-0.8, -0.2, 0.15],
        ]
    )
    ngm_sirw = ngm_reference(F_sirw, V_sirw)

    # 2. Seasonal Floquet R0 (Bacaër & Guernaoui 2006)
    V_vec = np.diag([0.5, 2.0])
    floquet_vec = {}
    for eps, key in ((0.0, "eps_0_0"), (0.5, "eps_0_5"), (0.85, "eps_0_85")):
        F_fn = lambda t, e=eps: np.array(
            [
                [0.0, 1.8 * (1.0 + e * math.cos(2.0 * math.pi * t))],
                [0.9 * (1.0 + e * math.cos(2.0 * math.pi * t)), 0.0],
            ]
        )
        V_fn = lambda t: V_vec
        floquet_vec[key] = seasonal_floquet_reference(F_fn, V_fn, 1.0)

    # Seasonal SEIR with periodic contact rate
    F_seir = lambda t: np.array(
        [[0.0, 12.0 * (1.0 + 0.7 * math.cos(2.0 * math.pi * t))], [0.0, 0.0]]
    )
    V_seir = lambda t: np.array([[6.0, 0.0], [-6.0, 5.0]])
    floquet_seir = seasonal_floquet_reference(F_seir, V_seir, 1.0)

    # 3. Mordecai et al. (2017) Aedes aegypti Dengue/Zika thermal R0(T)
    def briere(T, c, tmin, tmax):
        if T <= tmin or T >= tmax or T <= 0.0:
            return 0.0
        return c * T * (T - tmin) * math.sqrt(tmax - T)

    def quad(T, c, tmin, tmax):
        if T <= tmin or T >= tmax:
            return 0.0
        return c * (T - tmin) * (tmax - T)

    def mordecai_r0(T):
        a = briere(T, 2.02e-4, 13.35, 40.08)
        bc = quad(T, 8.49e-4, 17.05, 35.83)
        pdr = briere(T, 6.65e-5, 10.68, 45.90)
        lf = quad(T, 1.48e-1, 9.16, 37.73)
        efd = briere(T, 8.56e-3, 14.58, 34.61)
        pea = quad(T, 5.99e-3, 13.56, 38.29)
        mdr = briere(T, 7.86e-5, 11.36, 39.17)
        if min(a, bc, pdr, lf, efd, pea, mdr) <= 0.0:
            return 0.0
        mu_v = 1.0 / lf
        eip_surv = math.exp(-mu_v / pdr)
        m_eff = 2.0e-2 * (efd * pea * mdr) / (mu_v * mu_v)
        r0_sq = (a * a * bc * eip_surv * m_eff) / (0.14 * mu_v)
        return math.sqrt(r0_sq)

    res_opt = minimize_scalar(lambda T: -mordecai_r0(T), bounds=(20.0, 35.0),
                              method="bounded", options={"xatol": 1e-12})
    topt_m = float(res_opt.x)
    r0_max_m = float(-res_opt.fun)
    tmin_p = float(brentq(lambda T: mordecai_r0(T) - 1.0, 17.1, topt_m, xtol=1e-12))
    tmax_p = float(brentq(lambda T: mordecai_r0(T) - 1.0, topt_m, 34.6, xtol=1e-12))
    grid_m = [18.0, 22.0, 25.0, 28.0, 29.0, 31.0, 33.0]
    vals_m = [mordecai_r0(T) for T in grid_m]

    # 4. Ross-Macdonald vectorial capacity & multi-host R0
    a_rm, mu_rm, nu_rm, M_rm = 0.30, 0.10, 0.10, 4.0
    H_rm = np.array([1.0, 2.0])
    f_rm = np.array([0.6, 0.4])
    b_rm = np.array([0.5, 0.3])
    c_rm = np.array([0.4, 0.15])
    r_rm = np.array([0.05, 0.08])
    p_eip_fixed = math.exp(-mu_rm / nu_rm)
    p_eip_exp = nu_rm / (nu_rm + mu_rm)
    vc_fixed = (M_rm / np.sum(H_rm)) * (a_rm**2 * p_eip_fixed) / mu_rm
    vc_exp = (M_rm / np.sum(H_rm)) * (a_rm**2 * p_eip_exp) / mu_rm
    r0_cycle_fixed = float(
        np.sum((M_rm / H_rm) * (a_rm**2 * f_rm**2 * b_rm * c_rm * p_eip_fixed) / (r_rm * mu_rm))
    )
    r0_cycle_exp = float(
        np.sum((M_rm / H_rm) * (a_rm**2 * f_rm**2 * b_rm * c_rm * p_eip_exp) / (r_rm * mu_rm))
    )

    # 5. Coinfection invasion R_{0, 2|1} (SIS & SIR)
    # SIS matching R deSolve coinf_sis_p
    b1, b2, g1, g2 = 0.60, 0.18, 0.25, 0.25
    s12, s21, k1, k2 = 2.2, 1.0, 1.1, 1.2
    mu_c, rec_c, a1, a2, a12 = 0.02, 0.02, 0.0, 0.0, 0.05
    exit1 = g1 + mu_c + a1
    frac_S = exit1 / b1
    frac_I1 = 1.0 - frac_S
    N_eq = rec_c / (mu_c + a1 * frac_I1)
    S_eq, I1_eq = frac_S * N_eq, frac_I1 * N_eq
    lam1_eq = b1 * I1_eq / N_eq
    F_inv_sis = (b2 / N_eq) * np.array([[S_eq, k2 * S_eq], [s12 * I1_eq, k2 * s12 * I1_eq]])
    V_inv_sis = np.array(
        [[g2 + mu_c + a2 + s21 * lam1_eq, -g1], [-s21 * lam1_eq, g1 + g2 + mu_c + a12]]
    )
    r0_inv_sis = spectral_radius(F_inv_sis @ np.linalg.inv(V_inv_sis))

    # SIR with demography (mu = 0.02, cross-immunity s12 = 0.3, s21 = 0.4)
    b1_s, b2_s, g1_s, g2_s = 0.60, 0.50, 0.20, 0.20
    s12_s, s21_s, mu_s, rec_s = 0.30, 0.40, 0.02, 0.02
    exit1_s = g1_s + mu_s
    frac_Ss = exit1_s / b1_s
    frac_I1s = (1.0 - frac_Ss) / (1.0 + g1_s / mu_s)
    frac_R1s = (g1_s / mu_s) * frac_I1s
    Ns = rec_s / (mu_s * frac_Ss + exit1_s * frac_I1s)
    Ss, I1s, R1s = frac_Ss * Ns, frac_I1s * Ns, frac_R1s * Ns
    lam1_s = b1_s * I1s / Ns
    F_inv_sir = (b2_s / Ns) * np.array(
        [
            [Ss, Ss, Ss],
            [s12_s * I1s, s12_s * I1s, s12_s * I1s],
            [s12_s * R1s, s12_s * R1s, s12_s * R1s],
        ]
    )
    V_inv_sir = np.array(
        [
            [g2_s + mu_s + s21_s * lam1_s, 0.0, 0.0],
            [-s21_s * lam1_s, g1_s + g2_s + mu_s, 0.0],
            [0.0, -g1_s, g2_s + mu_s],
        ]
    )
    r0_inv_sir = spectral_radius(F_inv_sir @ np.linalg.inv(V_inv_sir))

    # 6. Rogan-Gladen sentinel surveillance channel & freedom-from-disease posterior
    prevs = [0.0, 0.02, 0.15]
    se, sp, n_samp = 0.85, 0.995, 40
    p_app = [p * se + (1.0 - p) * (1.0 - sp) for p in prevs]
    L_any = np.array(
        [
            [(1.0 - pa) ** n_samp for pa in p_app],
            [1.0 - (1.0 - pa) ** n_samp for pa in p_app],
        ]
    )
    prior = np.array([0.60, 0.25, 0.15])
    ev = L_any @ prior
    post_none = (L_any[0, :] * prior) / ev[0]
    post_det = (L_any[1, :] * prior) / ev[1]
    pmf_state2 = [float(binom.pmf(k, n_samp, p_app[1])) for k in range(n_samp + 1)]

    out = {
        "provenance": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "ngm_3host": ngm3,
        "type_reproduction": {
            "target_1": type_reproduction_reference(K3, [0]),
            "target_2": type_reproduction_reference(K3, [1]),
            "target_1_2": type_reproduction_reference(K3, [0, 1]),
            "uncontrollable_target_2": type_reproduction_reference(K_unc, [1]),
        },
        "ngm_sirw": ngm_sirw,
        "seasonal_floquet": {
            "vector_borne": floquet_vec,
            "seir": floquet_seir,
        },
        "mordecai_thermal_r0": {
            "Topt": topt_m,
            "r0_max": r0_max_m,
            "Tmin_persistence": tmin_p,
            "Tmax_persistence": tmax_p,
            "sample_temperatures": grid_m,
            "sample_r0": vals_m,
        },
        "ross_macdonald_multihost": {
            "vc_fixed": vc_fixed,
            "vc_exp": vc_exp,
            "r0_cycle_fixed": r0_cycle_fixed,
            "r0_ngm_fixed": math.sqrt(r0_cycle_fixed),
            "r0_cycle_exp": r0_cycle_exp,
            "r0_ngm_exp": math.sqrt(r0_cycle_exp),
        },
        "coinfection_invasion": {
            "sis_r0_2_given_1": r0_inv_sis,
            "sir_r0_2_given_1": r0_inv_sir,
        },
        "sentinel_surveillance": {
            "prevalences": prevs,
            "n_sampled": n_samp,
            "sensitivity": se,
            "specificity": sp,
            "apparent_prevalences": p_app,
            "L_any_positive": L_any.tolist(),
            "prior": prior.tolist(),
            "posterior_none_detected": post_none.tolist(),
            "posterior_detected": post_det.tolist(),
            "count_pmf_low_prev": pmf_state2,
        },
    }

    os.makedirs("test/fixtures/validation", exist_ok=True)
    with open(
        "test/fixtures/validation/python_epidemiology_reference.json", "w", encoding="utf-8"
    ) as fh:
        json.dump(out, fh, indent=2)
    print("Wrote test/fixtures/validation/python_epidemiology_reference.json successfully.")


if __name__ == "__main__":
    main()
