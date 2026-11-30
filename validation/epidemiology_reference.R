# Independent R cross-validation fixture generator for WildlifeEpidemiology.jl.
# Uses public APIs of R rTPC 1.1.0, deSolve 1.42, igraph 2.3.4, and jsonlite 2.0.0.
# Zero GPL R source code is copied into the Julia package; only numerical outputs
# are written to test/fixtures/validation/r_epidemiology_reference.json.

user_lib <- "/Users/lshsf3/Library/R/arm64/4.6/library"
if (dir.exists(user_lib)) {
  .libPaths(c(user_lib, .libPaths()))
}

suppressPackageStartupMessages({
  library(rTPC)
  library(deSolve)
  library(igraph)
  library(jsonlite)
})

# ==============================================================================
# 1. rTPC 1.1.0 Thermal Performance Curves
# ==============================================================================
temps_tpc <- seq(5.0, 42.0, by = 1.0)

# Brière-1 (b = 2) and Brière-2 (b = 3)
briere1_vals <- briere2_1999(temps_tpc, tmin = 12.22, tmax = 37.46, a = 1.93e-4, b = 2.0)
briere1_vals[is.na(briere1_vals) | briere1_vals < 0] <- 0.0

briere2_vals <- briere2_1999(temps_tpc, tmin = 10.0, tmax = 38.0, a = 1.2e-4, b = 3.0)
briere2_vals[is.na(briere2_vals) | briere2_vals < 0] <- 0.0

# Sharpe-Schoolfield high-temperature inactivation
ss_vals <- sharpeschoolhigh_1981(temps_tpc, r_tref = 1.0, e = 0.65, eh = 3.2,
                                 th = 31.0, tref = 20.0)

# Gaussian (Lynch & Gabriel 1987)
gauss_vals <- gaussian_1987(temps_tpc, rmax = 0.85, topt = 24.0, a = 5.5)

# Quadratic (Mordecai concave quadratic inside [17.05, 35.83], zero outside)
c_q <- 8.49e-4
tmin_q <- 17.05
tmax_q <- 35.83
quad_raw <- quadratic_2008(temps_tpc,
                           a = -c_q * tmin_q * tmax_q,
                           b = c_q * (tmin_q + tmax_q),
                           c = -c_q)
quad_vals <- ifelse(temps_tpc > tmin_q & temps_tpc < tmax_q, pmax(0.0, quad_raw), 0.0)

rtpc_ref <- list(
  temperatures = temps_tpc,
  briere1 = list(c = 1.93e-4, Tmin = 12.22, Tmax = 37.46, m = 2.0, values = briere1_vals),
  briere2 = list(c = 1.2e-4, Tmin = 10.0, Tmax = 38.0, m = 3.0, values = briere2_vals),
  sharpe_schoolfield = list(r_ref = 1.0, E = 0.65, Eh = 3.2, Th = 31.0, Tref = 20.0,
                            values = ss_vals),
  gaussian = list(rmax = 0.85, Topt = 24.0, width = 5.5, values = gauss_vals),
  quadratic = list(c = c_q, Tmin = tmin_q, Tmax = tmax_q, values = quad_vals)
)

# ==============================================================================
# 2. deSolve 1.42: Multi-host + Environmental Pool SIRW ODE
# ==============================================================================
mh_ode <- function(t, y, p) {
  S1 <- y[1]; S2 <- y[2]
  I1 <- y[3]; I2 <- y[4]
  R1 <- y[5]; R2 <- y[6]
  W  <- y[7]
  lam1 <- p$b11 * I1 + p$b12 * I2 + p$eta1 * W
  lam2 <- p$b21 * I1 + p$b22 * I2 + p$eta2 * W
  dS1 <- p$rec1 - lam1 * S1 - p$mu1 * S1
  dS2 <- p$rec2 - lam2 * S2 - p$mu2 * S2
  dI1 <- lam1 * S1 - (p$g1 + p$mu1 + p$a1) * I1
  dI2 <- lam2 * S2 - (p$g2 + p$mu2 + p$a2) * I2
  dR1 <- p$g1 * I1 - p$mu1 * R1
  dR2 <- p$g2 * I2 - p$mu2 * R2
  dW  <- p$xi1 * I1 + p$xi2 * I2 - p$delta * W
  list(c(dS1, dS2, dI1, dI2, dR1, dR2, dW))
}

mh_p <- list(
  b11 = 0.004, b12 = 0.001, b21 = 0.0015, b22 = 0.0008,
  g1 = 0.25, g2 = 0.20,
  mu1 = 0.02, mu2 = 0.015,
  rec1 = 0.02 * 100.0, rec2 = 0.015 * 60.0,
  a1 = 0.05, a2 = 0.02,
  xi1 = 0.8, xi2 = 0.2,
  eta1 = 0.0005, eta2 = 0.0003,
  delta = 0.15
)
mh_y0 <- c(95.0, 60.0, 5.0, 0.0, 0.0, 0.0, 0.5)
mh_times <- seq(0.0, 60.0, by = 5.0)
mh_sol <- as.data.frame(ode(y = mh_y0, times = mh_times, func = mh_ode, parms = mh_p,
                            method = "lsoda", rtol = 1e-11, atol = 1e-13))

# ==============================================================================
# 3. deSolve 1.42: Anderson & May (1978) Macroparasite ODEs (2D stable, 2D cycle, 3D)
# ==============================================================================
am2d_ode <- function(t, y, p) {
  H <- y[1]; M <- y[2]
  r <- p$a - p$b
  dd <- if (is.infinite(p$K)) 0.0 else (H / p$K)
  H_half <- p$gamma / p$beta
  dH <- (r * (1.0 - dd) - (p$alpha + p$delta) * M) * H
  dM <- M * (p$lambda * H / (H_half + H) - (p$mu + p$a + p$alpha - r * dd) -
               (p$alpha / p$k - p$delta) * M)
  list(c(dH, dM))
}

am3d_ode <- function(t, y, p) {
  H <- y[1]; M <- y[2]; L <- y[3]
  r <- p$a - p$b
  dd <- if (is.infinite(p$K)) 0.0 else (H / p$K)
  dH <- (r * (1.0 - dd) - (p$alpha + p$delta) * M) * H
  dM <- p$beta * L - (p$mu + p$a + p$alpha - r * dd) * M - (p$alpha / p$k - p$delta) * M^2
  dL <- p$lambda * H * M - (p$gamma + p$beta * H) * L
  list(c(dH, dM, dL))
}

am_stable_p <- list(a = 1.5, b = 0.5, alpha = 0.02, delta = 0.0, lambda = 8.0,
                    mu = 0.8, gamma = 5.0, beta = 0.05, k = 0.8, K = Inf)
am_stable_t <- seq(0.0, 40.0, by = 4.0)
am_stable_sol <- as.data.frame(ode(y = c(80.0, 15.0), times = am_stable_t,
                                   func = am2d_ode, parms = am_stable_p,
                                   method = "lsoda", rtol = 1e-11, atol = 1e-13))

# Dobson & Hudson (1992) red-grouse-like oscillating regime: fecundity reduction delta < alpha / k
am_cycle_p <- list(a = 1.8, b = 0.6, alpha = 0.02, delta = 0.015, lambda = 10.0,
                   mu = 1.0, gamma = 6.0, beta = 0.06, k = 1.0, K = 500.0)
am_cycle_t <- seq(0.0, 30.0, by = 3.0)
am_cycle_sol <- as.data.frame(ode(y = c(120.0, 20.0), times = am_cycle_t,
                                  func = am2d_ode, parms = am_cycle_p,
                                  method = "lsoda", rtol = 1e-11, atol = 1e-13))

am_3d_p <- list(a = 1.5, b = 0.5, alpha = 0.02, delta = 0.0, lambda = 8.0,
                mu = 0.8, gamma = 5.0, beta = 0.05, k = 0.8, K = Inf)
am_3d_L0 <- am_3d_p$lambda * 80.0 * 15.0 / (am_3d_p$gamma + am_3d_p$beta * 80.0)
am_3d_t <- seq(0.0, 30.0, by = 3.0)
am_3d_sol <- as.data.frame(ode(y = c(80.0, 15.0, am_3d_L0), times = am_3d_t,
                               func = am3d_ode, parms = am_3d_p,
                               method = "lsoda", rtol = 1e-11, atol = 1e-13))

# ==============================================================================
# 4. deSolve 1.42: Ross-Macdonald ODE (with exponential EIP)
# ==============================================================================
rm_eip_ode <- function(t, y, p) {
  x <- y[1]; ev <- y[2]; z <- y[3]
  dx  <- (p$M / p$H) * p$a * p$b * z * (1.0 - x) - p$r * x
  dev <- p$a * p$c * x * (1.0 - ev - z) - (p$nu_v + p$mu_v) * ev
  dz  <- p$nu_v * ev - p$mu_v * z
  list(c(dx, dev, dz))
}

rm_p <- list(a = 0.30, b = 0.50, c = 0.40, r = 0.05, mu_v = 0.10, nu_v = 0.10,
             M = 4.0, H = 1.0)
rm_t <- seq(0.0, 120.0, by = 10.0)
rm_sol <- as.data.frame(ode(y = c(0.02, 0.0, 0.01), times = rm_t, func = rm_eip_ode,
                            parms = rm_p, method = "lsoda", rtol = 1e-11, atol = 1e-13))

# ==============================================================================
# 5. deSolve 1.42: CWD Direct + Environmental Soil-Prion ODE (Almberg et al. 2011)
# ==============================================================================
cwd_ode <- function(t, y, p) {
  S <- y[1]; I <- y[2]; V <- y[3]; E <- y[4]
  N <- S + I + V
  births <- p$a * N * (1.0 - N / p$K)
  foi <- p$beta_direct * I + p$gamma_env * E
  mort_S <- p$mu + p$h_S
  inf_exit <- p$mu + p$alpha + p$h_I
  eps_eff <- p$eps_live + (1.0 - p$carcass_rem) * p$eps_carcass * (p$mu + p$alpha)
  dS <- births - foi * S - (mort_S + p$nu) * S
  dI <- foi * S - inf_exit * I
  dV <- p$nu * S - mort_S * V
  dE <- eps_eff * I - p$tau_E * E
  list(c(dS, dI, dV, dE))
}

cwd_base_p <- list(a = 0.45, K = 1000.0, mu = 0.15, alpha = 0.55,
                   beta_direct = 0.0005, gamma_env = 0.0008,
                   eps_live = 0.35, eps_carcass = 1.5, tau_E = 0.15,
                   h_S = 0.0, h_I = 0.0, nu = 0.0, carcass_rem = 0.0)
cwd_S0 <- 1000.0 * (1.0 - 0.15 / 0.45) - 5.0
cwd_t <- seq(0.0, 40.0, by = 4.0)
cwd_base_sol <- as.data.frame(ode(y = c(cwd_S0, 5.0, 0.0, 0.0), times = cwd_t,
                                  func = cwd_ode, parms = cwd_base_p,
                                  method = "lsoda", rtol = 1e-11, atol = 1e-13))

cwd_ctrl_p <- cwd_base_p
cwd_ctrl_p$h_I <- 0.35
cwd_ctrl_p$carcass_rem <- 0.70
cwd_ctrl_p$nu <- 0.08
cwd_ctrl_sol <- as.data.frame(ode(y = c(cwd_S0, 5.0, 0.0, 0.0), times = cwd_t,
                                  func = cwd_ode, parms = cwd_ctrl_p,
                                  method = "lsoda", rtol = 1e-11, atol = 1e-13))

# ==============================================================================
# 6. deSolve 1.42: Two-Pathogen Coinfection ODEs (SIS facilitation & SIR closed)
# ==============================================================================
coinf_sis_ode <- function(t, y, p) {
  S <- y[1]; I1 <- y[2]; I2 <- y[3]; I12 <- y[4]
  N <- S + I1 + I2 + I12
  lam1 <- p$b1 * (I1 + p$k1 * I12) / N
  lam2 <- p$b2 * (I2 + p$k2 * I12) / N
  dS <- p$rec - (lam1 + lam2) * S + p$g1 * I1 + p$g2 * I2 - p$mu * S
  dI1 <- lam1 * S - p$s12 * lam2 * I1 - (p$g1 + p$mu + p$a1) * I1 + p$g2 * I12
  dI2 <- lam2 * S - p$s21 * lam1 * I2 - (p$g2 + p$mu + p$a2) * I2 + p$g1 * I12
  dI12 <- p$s12 * lam2 * I1 + p$s21 * lam1 * I2 - (p$g1 + p$g2 + p$mu + p$a12) * I12
  list(c(dS, dI1, dI2, dI12))
}

coinf_sis_p <- list(b1 = 0.60, b2 = 0.18, g1 = 0.25, g2 = 0.25,
                    s12 = 2.2, s21 = 1.0, k1 = 1.1, k2 = 1.2,
                    mu = 0.02, rec = 0.02, a1 = 0.0, a2 = 0.0, a12 = 0.05)
coinf_t <- seq(0.0, 60.0, by = 6.0)
coinf_sis_sol <- as.data.frame(ode(y = c(0.95, 0.04, 0.01, 0.0), times = coinf_t,
                                   func = coinf_sis_ode, parms = coinf_sis_p,
                                   method = "lsoda", rtol = 1e-11, atol = 1e-13))

coinf_sir_ode <- function(t, y, p) {
  S <- y[1]; I1 <- y[2]; I2 <- y[3]; I12 <- y[4]
  R1 <- y[5]; R2 <- y[6]; J12 <- y[7]; J21 <- y[8]; R12 <- y[9]
  N <- sum(y)
  lam1 <- p$b1 * (I1 + J21 + p$k1 * I12) / N
  lam2 <- p$b2 * (I2 + J12 + p$k2 * I12) / N
  dS   <- -(lam1 + lam2) * S
  dI1  <- lam1 * S - p$s12 * lam2 * I1 - p$g1 * I1
  dI2  <- lam2 * S - p$s21 * lam1 * I2 - p$g2 * I2
  dI12 <- p$s12 * lam2 * I1 + p$s21 * lam1 * I2 - (p$g1 + p$g2) * I12
  dR1  <- p$g1 * I1 - p$s12 * lam2 * R1
  dR2  <- p$g2 * I2 - p$s21 * lam1 * R2
  dJ12 <- p$g1 * I12 + p$s12 * lam2 * R1 - p$g2 * J12
  dJ21 <- p$g2 * I12 + p$s21 * lam1 * R2 - p$g1 * J21
  dR12 <- p$g2 * J12 + p$g1 * J21
  list(c(dS, dI1, dI2, dI12, dR1, dR2, dJ12, dJ21, dR12))
}

coinf_sir_p <- list(b1 = 0.55, b2 = 0.45, g1 = 0.20, g2 = 0.18,
                    s12 = 0.35, s21 = 0.50, k1 = 1.0, k2 = 1.0)
coinf_sir_sol <- as.data.frame(ode(y = c(0.96, 0.02, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                   times = coinf_t, func = coinf_sir_ode,
                                   parms = coinf_sir_p,
                                   method = "lsoda", rtol = 1e-11, atol = 1e-13))

# ==============================================================================
# 7. igraph 2.3.4: Wildlife Social-Group Contact Network Spectral Thresholds
# ==============================================================================
# Deterministic 12-node wildlife contact graph (two social clusters linked by bridge nodes)
edges_12 <- c(
  1,2, 1,3, 1,4, 1,5, 2,3, 2,4, 3,5, 4,6,
  5,7, 6,7,
  7,8, 7,9, 7,10, 8,9, 8,11, 9,10, 10,12, 11,12, 8,12
)
g12 <- make_graph(edges_12, n = 12, directed = FALSE)
A12 <- as.matrix(as_adjacency_matrix(g12, sparse = FALSE))
eigs12 <- eigen(A12, symmetric = TRUE, only.values = TRUE)$values
deg12 <- as.numeric(degree(g12))

igraph_ref <- list(
  n_nodes = 12L,
  edges_1based = matrix(edges_12, ncol = 2, byrow = TRUE),
  spectral_radius = max(eigs12),
  degrees = deg12,
  mean_degree = mean(deg12),
  second_moment_degree = mean(deg12^2),
  heterogeneity_ratio = mean(deg12^2) / mean(deg12),
  beta = 0.08,
  gamma = 0.25,
  r0_spectral = (0.08 / 0.25) * max(eigs12)
)

# ==============================================================================
# Write Provenance-Stamped JSON Fixture
# ==============================================================================
out <- list(
  provenance = list(
    r_version = R.version.string,
    rTPC_version = as.character(packageVersion("rTPC")),
    deSolve_version = as.character(packageVersion("deSolve")),
    igraph_version = as.character(packageVersion("igraph")),
    jsonlite_version = as.character(packageVersion("jsonlite"))
  ),
  rtpc = rtpc_ref,
  multihost_sirw = list(
    times = mh_sol$time,
    states = unname(as.matrix(mh_sol[, -1]))
  ),
  anderson_may = list(
    stable_2d = list(times = am_stable_sol$time, H = am_stable_sol$`1`, M = am_stable_sol$`2`),
    cycle_2d = list(times = am_cycle_sol$time, H = am_cycle_sol$`1`, M = am_cycle_sol$`2`),
    larvae_3d = list(times = am_3d_sol$time, H = am_3d_sol$`1`, M = am_3d_sol$`2`,
                     L = am_3d_sol$`3`)
  ),
  ross_macdonald_eip = list(
    times = rm_sol$time,
    x = rm_sol$`1`, e_v = rm_sol$`2`, z = rm_sol$`3`
  ),
  cwd_prion = list(
    baseline = list(times = cwd_base_sol$time,
                    states = unname(as.matrix(cwd_base_sol[, -1]))),
    controlled = list(times = cwd_ctrl_sol$time,
                      states = unname(as.matrix(cwd_ctrl_sol[, -1])))
  ),
  coinfection = list(
    sis = list(times = coinf_sis_sol$time,
               states = unname(as.matrix(coinf_sis_sol[, -1]))),
    sir_closed = list(times = coinf_sir_sol$time,
                      states = unname(as.matrix(coinf_sir_sol[, -1])))
  ),
  igraph_network = igraph_ref
)

dir.create("test/fixtures/validation", recursive = TRUE, showWarnings = FALSE)
write_json(out, "test/fixtures/validation/r_epidemiology_reference.json",
           digits = NA, auto_unbox = TRUE, pretty = TRUE)
cat("Wrote test/fixtures/validation/r_epidemiology_reference.json successfully.\n")
