using EcologicalInterfaces: EcologicalInterfaces

@testset "Wave 6.3A Hardening: Forcing, Pulses, Thermal Mismatch, Symbiont & Verbs" begin
    @testset "Time-varying forcing & multihost_floquet_r0" begin
        # Backward-compatible 20-arg positional constructor
        mh_pos = MultiHostEnvModel([:host1], :SIR, :density, [0.004;;], [0.0], [0.25],
                                   [0.0], [2.0], [0.02], [0.0], [0.0], [0.0], [0.0],
                                   [0.0], true, [0.8], [0.0005], 0.15, 0.0,
                                   [95.0, 5.0, 0.0, 0.2])
        @test mh_pos.beta_fn === nothing
        @test mh_pos.env_decay_fn === nothing
        @test multihost_ngm(mh_pos).r0 ≈ multihost_ngm(mh_pos; t=12.5).r0 atol = 1e-14

        # Constant-rate Floquet R0 parity with multihost_ngm (< 1e-10)
        mh_const = MultiHostEnvModel(;
                                     species_names=[:reservoir, :secondary],
                                     beta=[0.004 0.001; 0.0015 0.0008],
                                     gamma=[0.25, 0.20],
                                     mu=[0.02, 0.015],
                                     alpha=[0.05, 0.02],
                                     N0=[100.0, 60.0],
                                     I0=[2.0, 0.0],
                                     shedding=[0.8, 0.2],
                                     env_transmission=[0.0005, 0.0003],
                                     env_decay=0.15)
        ngm_const = multihost_ngm(mh_const)
        flq_const = multihost_floquet_r0(mh_const, 10.0; n_steps=200)
        @test flq_const.converged
        @test flq_const.r0 ≈ ngm_const.r0 atol = 1e-10
        @test flq_const.time_averaged_r0 ≈ ngm_const.r0 atol = 1e-10
        @test maximum(abs, eigvals(flq_const.monodromy_at_r0)) ≈ 1.0 atol = 1e-9

        # Constant SEIR Floquet parity
        mh_seir = MultiHostEnvModel(; compartment_type=:SEIR,
                                    beta=[0.005 0.001; 0.001 0.002],
                                    sigma=[0.25, 0.20], gamma=[0.15, 0.20],
                                    N0=[100.0, 50.0], I0=[1.0, 0.0])
        @test multihost_floquet_r0(mh_seir, 12.0; n_steps=200).r0 ≈
              multihost_ngm(mh_seir).r0 atol = 1e-10

        # Seasonal sinusoidal beta_fn & env_decay_fn:
        # In-phase resonance (high beta when env decay is slowest -> higher Floquet R0)
        # Anti-phase forcing (high beta when env decay is fastest -> lower Floquet R0)
        period = 20.0
        beta_base = [0.002;;]
        beta_seas = t -> beta_base .* (1.0 + 0.6 * sin(2.0 * pi * t / period))
        decay_in_phase = t -> 0.20 * (1.0 - 0.6 * sin(2.0 * pi * t / period))
        decay_anti_phase = t -> 0.20 * (1.0 + 0.6 * sin(2.0 * pi * t / period))

        mh_in = MultiHostEnvModel(; species_names=[:salamander],
                                  beta=beta_base, gamma=0.25, mu=0.01, N0=100.0, I0=1.0,
                                  shedding=0.8, env_transmission=0.001, env_decay=0.20,
                                  beta_fn=beta_seas, env_decay_fn=decay_in_phase)
        mh_anti = MultiHostEnvModel(; species_names=[:salamander],
                                    beta=beta_base, gamma=0.25, mu=0.01, N0=100.0, I0=1.0,
                                    shedding=0.8, env_transmission=0.001, env_decay=0.20,
                                    beta_fn=beta_seas, env_decay_fn=decay_anti_phase)

        # Time-dependent instantaneous NGM differs across phase
        ngm_peak = multihost_ngm(mh_in; t=period / 4.0)
        ngm_trough = multihost_ngm(mh_in; t=3.0 * period / 4.0)
        @test ngm_peak.r0 > ngm_trough.r0

        # Floquet R0 captures seasonal Jensen amplification & phase sensitivity
        flq_in = multihost_floquet_r0(mh_in, period; n_steps=240)
        flq_anti = multihost_floquet_r0(mh_anti, period; n_steps=240)
        @test flq_in.converged && flq_anti.converged
        @test flq_in.r0 > flq_in.time_averaged_r0
        @test flq_anti.r0 > flq_anti.time_averaged_r0
        @test abs(flq_anti.r0 - flq_in.r0) > 0.05
        @test maximum(abs, eigvals(flq_in.monodromy_at_r0)) ≈ 1.0 atol = 1e-8
        @test (flq_in.r0 > 1.0) == (maximum(abs, eigvals(flq_in.monodromy_at_one)) > 1.0)

        # Exact Floquet stability bifurcation across R0 = 1
        sc_sub = 1.0 / (flq_in.r0 * 1.1)
        mh_sub = MultiHostEnvModel(; species_names=[:salamander],
                                   beta=beta_base .* sc_sub, gamma=0.25, mu=0.01,
                                   N0=100.0, I0=1.0, shedding=0.8,
                                   env_transmission=0.001 * sc_sub, env_decay=0.20,
                                   beta_fn=t -> beta_seas(t) .* sc_sub,
                                   env_decay_fn=decay_in_phase)
        flq_sub = multihost_floquet_r0(mh_sub, period; n_steps=240)
        @test flq_sub.r0 ≈ 1.0 / 1.1 atol = 1e-6
        @test maximum(abs, eigvals(flq_sub.monodromy_at_one)) < 1.0

        # Simulation and ForwardDiff compatibility with time-varying forcing
        sim_seas = simulate_multihost(mh_in; tspan=(0.0, 40.0), dt=0.05)
        @test all(isfinite, sim_seas.states)
        @test with_parameters(mh_in, (; gamma=[0.30])).beta_fn === beta_seas
        @test with_parameters(mh_in, (; gamma=[0.30])).env_decay_fn === decay_in_phase
        J_t = ForwardDiff.jacobian(x -> multihost_rhs(mh_in, x, 5.0), multihost_dfe(mh_in))
        @test size(J_t) == (4, 4) && all(isfinite, J_t)

        # Validation errors on bad callbacks
        @test_throws TransmissionDomainError MultiHostEnvModel(; beta=0.01, gamma=0.2,
                                                               beta_fn=t -> [-0.1;;])
        @test_throws TransmissionDomainError MultiHostEnvModel(; beta=0.01, gamma=0.2,
                                                               has_environment=true,
                                                               env_decay=0.1,
                                                               env_decay_fn=t -> -0.1)
    end

    @testset "Discrete PulseEvent interventions" begin
        mh = MultiHostEnvModel(; species_names=[:host], beta=0.005, gamma=0.1,
                               N0=100.0, I0=2.0)

        # Zero-pulse parity (bit-identical)
        sim_base = simulate_multihost(mh; tspan=(0.0, 20.0), dt=0.1)
        sim_empty = simulate_multihost(mh; tspan=(0.0, 20.0), dt=0.1, pulses=PulseEvent[])
        @test sim_base.times == sim_empty.times
        @test sim_base.states == sim_empty.states

        # Out-of-window pulses also produce bit-identical trajectory
        p_out = [PulseEvent(0.0, u -> (u[1] = 0.0)), PulseEvent(25.0, u -> (u[1] = 0.0))]
        sim_out = simulate_multihost(mh; tspan=(0.0, 20.0), dt=0.1, pulses=p_out)
        @test sim_out.times == sim_base.times
        @test sim_out.states == sim_base.states

        # Exact off-grid pulse timestamp discontinuity + population conservation
        t_pulse = 7.31
        p_vacc = PulseEvent(t_pulse, u -> begin
                                moved = 0.5 * u[1]
                                u[1] -= moved
                                u[3] += moved
                            end)
        sim_p = simulate_multihost(mh; tspan=(0.0, 20.0), dt=0.25, pulses=[p_vacc])
        idx_p = findfirst(t -> isapprox(t, t_pulse; atol=1e-13), sim_p.times)
        @test idx_p !== nothing
        @test issorted(sim_p.times; lt=(<=))
        # Exact total population conservation across pulse discontinuity
        @test maximum(abs.(sim_p.total_population[:, 1] .- 100.0)) < 1e-12
        # Instantaneous drop in S and jump in R at t_pulse
        @test sim_p.S[idx_p, 1] < 0.6 * sim_p.S[idx_p - 1, 1]
        @test sim_p.R[idx_p, 1] > sim_p.R[idx_p - 1, 1] + 10.0
        # Peak infected strictly reduced by pulsed vaccination
        @test maximum(sim_p.I[:, 1]) < maximum(sim_base.I[:, 1])

        # Unsorted multiple pulses + simultaneous pulses + end-of-interval pulse
        p_multi = [PulseEvent(20.0, u -> (u[2] *= 0.25)),
                   PulseEvent(5.0, u -> begin
                                  d = 0.3 * u[1]
                                  u[1] -= d
                                  u[3] += d
                              end),
                   PulseEvent(5.0, u -> begin
                                  d = 0.2 * u[1]
                                  u[1] -= d
                                  u[3] += d
                              end),
                   PulseEvent(10.0, u -> (u[2] *= 0.5))]
        sim_m = simulate_multihost(mh; tspan=(0.0, 20.0), dt=0.2, pulses=p_multi)
        @test issorted(sim_m.times; lt=(<=))
        @test sim_m.times[end] == 20.0
        @test any(t -> isapprox(t, 5.0; atol=1e-13), sim_m.times)
        @test any(t -> isapprox(t, 10.0; atol=1e-13), sim_m.times)
        @test maximum(sim_m.I[:, 1]) < maximum(sim_p.I[:, 1])

        # Negative overshoot from pulse is clamped cleanly to 0
        sim_clamp = simulate_multihost(mh; tspan=(0.0, 10.0), dt=0.2,
                                       pulses=[PulseEvent(4.0, u -> (u[2] -= 1000.0))])
        @test minimum(sim_clamp.I) >= 0.0
        idx_c = findfirst(t -> isapprox(t, 4.0; atol=1e-13), sim_clamp.times)
        @test sim_clamp.I[idx_c, 1] == 0.0

        @test_throws ArgumentError PulseEvent(NaN, u -> nothing)
        @test_throws TransmissionDomainError simulate_multihost(mh; tspan=(0.0, 5.0),
                                                                dt=0.2,
                                                                pulses=[PulseEvent(2.0,
                                                                                   u -> (u[1] = NaN))])
    end

    @testset "Pathogen-vs-probiotic thermal_mismatch & thermal_mismatch_curve" begin
        # ARIA SHIELD scenario: cold-adapted Bsal (Topt = 12.4 C) vs mesophilic probiotic (24 C)
        bsal = GaussianTPC(1.0, 12.4, 3.8)
        prob_meso = GaussianTPC(1.0, 24.0, 4.5)

        mm_cold = thermal_mismatch(bsal, prob_meso, 12.4)
        @test mm_cold.pathogen_refuge
        @test mm_cold.mismatch_index < -0.5
        @test mm_cold.relative_margin < 0.0
        @test mm_cold.advantage < 0.0
        @test mm_cold.performance_ratio < 0.2

        mm_warm = thermal_mismatch(bsal, prob_meso, 24.0)
        @test !mm_warm.pathogen_refuge
        @test mm_warm.mismatch_index > 0.5
        @test mm_warm.relative_margin > 0.0
        @test mm_warm.performance_ratio > 5.0

        Ts = collect(0.0:0.5:35.0)
        curve = thermal_mismatch_curve(bsal, prob_meso, Ts)
        @test curve.pathogen_Topt ≈ 12.4 atol = 1e-12
        @test curve.probiotic_Topt ≈ 24.0 atol = 1e-12
        @test curve.topt_shift ≈ 11.6 atol = 1e-12
        @test curve.cold_refuge !== nothing
        @test curve.warm_refuge === nothing
        @test length(curve.crossover_temperatures) == 1
        t_cross = curve.crossover_temperatures[1]
        @test 12.4 < t_cross < 24.0
        @test abs(bsal(t_cross) - prob_meso(t_cross)) < 1e-8
        @test curve.cold_refuge[2] ≈ t_cross atol = 1e-8
        @test 0.0 < curve.refuge_fraction < 1.0

        # Reversed (warm-adapted pathogen vs cold-adapted probiotic) -> warm refuge only
        curve_warm = thermal_mismatch_curve(prob_meso, bsal, Ts)
        @test curve_warm.warm_refuge !== nothing
        @test curve_warm.cold_refuge === nothing
        @test curve_warm.topt_shift ≈ -11.6 atol = 1e-12

        # Broader-breadth pathogen sharing Topt -> BOTH cold and warm refuges
        path_broad = GaussianTPC(1.0, 20.0, 7.0)
        prob_narrow = GaussianTPC(1.0, 20.0, 3.0)
        curve_both = thermal_mismatch_curve(path_broad, prob_narrow, collect(0.0:0.5:40.0))
        @test curve_both.cold_refuge !== nothing
        @test curve_both.warm_refuge !== nothing

        # Identical TPCs -> zero mismatch, no thermal refuge
        curve_eq = thermal_mismatch_curve(bsal, bsal, Ts)
        @test all(iszero, curve_eq.mismatch_index)
        @test isempty(curve_eq.refuge_windows)
        @test curve_eq.cold_refuge === nothing && curve_eq.warm_refuge === nothing
    end

    @testset "SymbiontHostModel: conservation, eradication threshold, pulses & thermal shift" begin
        # 1. Exact closed-population conservation (S + P + I = N0)
        sm_closed = SymbiontHostModel(; beta=0.005, gamma=0.2, dosing_rate=0.1,
                                      beta_p=0.002, delta_p=0.05, efficacy=0.85,
                                      N0=100.0, P0=10.0, I0=2.0)
        sim_c = simulate_symbiont_host(sm_closed; tspan=(0.0, 40.0), dt=0.05)
        @test maximum(abs.(sim_c.total_population .- 100.0)) < 1e-12
        @test all(x -> 0.0 <= x <= 1.0, sim_c.symbiont_fraction)
        @test Tables.istable(SymbiontHostSimulation)
        @test length(collect(Tables.rows(sim_c))) == length(sim_c.times)

        # 2. Exact analytical R0 & probiotic eradication threshold (with environmental pool)
        sm_env = SymbiontHostModel(; beta=0.004, gamma=0.2, mu=0.02, alpha=0.03,
                                   dosing_rate=0.0, beta_p=0.0, delta_p=0.05,
                                   efficacy=0.85, shedding=0.5, env_transmission=0.0004,
                                   env_decay=0.1, N0=100.0, P0=0.0, I0=1.0)
        res_naive = symbiont_invasion_r0(sm_env)
        r0_expected = (0.004 * 100.0) / 0.25 + (0.0004 * 0.5 * 100.0) / (0.25 * 0.1)
        @test res_naive.r0 ≈ r0_expected atol = 1e-12
        @test res_naive.r0_naive ≈ r0_expected atol = 1e-12
        @test res_naive.symbiont_fraction == 0.0
        @test res_naive.can_invade

        # Increase dosing_rate to exceed critical_symbiont_fraction -> R0 < 1!
        sm_low_dose = with_parameters(sm_env, (; dosing_rate=0.05))
        sm_high_dose = with_parameters(sm_env, (; dosing_rate=2.0, efficacy=0.9))
        r_low = symbiont_invasion_r0(sm_low_dose)
        r_high = symbiont_invasion_r0(sm_high_dose)
        @test r_low.r0 ≈
              r_low.r0_naive * (1.0 - r_low.effective_efficacy * r_low.symbiont_fraction) atol = 1e-12
        @test r_high.r0 ≈
              r_high.r0_naive * (1.0 - r_high.effective_efficacy * r_high.symbiont_fraction) atol = 1e-12
        @test r_low.symbiont_fraction < r_low.critical_symbiont_fraction
        @test r_low.can_invade
        @test r_high.symbiont_fraction > r_high.critical_symbiont_fraction
        @test !r_high.can_invade && r_high.r0 < 1.0

        # Horizontal symbiont transfer alone (dosing_rate = 0, beta_p > delta_p / N)
        sm_horiz = SymbiontHostModel(; beta=0.004, gamma=0.2, dosing_rate=0.0,
                                     beta_p=0.005, delta_p=0.1, efficacy=0.9,
                                     N0=100.0, P0=5.0, I0=1.0)
        rh = symbiont_invasion_r0(sm_horiz)
        @test rh.P_star ≈ 100.0 - 0.1 / 0.005 atol = 1e-12
        @test rh.r0 < 1.0 && !rh.can_invade

        # 3. Thermal mismatch shift: cold-adapted Bsal vs mesophilic probiotic
        bsal_tpc = GaussianTPC(1.0, 12.4, 4.0)
        prob_meso_tpc = GaussianTPC(1.0, 24.0, 4.0)
        prob_cold_tpc = GaussianTPC(1.0, 12.4, 4.0)

        sm_meso_t = SymbiontHostModel(; beta=0.006, gamma=0.2, dosing_rate=0.8,
                                      delta_p=0.05, efficacy=0.9, N0=100.0, I0=1.0,
                                      pathogen_tpc=bsal_tpc,
                                      probiotic_tpc=prob_meso_tpc, temperature=12.4)
        sm_cold_t = SymbiontHostModel(; beta=0.006, gamma=0.2, dosing_rate=0.8,
                                      delta_p=0.05, efficacy=0.9, N0=100.0, I0=1.0,
                                      pathogen_tpc=bsal_tpc,
                                      probiotic_tpc=prob_cold_tpc, temperature=12.4)
        r_meso_12 = symbiont_invasion_r0(sm_meso_t; temperature=12.4)
        r_meso_24 = symbiont_invasion_r0(sm_meso_t; temperature=24.0)
        r_cold_12 = symbiont_invasion_r0(sm_cold_t; temperature=12.4)
        # Mesophilic probiotic fails in cold Bsal thermal refuge (12.4 C), succeeds at 24 C
        @test r_meso_12.can_invade && r_meso_12.r0 > 2.0
        @test !r_meso_24.can_invade && r_meso_24.r0 < 1.0
        # Cold-adapted probiotic succeeds right inside the 12.4 C Bsal window!
        @test !r_cold_12.can_invade && r_cold_12.r0 < 1.0

        # 4. Pulsed probiotic dosing suppresses outbreak while conserving closed N
        sm_nodose = SymbiontHostModel(; beta=0.006, gamma=0.2, dosing_rate=0.0,
                                      delta_p=0.02, efficacy=0.9, N0=100.0, P0=0.0,
                                      I0=2.0)
        sim_unp = simulate_symbiont_host(sm_nodose; tspan=(0.0, 30.0), dt=0.1)
        dose_pulses = [PulseEvent(t, u -> begin
                                      d = 0.7 * u[1]
                                      u[1] -= d
                                      u[2] += d
                                  end) for t in (2.0, 8.0, 14.0, 20.0)]
        sim_dp = simulate_symbiont_host(sm_nodose; tspan=(0.0, 30.0), dt=0.1,
                                        pulses=dose_pulses)
        @test maximum(abs.(sim_dp.total_population .- 100.0)) < 1e-12
        @test maximum(sim_dp.I) < maximum(sim_unp.I)
        @test outcome(sim_dp).final_symbiont_fraction > 0.3
        @test occursin("SymbiontHostModel", sprint(show, sm_nodose))
        @test occursin("SymbiontHostSimulation", sprint(show, sim_dp))
        @test occursin("PulseEvent", sprint(show, dose_pulses[1]))
    end

    @testset "coinfection_invasion_r0 .r0 alias & EcologicalInterfaces trajectory verbs" begin
        # 1. Coinfection .r0 alias alongside .invasion_r0
        cm_sis = CoinfectionModel(; variant=:SIS, beta1=0.6, beta2=0.5,
                                  gamma1=0.2, gamma2=0.2, sigma12=0.4, sigma21=0.6)
        inv_sis = coinfection_invasion_r0(cm_sis; resident=1)
        @test haskey(inv_sis, :invasion_r0)
        @test haskey(inv_sis, :r0)
        @test inv_sis.r0 === inv_sis.invasion_r0

        cm_sir = CoinfectionModel(; variant=:SIR, beta1=0.8, beta2=0.6,
                                  gamma1=0.2, gamma2=0.2, mu=0.05, sigma12=1.5)
        inv_sir = coinfection_invasion_r0(cm_sir; resident=1)
        @test inv_sir.r0 === inv_sir.invasion_r0

        # 2. Zero export clash with EcologicalInterfaces
        @test WildlifeEpidemiology.species_trajectory ===
              EcologicalInterfaces.species_trajectory
        @test WildlifeEpidemiology.final_abundance === EcologicalInterfaces.final_abundance

        # 3. species_trajectory & final_abundance on MultiHostSimulation
        mh = MultiHostEnvModel(; species_names=[:mouse, :deer], compartment_type=:SEIR,
                               beta=[0.005 0.001; 0.001 0.002], sigma=[0.25, 0.2],
                               gamma=[0.15, 0.2], N0=[100.0, 50.0], I0=[2.0, 0.5],
                               shedding=[0.3, 0.1], env_transmission=[0.0002, 0.0001],
                               env_decay=0.1, W0=0.5)
        sim = simulate_multihost(mh; tspan=(0.0, 20.0), dt=0.1)

        @test species_trajectory(sim, 1) == sim.I[:, 1]
        @test species_trajectory(sim, :mouse) == sim.I[:, 1]
        @test species_trajectory(sim, :deer; compartment=:S) == sim.S[:, 2]
        @test species_trajectory(sim, 2; compartment=:E) == sim.E[:, 2]
        @test species_trajectory(sim, :mouse; compartment=:R) == sim.R[:, 1]
        @test species_trajectory(sim, :mouse; compartment=:total) ==
              sim.total_population[:, 1]
        @test species_trajectory(sim, :deer; compartment=:N) == sim.total_population[:, 2]
        @test species_trajectory(sim, :W) == sim.W

        @test final_abundance(sim, :mouse) == sim.I[end, 1]
        @test final_abundance(sim, 2; compartment=:total) == sim.total_population[end, 2]
        @test final_abundance(sim, :W) == sim.W[end]
        fa_dict = final_abundance(sim)
        @test fa_dict isa Dict{Symbol,Float64}
        @test fa_dict[:mouse] == sim.I[end, 1] && fa_dict[:deer] == sim.I[end, 2]
        fa_tot = final_abundance(sim; compartment=:total)
        @test fa_tot[:mouse] ≈ 100.0 atol = 1e-12
        @test fa_tot[:deer] ≈ 50.0 atol = 1e-12
        @test_throws ArgumentError species_trajectory(sim, :unknown)
        @test_throws ArgumentError species_trajectory(sim, 1; compartment=:bogus)
        @test_throws BoundsError species_trajectory(sim, 3)

        # 4. species_trajectory & final_abundance on SymbiontHostSimulation
        sm = SymbiontHostModel(; beta=0.004, gamma=0.2, dosing_rate=0.1, delta_p=0.05,
                               efficacy=0.8, shedding=0.4, env_transmission=0.0003,
                               env_decay=0.1, N0=100.0, P0=10.0, I0=2.0, E0=0.5)
        ssim = simulate_symbiont_host(sm; tspan=(0.0, 20.0), dt=0.1)
        @test species_trajectory(ssim, :S) == ssim.S
        @test species_trajectory(ssim, :P) == ssim.P
        @test species_trajectory(ssim, :I) == ssim.I
        @test species_trajectory(ssim, :E) == ssim.E
        @test species_trajectory(ssim, :total) == ssim.total_population
        @test species_trajectory(ssim, 2) == ssim.P
        @test final_abundance(ssim, :P) == ssim.P[end]
        @test final_abundance(ssim, 3) == ssim.I[end]
        sfa = final_abundance(ssim)
        @test sfa isa Dict{Symbol,Float64}
        @test sfa[:S] == ssim.S[end] && sfa[:P] == ssim.P[end] &&
              sfa[:I] == ssim.I[end] && sfa[:E] == ssim.E[end]
        @test_throws ArgumentError species_trajectory(ssim, :bogus)
        @test_throws BoundsError species_trajectory(ssim, 5)
    end
end
