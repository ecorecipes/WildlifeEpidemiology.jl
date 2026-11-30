@testset "MultiHostEnvModel and AndersonMayMacroparasiteModel" begin
    @testset "MultiHostEnvModel SIR, SEIR, SIRS + environmental pool" begin
        # 2-host + environmental reservoir
        mh = MultiHostEnvModel(;
                               species_names=[:reservoir, :secondary],
                               beta=[0.004 0.001; 0.0015 0.0008],
                               gamma=[0.25, 0.20],
                               mu=[0.02, 0.015],
                               alpha=[0.05, 0.02],
                               N0=[100.0, 60.0],
                               I0=[5.0, 0.0],
                               shedding=[0.8, 0.2],
                               env_transmission=[0.0005, 0.0003],
                               env_decay=0.15,
                               W0=0.5)
        dfe = multihost_dfe(mh)
        @test norm(multihost_rhs(mh, dfe, 0.0), Inf) < 1e-14
        ngm = multihost_ngm(mh)
        @test ngm.r0 > 1.0
        @test ngm.names == [:reservoir, :secondary, :W]

        # Exact single-host additive direct + env R0 check
        mh1 = MultiHostEnvModel(; beta=0.004, gamma=0.25, mu=0.02, alpha=0.03, N0=100.0,
                                shedding=0.8, env_transmission=0.0005, env_decay=0.15)
        r0_exact = (0.004 * 100.0) / 0.30 + (0.0005 * 0.8 * 100.0) / (0.30 * 0.15)
        @test multihost_ngm(mh1).r0 ≈ r0_exact atol = 1e-12

        # SEIR model check
        seir = MultiHostEnvModel(; compartment_type=:SEIR, beta=[0.005 0.001; 0.001 0.002],
                                 sigma=[0.25, 0.20], gamma=[0.15, 0.20], N0=[100.0, 50.0],
                                 I0=[1.0, 0.0])
        sim_seir = simulate_multihost(seir; tspan=(0.0, 30.0), dt=0.05)
        @test sim_seir.E !== nothing
        @test maximum(abs.(sim_seir.total_population[:, 1] .- 100.0)) < 1e-12
        @test maximum(abs.(sim_seir.total_population[:, 2] .- 50.0)) < 1e-12

        # SIRS model check
        sirs = MultiHostEnvModel(; compartment_type=:SIRS, beta=0.6, gamma=0.2, omega=0.05,
                                 transmission_mode=:frequency, N0=1.0, I0=0.01)
        sim_sirs = simulate_multihost(sirs; tspan=(0.0, 40.0), dt=0.05)
        @test maximum(abs.(sim_sirs.total_population[:, 1] .- 1.0)) < 1e-13

        # Critical culling threshold for density-dependent multi-host model
        cc_mh = critical_culling_threshold(mh)
        @test cc_mh.r0 ≈ ngm.r0
        cc_sp1 = critical_culling_threshold(mh; target_species=:reservoir)
        @test cc_sp1.controllable
        @test cc_sp1.species === :reservoir
    end

    @testset "dilution_effect_sweep: frequency dilution vs density amplification" begin
        # Frequency-dependent: adding dead-end host strictly dilutes R0
        mh_freq = MultiHostEnvModel(;
                                    species_names=[:mouse, :opossum],
                                    transmission_mode=:frequency,
                                    beta=[0.9 0.0; 0.1 0.0],
                                    gamma=[0.3, 0.3],
                                    N0=[50.0, 10.0],
                                    I0=[1.0, 0.0])
        sw_dil = dilution_effect_sweep(mh_freq, :opossum, [0.0, 25.0, 50.0, 100.0, 200.0])
        @test sw_dil.classification === :dilution
        @test sw_dil.r0[1] ≈ 3.0 atol = 1e-12
        @test sw_dil.r0[3] ≈ 1.5 atol = 1e-12  # N1 / (N1 + N2) = 50 / 100
        @test sw_dil.r0[end] ≈ 0.6 atol = 1e-12
        @test Tables.istable(DilutionSweepResult)

        # Density-dependent: adding competent secondary host amplifies R0
        mh_dens = MultiHostEnvModel(;
                                    species_names=[:mouse, :chipmunk],
                                    transmission_mode=:density,
                                    beta=[0.012 0.006; 0.006 0.004],
                                    gamma=[0.3, 0.3],
                                    N0=[50.0, 10.0],
                                    I0=[1.0, 0.0])
        sw_amp = dilution_effect_sweep(mh_dens, :chipmunk, [0.0, 20.0, 50.0, 100.0])
        @test sw_amp.classification === :amplification
        @test sw_amp.r0[end] > sw_amp.r0[1]
    end

    @testset "AndersonMayMacroparasiteModel" begin
        am = AndersonMayMacroparasiteModel(; a=1.5, b=0.5, alpha=0.02, delta=0.0,
                                           lambda=8.0, mu=0.8, gamma=5.0, beta=0.05,
                                           k=0.8, H0=80.0, M0=15.0)
        th = macroparasite_thresholds(am)
        @test th.can_persist
        @test th.can_regulate
        @test th.equilibrium_exists
        @test th.stability_margin > 0.0
        @test th.M_star ≈ (1.5 - 0.5) / 0.02 atol = 1e-12
        @test norm(macroparasite_rhs(am, [th.H_star, th.M_star], 0.0), Inf) < 1e-12

        sim = simulate_macroparasite(am; tspan=(0.0, 80.0), dt=0.01)
        @test sim.H[end] ≈ th.H_star rtol = 1e-3
        @test sim.M[end] ≈ th.M_star rtol = 1e-3
        @test sim.P ≈ sim.H .* sim.M

        # High clumping (tiny k) prevents parasite regulation when (k+1)/k is huge!
        am_clumped = AndersonMayMacroparasiteModel(; a=1.5, b=0.5, alpha=0.02, delta=0.0,
                                                   lambda=8.0, mu=0.8, gamma=5.0, beta=0.05,
                                                   k=0.1, H0=80.0, M0=15.0)
        th_cl = macroparasite_thresholds(am_clumped)
        @test !th_cl.can_regulate
        @test !th_cl.equilibrium_exists

        # Negative binomial burden distribution & prevalence
        nb = macroparasite_burden_distribution(20.0, 0.8)
        @test mean(nb) ≈ 20.0 atol = 1e-12
        @test var(nb) ≈ 20.0 + 20.0^2 / 0.8 atol = 1e-10
        @test macroparasite_prevalence(20.0, 0.8) ≈ 1.0 - pdf(nb, 0) atol = 1e-12

        # 3D larval model
        am3 = AndersonMayMacroparasiteModel(; a=1.5, b=0.5, alpha=0.02, delta=0.0,
                                            lambda=8.0, mu=0.8, gamma=5.0, beta=0.05,
                                            k=0.8, include_larvae=true, H0=80.0, M0=15.0)
        th3 = macroparasite_thresholds(am3)
        @test norm(macroparasite_rhs(am3, [th3.H_star, th3.M_star, th3.L_star], 0.0), Inf) <
              1e-12
        sim3 = simulate_macroparasite(am3; tspan=(0.0, 20.0), dt=0.01)
        @test all(>=(0.0), sim3.L)
    end
end
