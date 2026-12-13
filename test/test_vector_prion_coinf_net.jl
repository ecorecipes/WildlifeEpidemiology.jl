@testset "RossMacdonaldModel, CWDPrionModel, CoinfectionModel, and NetworkEpidemicModel" begin
    @testset "RossMacdonaldModel" begin
        rm = RossMacdonaldModel(;
            a = 0.3, b = [0.5, 0.3], c = [0.4, 0.15], r = [0.05, 0.08],
            mu_v = 0.1, nu_v = 0.1, M = 4.0, H = [1.0, 2.0],
            blood_meal_preference = [0.6, 0.4],
            host_names = [:bird, :mammal]
        )
        r0_exp = ross_macdonald_r0(rm; eip_mode = :exponential)
        ngm_rm = ross_macdonald_ngm(rm)
        @test ngm_rm.r0 ≈ r0_exp.r0_ngm atol = 1.0e-12
        # WildlifeEpidemiology-001: bipartite/imprimitive Ross-Macdonald NGM must select +R0
        # Perron eigenpair (nonnegative eigenvector, elasticities summing to +1, not -1)
        @test minimum(ngm_rm.dominant_eigenvector) >= -1.0e-12
        @test sum(ngm_rm.elasticity) ≈ 1.0 atol = 1.0e-10
        rng_rm = Xoshiro(2026)
        for _ in 1:40
            rm_rand = RossMacdonaldModel(;
                a = 0.1 + 0.5 * rand(rng_rm),
                b = [0.2 + 0.6 * rand(rng_rm)],
                c = [0.2 + 0.6 * rand(rng_rm)],
                r = [0.02 + 0.15 * rand(rng_rm)],
                mu_v = 0.05 + 0.15 * rand(rng_rm),
                nu_v = 0.05 + 0.2 * rand(rng_rm),
                M = 1.0 + 10.0 * rand(rng_rm),
                H = [0.5 + 3.0 * rand(rng_rm)],
            )
            ngm_r = ross_macdonald_ngm(rm_rand)
            @test minimum(ngm_r.dominant_eigenvector) >= -1.0e-12
            @test sum(ngm_r.elasticity) ≈ 1.0 atol = 1.0e-10
        end
        @test vectorial_capacity(rm; eip_mode = :fixed) <
            vectorial_capacity(rm; eip_mode = :exponential)

        sim = simulate_ross_macdonald(rm; tspan = (0.0, 100.0), dt = 0.05)
        @test sim.vector_exposed !== nothing
        @test all(x -> 0.0 <= x <= 1.0, sim.host_prevalence)
        @test all(x -> 0.0 <= x <= 1.0, sim.vector_infectious)

        # Thermal TPC plug-in constructor
        rm_T = ross_macdonald_at_temperature(
            28.0;
            a_tpc = BriereTPC(2.02e-4, 13.35, 40.08),
            b_tpc = 0.5, c_tpc = 0.4, mu_v_tpc = 0.08,
            nu_v_tpc = BriereTPC(6.65e-5, 10.68, 45.9),
            M = 5.0, H = 1.0
        )
        @test ross_macdonald_r0(rm_T).r0_ngm > 0.0
    end

    @testset "CWDPrionModel" begin
        cwd = CWDPrionModel()
        dfe = cwd_dfe(cwd)
        @test norm(cwd_rhs(cwd, dfe, 0.0), Inf) < 1.0e-13
        ngm = cwd_ngm(cwd)
        @test ngm.r0 > 1.0

        # Carcass removal & selective culling strictly reduce R0
        cwd_bio = apply_action(cwd, BiosecurityAction(0.8))
        cwd_cull = apply_action(cwd, CullingAction(0.4; selective = true))
        cwd_vacc = apply_action(cwd, VaccinationAction(0.15))
        @test cwd_ngm(cwd_bio).r0 < ngm.r0
        @test cwd_ngm(cwd_cull).r0 < ngm.r0
        @test cwd_ngm(cwd_vacc).r0 < ngm.r0

        sim = simulate_cwd(cwd; tspan = (0.0, 30.0), dt = 0.02)
        @test sim.N[end] < sim.N[1]
        @test sim.E[end] > 0.0
        @test Tables.istable(CWDSimulation)
    end

    @testset "CoinfectionModel (SIS & SIR)" begin
        # SIS facilitation: pathogen 2 has R0 < 1 alone, yet invades when pathogen 1 is endemic!
        sis = CoinfectionModel(;
            variant = :SIS, beta1 = 0.6, beta2 = 0.18, gamma1 = 0.25,
            gamma2 = 0.25, sigma12 = 2.2, sigma21 = 1.0, kappa1 = 1.1,
            kappa2 = 1.2, mu = 0.02, alpha12 = 0.05
        )
        r0s = coinfection_r0(sis)
        @test r0s.r0_1 > 1.0
        @test r0s.r0_2 < 1.0
        inv2 = coinfection_invasion_r0(sis; resident = 1)
        @test inv2.can_invade
        @test inv2.invasion_r0 > 1.0
        @test norm(coinfection_rhs(sis, inv2.resident_equilibrium.state, 0.0), Inf) < 1.0e-13

        # Neutral limit (sigma=1, kappa=1, alpha=0): invasion R_{0, 2|1} == R_{0, 2} identically!
        sir_neut = CoinfectionModel(;
            variant = :SIR, beta1 = 0.6, beta2 = 0.45, gamma1 = 0.2,
            gamma2 = 0.2, sigma12 = 1.0, sigma21 = 1.0, mu = 0.02
        )
        inv_neut = coinfection_invasion_r0(sir_neut; resident = 1)
        @test inv_neut.invasion_r0 ≈ coinfection_r0(sir_neut).r0_2 atol = 1.0e-12

        # Cross-immunity reduces invasion R_{0, 2|1} below R_{0, 2}
        sir_ci = CoinfectionModel(;
            variant = :SIR, beta1 = 0.6, beta2 = 0.45, gamma1 = 0.2,
            gamma2 = 0.2, sigma12 = 0.2, sigma21 = 0.2, mu = 0.02
        )
        @test coinfection_invasion_r0(sir_ci; resident = 1).invasion_r0 <
            coinfection_r0(sir_ci).r0_2
    end

    @testset "NetworkEpidemicModel (NIMFA ODE & seeded Gillespie SSA)" begin
        g = complete_graph(10)
        net = NetworkEpidemicModel(
            g; model_type = :SIR, beta = 0.12, gamma = 0.25,
            initial_infected = [1]
        )
        thr = network_epidemic_threshold(net)
        @test thr.spectral_radius ≈ 9.0 atol = 1.0e-12
        @test thr.r0_spectral ≈ (0.12 / 0.25) * 9.0 atol = 1.0e-12
        @test thr.above_threshold

        sim_ode = simulate_network_ode(net; tspan = (0.0, 20.0), dt = 0.02)
        @test sim_ode.expected_recovered[end] > 5.0
        @test all(x -> abs(x - 1.0) < 1.0e-12, sim_ode.S .+ sim_ode.I .+ sim_ode.R)

        # Exact reproducibility of seeded Gillespie SSA
        ssa1 = simulate_network_ssa(net; tmax = 30.0, rng = Xoshiro(42))
        ssa2 = simulate_network_ssa(net; tmax = 30.0, rng = Xoshiro(42))
        @test ssa1.times == ssa2.times
        @test ssa1.S_count == ssa2.S_count
        @test ssa1.I_count == ssa2.I_count
        @test ssa1.R_count == ssa2.R_count
        @test all(
            k -> ssa1.S_count[k] + ssa1.I_count[k] + ssa1.R_count[k] == 10,
            eachindex(ssa1.times)
        )

        # SIS SSA test
        net_sis = NetworkEpidemicModel(
            g; model_type = :SIS, beta = 0.1, gamma = 0.25,
            initial_infected = [1, 2]
        )
        ssa_sis = simulate_network_ssa(net_sis; tmax = 10.0, rng = Xoshiro(7))
        @test all(
            k -> ssa_sis.S_count[k] + ssa_sis.I_count[k] == 10 &&
                ssa_sis.R_count[k] == 0, eachindex(ssa_sis.times)
        )

        ens = simulate_network_ssa_ensemble(
            net; n_replicates = 30, tmax = 30.0,
            rng = Xoshiro(123)
        )
        @test ens.mean_final_size > 4.0
        @test 0.0 <= ens.outbreak_probability <= 1.0
    end
end
