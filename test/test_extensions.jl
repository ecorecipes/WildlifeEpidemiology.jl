@testset "Weak-dependency extensions, EcologicalInterfaces, Tables, and show" begin
    @testset "ResilienceCore extension (linearise & provenance ledgers)" begin
        # 1. MultiHostEnvModel at DFE (stable when R0 < 1, unstable when R0 > 1)
        mh_sub = MultiHostEnvModel(;
            beta = [0.001 0.0002; 0.0002 0.0005], gamma = [0.3, 0.3],
            mu = [0.02, 0.02], N0 = [100.0, 50.0], shedding = [0.1, 0.05],
            env_transmission = [0.0001, 0.00005], env_decay = 0.5
        )
        @test multihost_ngm(mh_sub).r0 < 1.0
        cj_sub = ResilienceCore.linearise(mh_sub)
        @test cj_sub isa ResilienceCore.ContinuousJacobian
        @test ResilienceCore.isstable(cj_sub)
        @test ResilienceCore.resilience(cj_sub) > 0.0
        @test isfinite(ResilienceCore.reactivity(cj_sub))

        mh_sup = MultiHostEnvModel(;
            beta = [0.006 0.001; 0.001 0.002], gamma = [0.2, 0.2],
            mu = [0.02, 0.02], N0 = [100.0, 50.0]
        )
        @test multihost_ngm(mh_sup).r0 > 1.0
        cj_sup = ResilienceCore.linearise(mh_sup)
        @test !ResilienceCore.isstable(cj_sup)

        # Direct central finite-difference linearise(model, u_eq; t, fd_eps) vs AD & analytical DFE Jacobian
        dfe_sub = multihost_dfe(mh_sub)
        cj_sub_fd = ResilienceCore.linearise(mh_sub, dfe_sub; t = 0.0, fd_eps = 1.0e-6)
        @test cj_sub_fd isa ResilienceCore.ContinuousJacobian
        @test ResilienceCore.operator(cj_sub_fd) ≈ ResilienceCore.operator(cj_sub) atol = 1.0e-8
        @test ResilienceCore.isstable(cj_sub_fd)
        @test ResilienceCore.resilience(cj_sub_fd) ≈ ResilienceCore.resilience(cj_sub) atol = 1.0e-8
        @test ResilienceCore.reactivity(cj_sub_fd) ≈ ResilienceCore.reactivity(cj_sub) atol = 1.0e-8

        # Exact analytical DFE Jacobian check: infected subblock [I1, I2, W] == F - V, demographic diag == -mu
        ngm_sub = multihost_ngm(mh_sub)
        J_sub = ResilienceCore.operator(cj_sub)
        J_sub_fd = ResilienceCore.operator(cj_sub_fd)
        inf_idx = [3, 4, 7]
        @test J_sub[inf_idx, inf_idx] ≈ ngm_sub.F - ngm_sub.V atol = 1.0e-12
        @test J_sub_fd[inf_idx, inf_idx] ≈ ngm_sub.F - ngm_sub.V atol = 1.0e-8
        @test J_sub[1, 1] ≈ -0.02 atol = 1.0e-12
        @test J_sub[2, 2] ≈ -0.02 atol = 1.0e-12
        @test J_sub[5, 5] ≈ -0.02 atol = 1.0e-12
        @test J_sub[6, 6] ≈ -0.02 atol = 1.0e-12

        # R0 < 1 <=> max Re(lambda(J)) < 0 across subcritical and supercritical sweep (AD and FD)
        for scale in (0.3, 0.7, 0.95, 1.05, 1.5, 2.2)
            mh_s = MultiHostEnvModel(;
                beta = scale .* [0.0025 0.0004; 0.0004 0.0012],
                gamma = [0.25, 0.25], mu = [0.02, 0.02], N0 = [100.0, 50.0],
                shedding = [0.08, 0.04], env_transmission = [0.0001, 0.00005],
                env_decay = 0.5
            )
            r0_s = multihost_ngm(mh_s).r0
            u_dfe = multihost_dfe(mh_s)
            cj_ad = ResilienceCore.linearise(mh_s, u_dfe)
            cj_fd = ResilienceCore.linearise(mh_s, u_dfe; fd_eps = 1.0e-6)
            max_re_ad = maximum(real, eigvals(ResilienceCore.operator(cj_ad)))
            max_re_fd = maximum(real, eigvals(ResilienceCore.operator(cj_fd)))
            @test max_re_fd ≈ max_re_ad atol = 1.0e-8
            @test (r0_s < 1.0) == (max_re_ad < 0.0)
            @test (r0_s < 1.0) == (max_re_fd < 0.0)
            @test ResilienceCore.isstable(cj_fd) == (r0_s < 1.0)
        end

        # Time-varying forcing evaluated at explicit t
        mh_seas = MultiHostEnvModel(;
            beta = 0.002, gamma = 0.3, mu = 0.02, N0 = 100.0,
            beta_fn = t -> 0.002 * (1.0 + 0.8 * cos(2 * pi * t))
        )
        dfe_seas = multihost_dfe(mh_seas)
        cj_t0 = ResilienceCore.linearise(mh_seas, dfe_seas; t = 0.0, fd_eps = 1.0e-6)
        cj_t05 = ResilienceCore.linearise(mh_seas, dfe_seas; t = 0.5, fd_eps = 1.0e-6)
        @test !ResilienceCore.isstable(cj_t0)   # peak season R0 > 1
        @test ResilienceCore.isstable(cj_t05)   # trough season R0 < 1
        @test_throws ArgumentError ResilienceCore.linearise(mh_sub, dfe_sub; fd_eps = -1.0e-6)
        @test_throws ArgumentError ResilienceCore.linearise(
            mh_sub, dfe_sub .+ 5.0; fd_eps = 1.0e-6, check = true
        )

        # 2. AndersonMayMacroparasiteModel at endemic equilibrium
        am = AndersonMayMacroparasiteModel(;
            a = 1.5, b = 0.5, alpha = 0.02, delta = 0.0,
            lambda = 8.0, mu = 0.8, gamma = 5.0, beta = 0.05,
            k = 0.8, H0 = 80.0, M0 = 15.0
        )
        cj_am = ResilienceCore.linearise(am)
        @test ResilienceCore.isstable(cj_am)
        @test ResilienceCore.resilience(cj_am) > 0.0
        # Trace of Anderson-May 2D Jacobian at endemic equilibrium is -(a - b)/k = -1.0/0.8 = -1.25
        @test tr(ResilienceCore.operator(cj_am)) ≈ -(1.5 - 0.5) / 0.8 atol = 1.0e-10

        # 3. RossMacdonaldModel at DFE
        rm_sub = RossMacdonaldModel(; a = 0.1, b = 0.2, c = 0.2, r = 0.2, mu_v = 0.2, M = 1.0, H = 1.0)
        cj_rm = ResilienceCore.linearise(rm_sub)
        @test ResilienceCore.isstable(cj_rm)

        # 4. CWDPrionModel at DFE (controlled vs uncontrolled)
        cwd_base = CWDPrionModel()
        @test !ResilienceCore.isstable(ResilienceCore.linearise(cwd_base))
        cwd_erad = CWDPrionModel(;
            beta_direct = 0.0001, gamma_env = 0.0001, tau_E = 0.5,
            harvest_infected = 0.8
        )
        @test cwd_ngm(cwd_erad).r0 < 1.0
        @test ResilienceCore.isstable(ResilienceCore.linearise(cwd_erad))

        # 5. CoinfectionModel at resident equilibrium
        sis = CoinfectionModel(;
            variant = :SIS, beta1 = 0.6, beta2 = 0.18, gamma1 = 0.25,
            gamma2 = 0.25, sigma12 = 2.2, mu = 0.02
        )
        eq1 = coinfection_resident_equilibrium(sis; resident = 1)
        cj_co = ResilienceCore.linearise(sis, eq1.state)
        @test !ResilienceCore.isstable(cj_co)  # pathogen 2 invades!

        # Provenance events & ledgers
        for obj in (multihost_ngm(mh_sub), mh_sub, am, rm_sub, cwd_base)
            evs = ResilienceCore.derivation_events(obj)
            led = ResilienceCore.derivation_ledger(obj)
            @test length(evs) == 1
            @test led isa ResilienceCore.ModelLedger
        end
    end

    @testset "SciMLBase extension (epidemic_ode_problem)" begin
        mh = MultiHostEnvModel(; beta = 0.004, gamma = 0.25, mu = 0.02, N0 = 100.0, I0 = 2.0)
        am = AndersonMayMacroparasiteModel(;
            a = 1.5, b = 0.5, alpha = 0.02, lambda = 8.0, mu = 0.8,
            gamma = 5.0, beta = 0.05, k = 0.8
        )
        rm = RossMacdonaldModel(;
            a = 0.3, b = 0.5, c = 0.4, r = 0.05, mu_v = 0.1, nu_v = 0.1, M = 4.0,
            H = 1.0
        )
        cwd = CWDPrionModel()
        coinf = CoinfectionModel(;
            variant = :SIS, beta1 = 0.5, beta2 = 0.4, gamma1 = 0.2,
            gamma2 = 0.2
        )
        net = NetworkEpidemicModel(complete_graph(5); beta = 0.1, gamma = 0.2)

        for mod in (mh, am, rm, cwd, coinf, net)
            prob = epidemic_ode_problem(mod)
            @test prob isa SciMLBase.ODEProblem
            du = similar(prob.u0)
            prob.f(du, prob.u0, prob.p, first(prob.tspan))
            @test all(isfinite, du)
        end

        # Verify SciMLBase ODEProblem -> ResilienceCore.linearise route works end-to-end!
        prob_cwd = epidemic_ode_problem(cwd)
        cj_via_sciml = ResilienceCore.linearise(prob_cwd, cwd_dfe(cwd))
        cj_direct = ResilienceCore.linearise(cwd)
        @test ResilienceCore.operator(cj_via_sciml) ≈ ResilienceCore.operator(cj_direct) atol = 1.0e-12
    end

    @testset "DecisionAnalysis & EcologicalMonitoring extensions (CWD + Sentinel EVSI)" begin
        cwd = CWDPrionModel()
        actions = [
            :bau => no_intervention,
            :selective_cull =>
                CullingAction(0.45; selective = true, bycatch_rate = 0.02),
            :carcass_biosec => BiosecurityAction(0.85),
            :vaccination => VaccinationAction(0.18),
            :integrated => CompositeDiseaseAction(
                :integrated,
                [
                    CullingAction(0.35; selective = true),
                    BiosecurityAction(0.8),
                ]
            ),
        ]
        scenarios = [
            :absent => (; I0 = 0.0, E0 = 0.0),
            :low_prev => (; I0 = 15.0, E0 = 5.0),
            :endemic => (; I0 = 100.0, E0 = 40.0),
        ]
        costs = Dict(
            :bau => 0.0, :selective_cull => 45.0, :carcass_biosec => 30.0,
            :vaccination => 55.0, :integrated => 75.0
        )
        prob = DiseaseManagementProblem(
            cwd, actions, scenarios;
            weights = [0.5, 0.3, 0.2],
            tspan = (0.0, 25.0), dt = 0.05,
            action_costs = costs,
            utility = :final_healthy
        )

        # EcologicalInterfaces verbs on DiseaseManagementProblem
        @test length(draw_weights(prob)) == 3
        @test sum(draw_weights(prob)) ≈ 1.0
        @test haskey(parameter_draws(prob), :I0)
        sim_one = simulate(
            apply_action(
                with_parameters(prob, (; I0 = 15.0)),
                :carcass_biosec
            )
        )
        @test haskey(outcome(prob, sim_one), :final_healthy)

        dp = disease_decision_problem(prob; baseline = :bau)
        @test dp isa DecisionAnalysis.DecisionProblem
        res_eu = DecisionAnalysis.decide(dp, DecisionAnalysis.MaxExpectedUtility())
        @test res_eu isa DecisionAnalysis.DecisionResult
        @test DecisionAnalysis.evpi(dp) >= 0.0

        # Sentinel surveillance ObservationChannel -> Bayesian freedom-from-disease & EVSI!
        ch = sentinel_surveillance_channel(
            (; absent = 0.0, low_prev = 0.02, endemic = 0.15);
            n_sampled = 40, sensitivity = 0.85,
            specificity = 0.995
        )
        @test ch isa EcologicalMonitoring.ObservationChannel{Float64}
        @test ch.states == [:absent, :low_prev, :endemic]
        @test ch.observations == [:none_detected, :detected]

        post_free = EcologicalMonitoring.posterior_belief(
            [0.5, 0.3, 0.2], ch,
            :none_detected
        )
        @test post_free[1] > 0.5  # negative survey boosts freedom-from-disease belief!
        @test EcologicalMonitoring.shannon_mutual_information([0.5, 0.3, 0.2], ch) > 0.0

        # Exact Rational channel preservation!
        ch_rat = sentinel_surveillance_channel(
            (; absent = 0 // 1, present = 1 // 10);
            n_sampled = 5, sensitivity = 4 // 5,
            specificity = 1 // 1, obs_mode = :counts
        )
        @test ch_rat isa EcologicalMonitoring.ObservationChannel{Rational{Int}}
        @test sum(ch_rat.likelihood[:, 2]) == 1 // 1
        @test ch_rat.likelihood[1, 1] == 1 // 1

        # Wire ObservationChannel directly into DecisionAnalysis.Experiment & EVSI!
        exp_surv = DecisionAnalysis.Experiment(ch; cost = 10.0)
        v_evsi = DecisionAnalysis.evsi(dp, exp_surv)
        @test 0.0 <= v_evsi <= DecisionAnalysis.evpi(dp) + 1.0e-10
    end

    @testset "Base.show displays" begin
        objs = Any[
            BriereTPC(1.0e-4, 10.0, 35.0),
            QuadraticTPC(1.0e-3, 15.0, 35.0),
            GaussianTPC(1.0, 22.0, 5.0),
            SharpeSchoolfieldTPC(1.0, 0.65, 3.0, 30.0, 20.0),
            next_generation_matrix([0.4 0.1; 0.1 0.2], [0.2 0.0; 0.0 0.2]),
            MultiHostEnvModel(; beta = 0.4, gamma = 0.2),
            AndersonMayMacroparasiteModel(;
                a = 1.5, b = 0.5, alpha = 0.02, lambda = 8.0,
                mu = 0.8, gamma = 5.0, beta = 0.05, k = 0.8
            ),
            RossMacdonaldModel(;
                a = 0.3, b = 0.5, c = 0.4, r = 0.05, mu_v = 0.1, M = 2.0,
                H = 1.0
            ),
            CWDPrionModel(),
            CoinfectionModel(;
                variant = :SIS, beta1 = 0.5, beta2 = 0.4, gamma1 = 0.2,
                gamma2 = 0.2
            ),
            NetworkEpidemicModel(complete_graph(4); beta = 0.1, gamma = 0.2),
        ]
        for obj in objs
            @test !isempty(sprint(show, obj))
        end
    end
end
