@testset "Priority 2 Gaps: Logistic/Allee Demography & Apparent Competition Diagnostic" begin
    @testset "Backwards compatibility: default :constant demography unchanged" begin
        m_def = MultiHostEnvModel(;
            species_names = [:reservoir, :native],
            beta = [0.2 0.05; 0.05 0.1],
            gamma = [0.3, 0.3],
            mu = [0.05, 0.05],
            alpha = [0.0, 0.6],
            N0 = [1.0, 1.0],
            shedding = [0.6, 0.1],
            env_transmission = [0.2, 0.5],
            env_decay = 0.5,
        )
        @test m_def.host_demography === :constant
        @test all(==(0.0), m_def.allee_threshold)
        @test all(==(0.0), m_def.allee_a)

        # Constant recruitment > 0 prevents true apparent-competition extinction (N_native > 0)
        sim_c = simulate_multihost(m_def; tspan = (0.0, 120.0), dt = 0.05)
        @test sim_c.total_population[end, 2] > 0.15
    end

    @testset "Logistic host demography: exact DFE, ForwardDiff Jacobian = F - V, SEIR/SIRS" begin
        for ctype in (:SIR, :SIRS, :SEIR)
            m_log = MultiHostEnvModel(;
                species_names = [:focal, :native],
                compartment_type = ctype,
                beta = [0.3 0.1; 0.1 0.2],
                sigma = ctype === :SEIR ? [0.4, 0.4] : nothing,
                gamma = [0.25, 0.25],
                omega = ctype === :SIRS ? [0.1, 0.1] : nothing,
                mu = [0.05, 0.05],
                alpha = [0.0, 0.5],
                vaccination_rate = [0.04, 0.02],
                culling_rate = [0.02, 0.0],
                shedding = [0.5, 0.1],
                env_transmission = [0.2, 0.4],
                env_decay = 0.6,
                host_demography = :logistic,
                intrinsic_growth = [0.6, 0.5],
                carrying_capacity = [1.5, 1.2],
                allee_a = [0.0, 0.06],
                allee_h = [1.0, 0.2],
                N0 = [1.2, 1.0],
                I0 = [0.05, 0.01],
            )
            @test m_log.host_demography === :logistic
            u_dfe = multihost_dfe(m_log)
            rhs_dfe = multihost_rhs(m_log, u_dfe, 0.0)
            @test norm(rhs_dfe) < 1.0e-12

            # Verify ForwardDiff Jacobian of infected block matches F - V identically
            ngm = multihost_ngm(m_log)
            J_full = ForwardDiff.jacobian(u -> multihost_rhs(m_log, u, 0.0), u_dfe)
            inf_idx = ctype === :SEIR ? [3, 4, 5, 6, 9] : [3, 4, 7]
            @test isapprox(J_full[inf_idx, inf_idx], ngm.F - ngm.V; atol = 1.0e-11)
        end

        # Multiplicative strong Allee threshold: exact DFE at K and collapse below A
        m_allee = MultiHostEnvModel(;
            species_names = [:host],
            beta = 0.0,
            gamma = 0.2,
            mu = 0.05,
            host_demography = :logistic,
            intrinsic_growth = 0.8,
            carrying_capacity = 1.0,
            allee_threshold = 0.25,
            N0 = 0.8,
            I0 = 0.0,
        )
        u_dfe_a = multihost_dfe(m_allee)
        @test u_dfe_a[1] ≈ 1.0 atol = 1.0e-12
        @test norm(multihost_rhs(m_allee, u_dfe_a, 0.0)) < 1.0e-12

        # Starting above Allee threshold converges to K = 1.0
        sim_above = simulate_multihost(m_allee; tspan = (0.0, 80.0), dt = 0.05, u0 = [0.4, 0.0, 0.0])
        @test sim_above.total_population[end, 1] ≈ 1.0 atol = 1.0e-3

        # Starting below Allee threshold collapses to 0
        sim_below = simulate_multihost(m_allee; tspan = (0.0, 80.0), dt = 0.05, u0 = [0.15, 0.0, 0.0])
        @test sim_below.total_population[end, 1] < 1.0e-3

        # Validation errors
        @test_throws ArgumentError MultiHostEnvModel(;
            beta = 0.2, gamma = 0.2, host_demography = :invalid
        )
        @test_throws TransmissionDomainError MultiHostEnvModel(;
            beta = 0.2, gamma = 0.2, host_demography = :logistic,
            carrying_capacity = 1.0, allee_threshold = 1.2
        )

        # with_parameters and dilution_effect_sweep preserve logistic demography
        m_upd = with_parameters(m_allee, (; carrying_capacity = [1.5]))
        @test m_upd.host_demography === :logistic
        @test m_upd.carrying_capacity == [1.5]
        @test multihost_dfe(m_upd)[1] ≈ 1.5 atol = 1.0e-12
    end

    @testset "True apparent-competition extinction & apparent_competition_diagnostic" begin
        # Tolerant reservoir host amplifies shared environmental pathogen W and drives
        # vulnerable logistic+Allee native host to deterministic extinction (N_native -> 0)
        m_app = MultiHostEnvModel(;
            species_names = [:reservoir, :native],
            compartment_type = :SIRS,
            beta = [0.25 0.05; 0.05 0.15],
            gamma = [0.25, 0.15],
            omega = [0.35, 0.35],
            mu = [0.05, 0.05],
            alpha = [0.02, 1.4],
            shedding = [1.2, 0.1],
            env_transmission = [0.3, 1.2],
            env_decay = 0.5,
            host_demography = :logistic,
            intrinsic_growth = [0.9, 0.45],
            carrying_capacity = [1.5, 1.0],
            allee_threshold = [0.0, 0.20],
            N0 = [1.4, 0.95],
            I0 = [0.1, 0.01],
            W0 = 0.05,
        )

        diag = apparent_competition_diagnostic(
            m_app, :reservoir, :native;
            tspan = (0.0, 150.0), dt = 0.05, persistence_threshold = 0.05
        )
        @test diag isa ApparentCompetitionDiagnostic
        @test diag.reservoir_species === :reservoir
        @test diag.vulnerable_species === :native
        # Native persists cleanly without reservoir (close to K = 1.0)
        @test diag.baseline_vulnerable_density > 0.85
        # With tolerant reservoir, shared pathogen drives native below Allee & persistence thresholds
        @test diag.cooccurring_vulnerable_density < 0.05
        @test diag.indirect_suppression > 0.95
        @test diag.below_persistence_threshold
        @test diag.below_allee_threshold
        @test diag.vulnerable_allee_threshold ≈ 0.20 atol = 1.0e-9
        @test diag.apparent_extinction
        @test diag.risk_classification === :apparent_extinction
        # Reservoir amplifies community R0 and environmental pool W
        @test diag.community_r0 > diag.baseline_r0
        @test diag.reservoir_amplification_ratio > 1.5
        @test diag.env_pool_cooccurring > diag.env_pool_baseline
        @test diag.env_amplification_ratio > 1.0
        # Sign-dual press inversion risk flagged (shared enemy pool has negative press effect)
        @test diag.indirect_press_effect < 0.0
        @test diag.pool_press_effect <= 0.0
        @test diag.sign_dual_inversion_risk

        # Biosecurity (reducing reservoir shedding by 90%) rescues the vulnerable host!
        m_bio = apply_action(m_app, BiosecurityAction(0.92))
        @test m_bio.host_demography === :logistic
        diag_bio = apparent_competition_diagnostic(
            m_bio, :reservoir, :native;
            tspan = (0.0, 150.0), dt = 0.05, persistence_threshold = 0.05
        )
        @test diag_bio.cooccurring_vulnerable_density > diag.cooccurring_vulnerable_density + 0.5
        @test !diag_bio.apparent_extinction

        # Interior stable suppression (no extinction) verifies exact Jacobian press signs
        m_mod = MultiHostEnvModel(;
            species_names = [:reservoir, :native],
            compartment_type = :SIRS,
            beta = [0.65 0.05; 0.05 0.15],
            gamma = [0.25, 0.25],
            omega = [0.35, 0.35],
            mu = [0.05, 0.05],
            alpha = [0.01, 0.65],
            shedding = [1.4, 0.05],
            env_transmission = [0.45, 0.65],
            env_decay = 0.5,
            host_demography = :logistic,
            intrinsic_growth = [0.7, 0.6],
            carrying_capacity = [1.3, 1.0],
            N0 = [1.3, 1.0],
            I0 = [0.1, 0.02],
            W0 = 0.05,
        )
        diag_mod = apparent_competition_diagnostic(
            m_mod, 1, 2; tspan = (0.0, 150.0), dt = 0.05
        )
        @test diag_mod.cooccurring_vulnerable_density > 0.2
        @test diag_mod.cooccurring_vulnerable_density < diag_mod.baseline_vulnerable_density
        @test diag_mod.indirect_suppression > 0.1
        @test diag_mod.indirect_press_effect < 0.0
        @test diag_mod.pool_press_effect < 0.0
        @test diag_mod.sign_dual_inversion_risk
        @test !diag_mod.apparent_extinction

        # Dilution sweep works cleanly on logistic model
        sw = dilution_effect_sweep(m_mod, :reservoir, [0.5, 1.0, 2.0])
        @test sw.classification === :amplification
        @test sw.r0[end] > sw.r0[1]

        # Plain-text show output
        s = sprint(show, MIME("text/plain"), diag)
        @test occursin("ApparentCompetitionDiagnostic", s)
        @test occursin("apparent_extinction=true", s)
    end
end
