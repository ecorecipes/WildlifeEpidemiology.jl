@testset "Next-Generation Matrix, Type-Reproduction, and Seasonal Floquet R0" begin
    @testset "next_generation_matrix" begin
        F = [0.36 0.14 0.02; 0.18 0.22 0.04; 0.1 0.08 0.03]
        V = Diagonal([0.25, 0.3, 0.4])
        ngm = next_generation_matrix(
            F, Matrix(V);
            names = [:reservoir, :secondary, :spillover]
        )
        @test ngm.K ≈ F * inv(Matrix(V)) atol = 1.0e-13
        @test ngm.r0 > 1.0
        @test sum(ngm.dominant_eigenvector) ≈ 1.0 atol = 1.0e-13
        @test dot(ngm.left_eigenvector, ngm.dominant_eigenvector) ≈ 1.0 atol = 1.0e-13
        @test ngm.K * ngm.dominant_eigenvector ≈ ngm.r0 .* ngm.dominant_eigenvector atol = 1.0e-12
        @test sum(ngm.elasticity) ≈ 1.0 atol = 1.0e-12

        # Domain error checks
        @test_throws TransmissionDomainError next_generation_matrix(
            [-0.1 0.0; 0.0 0.2],
            [1.0 0.0; 0.0 1.0]
        )
        @test_throws TransmissionDomainError next_generation_matrix(
            [0.2 0.0; 0.0 0.2],
            [0.0 0.0; 0.0 1.0]
        )
        @test_throws TransmissionDomainError next_generation_matrix(
            [0.2 0.0; 0.0 0.2],
            [1.0 2.0; 0.0 1.0]
        )
    end

    @testset "type_reproduction_number (Roberts & Heesterbeek 2003)" begin
        F = [0.36 0.14 0.02; 0.18 0.22 0.04; 0.1 0.08 0.03]
        V = Matrix(Diagonal([0.25, 0.3, 0.4]))
        ngm = next_generation_matrix(F, V; names = [:reservoir, :secondary, :spillover])

        t1 = type_reproduction_number(ngm, :reservoir)
        @test t1.controllable
        @test t1.T_type > 1.0
        @test t1.critical_control_effort ≈ 1.0 - 1.0 / t1.T_type atol = 1.0e-13
        @test critical_vaccination_fraction(t1) ≈ t1.critical_control_effort atol = 1.0e-13

        # Scaling targeted reservoir row of K by (1 - p_c) = 1 / T_1 drives community R0 to 1!
        K_ctrl = copy(ngm.K)
        K_ctrl[1, :] .*= (1.0 - t1.critical_control_effort)
        @test maximum(abs, eigvals(K_ctrl)) ≈ 1.0 atol = 1.0e-11

        # Uncontrollable target when untargeted reservoir has R0 >= 1
        F_unc = [0.5 0.1; 0.15 0.05]
        V_unc = Matrix(Diagonal([0.25, 0.3]))
        ngm_unc = next_generation_matrix(F_unc, V_unc; names = [:reservoir, :spillover])
        t_sp = type_reproduction_number(ngm_unc, :spillover)
        @test !t_sp.controllable
        @test isinf(t_sp.T_type)
        @test isinf(t_sp.critical_control_effort)
        @test isinf(critical_vaccination_fraction(t_sp))
    end

    @testset "seasonal_floquet_r0 (Bacaër & Guernaoui 2006)" begin
        # Constant parameters must match static NGM R0 to < 1e-10
        F_const = [0.0 1.8; 0.9 0.0]
        V_const = [0.5 0.0; 0.0 2.0]
        r0_static = next_generation_matrix(F_const, V_const).r0
        sf_const = seasonal_floquet_r0(t -> F_const, t -> V_const, 1.0; n_steps = 100)
        @test sf_const.converged
        @test sf_const.r0 ≈ r0_static atol = 1.0e-10
        @test sf_const.time_averaged_r0 ≈ r0_static atol = 1.0e-10

        # Seasonal vector-borne forcing increases Floquet R0 above time-averaged R0!
        sf_seas = seasonal_floquet_r0(
            t -> [
                0.0 1.8 * (1.0 + 0.85 * cos(2π * t));
                0.9 * (1.0 + 0.85 * cos(2π * t)) 0.0
            ],
            t -> V_const, 1.0; n_steps = 200
        )
        @test sf_seas.converged
        @test sf_seas.r0 > sf_seas.time_averaged_r0
        @test maximum(abs, eigvals(sf_seas.monodromy_at_r0)) ≈ 1.0 atol = 1.0e-9

        # Scalar 1D periodic system equals exact time average
        sf_1d = seasonal_floquet_r0(
            t -> 0.8 * (1.0 + 0.5 * sin(2π * t)), t -> 0.4, 1.0;
            n_steps = 120
        )
        @test sf_1d.r0 ≈ 2.0 atol = 1.0e-10

        # Zero F gives R0 == 0
        sf_zero = seasonal_floquet_r0(t -> zeros(2, 2), t -> V_const, 1.0)
        @test sf_zero.r0 == 0.0
    end

    @testset "critical vaccination & culling thresholds" begin
        @test critical_vaccination_fraction(2.5) ≈ 0.6 atol = 1.0e-14
        @test critical_vaccination_fraction(2.5; efficacy = 0.8) ≈ 0.75 atol = 1.0e-14
        @test critical_vaccination_fraction(0.8) == 0.0
        @test critical_culling_threshold(; beta = 0.005, gamma = 0.2, mu = 0.05, alpha = 0.05) ≈
            60.0 atol = 1.0e-13
        cc = critical_culling_threshold(2.0, 100.0)
        @test cc.critical_density ≈ 50.0
        @test cc.cull_fraction ≈ 0.5
        @test_throws TransmissionDomainError critical_vaccination_fraction(
            2.0;
            efficacy = 0.0
        )
    end

    @testset "AD through shared next_generation_matrix (ORG-014, 060, 064)" begin
        sigma, gamma, mu = 0.2, 0.15, 0.02
        V_seir = [sigma + mu 0.0; -sigma gamma + mu]
        dR0 = ForwardDiff.derivative(
            b -> next_generation_matrix([0.0 b; 0.0 0.0], V_seir).r0,
            0.8
        )
        @test isapprox(dR0, sigma / ((sigma + mu) * (gamma + mu)); rtol = 1.0e-10)
    end
end
