# Algebraic and mathematical invariants documented in docs/src/categorical.md.

@testset "Algebraic laws and categorical invariants" begin
    @testset "1. Positive-cone NGM splitting: Perron-Frobenius threshold & monotonicity" begin
        rng = Xoshiro(2026)
        for trial in 1:15
            n = 3
            F = rand(rng, n, n) .* 0.6
            # Construct a strictly diagonally dominant M-matrix V
            off = rand(rng, n, n) .* 0.15
            for i in 1:n
                off[i, i] = 0.0
            end
            diag_v = vec(sum(off; dims = 1)) .+ 0.3 .+ rand(rng, n) .* 0.5
            V = Diagonal(diag_v) - off

            ngm = next_generation_matrix(F, Matrix(V))
            J = F - Matrix(V)
            s_J = maximum(real, eigvals(J))

            # Exact Perron-Frobenius threshold equivalence: R0 < 1 <=> s(F - V) < 0
            if abs(ngm.r0 - 1.0) > 1.0e-8
                @test (ngm.r0 < 1.0) == (s_J < 0.0)
                @test (ngm.r0 > 1.0) == (s_J > 0.0)
            end

            # Scaling F by 1 / R0 places s(F/R0 - V) identically at 0!
            if ngm.r0 > 1.0e-8
                s_crit = maximum(real, eigvals((F ./ ngm.r0) - Matrix(V)))
                @test abs(s_crit) < 1.0e-11
            end

            # Exact scaling homogeneity: R0(a*F, b*V) == (a/b) * R0(F, V)
            ngm_scaled = next_generation_matrix(2.5 .* F, 1.25 .* Matrix(V))
            @test ngm_scaled.r0 ≈ 2.0 * ngm.r0 atol = 1.0e-12

            # Monotonicity in F and inverse monotonicity in diagonal V
            dF = rand(rng, n, n) .* 0.1
            dV = Diagonal(rand(rng, n) .* 0.2)
            @test next_generation_matrix(F .+ dF, Matrix(V)).r0 >= ngm.r0 - 1.0e-12
            @test next_generation_matrix(F, Matrix(V + dV)).r0 <= ngm.r0 + 1.0e-12

            # Elasticity sums to 1 whenever R0 > 0
            if ngm.r0 > 1.0e-10
                @test sum(ngm.elasticity) ≈ 1.0 atol = 1.0e-11
            end

            # Exact Roberts-Heesterbeek identity: T_1 > 1 <=> R0 > 1 whenever untargeted R0 < 1
            tr1 = type_reproduction_number(ngm, 1)
            if tr1.controllable && abs(ngm.r0 - 1.0) > 1.0e-8
                @test (tr1.T_type > 1.0) == (ngm.r0 > 1.0)
                @test (tr1.T_type < 1.0) == (ngm.r0 < 1.0)
                if tr1.T_type > 1.0
                    K_mod = copy(ngm.K)
                    K_mod[1, :] ./= tr1.T_type
                    @test maximum(abs, eigvals(K_mod)) ≈ 1.0 atol = 1.0e-10
                end
            end
        end
    end

    @testset "2. Exact Jacobian = F - V splitting across dynamical models" begin
        # MultiHostEnvModel SEIR + W
        mh = MultiHostEnvModel(;
            compartment_type = :SEIR,
            beta = [0.005 0.001; 0.002 0.003],
            sigma = [0.3, 0.25], gamma = [0.2, 0.18],
            mu = [0.02, 0.015], alpha = [0.05, 0.02],
            N0 = [80.0, 50.0], shedding = [0.7, 0.3],
            env_transmission = [0.0004, 0.0002], env_decay = 0.2
        )
        dfe = multihost_dfe(mh)
        J_full = ForwardDiff.jacobian(x -> multihost_rhs(mh, x, 0.0), dfe)
        # Infected indices for 2-species SEIR+W are [E1, E2, I1, I2, W] = [3, 4, 5, 6, 9]
        inf_idx = [3, 4, 5, 6, 9]
        ngm_mh = multihost_ngm(mh)
        @test J_full[inf_idx, inf_idx] ≈ (ngm_mh.F - ngm_mh.V) atol = 1.0e-13

        # RossMacdonaldModel with EIP
        rm = RossMacdonaldModel(;
            a = 0.3, b = [0.5, 0.3], c = [0.4, 0.15], r = [0.05, 0.08],
            mu_v = 0.1, nu_v = 0.1, M = 4.0, H = [1.0, 2.0]
        )
        J_rm = ForwardDiff.jacobian(x -> ross_macdonald_rhs(rm, x, 0.0), zeros(4))
        ngm_rm = ross_macdonald_ngm(rm)
        @test J_rm ≈ (ngm_rm.F - ngm_rm.V) atol = 1.0e-13

        # CWDPrionModel infected block [I, E] = [2, 4]
        cwd = CWDPrionModel(; carcass_removal = 0.4, harvest_infected = 0.2)
        J_cwd = ForwardDiff.jacobian(x -> cwd_rhs(cwd, x, 0.0), cwd_dfe(cwd))
        ngm_cwd = cwd_ngm(cwd)
        @test J_cwd[[2, 4], [2, 4]] ≈ (ngm_cwd.F - ngm_cwd.V) atol = 1.0e-13
    end

    @testset "3. Exact stoichiometric conservation, positivity, and Floquet reduction" begin
        # Closed multi-host SIR, SEIR & SIRS conserve each species' population to < 1e-13 (relative & unit-scale)
        for ctype in (:SIR, :SEIR, :SIRS)
            mh_cl = MultiHostEnvModel(;
                compartment_type = ctype,
                beta = [0.4 0.1; 0.2 0.3],
                sigma = [0.25, 0.2], gamma = [0.18, 0.22],
                omega = [0.04, 0.03], N0 = [1.0, 0.6],
                I0 = [0.03, 0.01]
            )
            sim = simulate_multihost(mh_cl; tspan = (0.0, 50.0), dt = 0.02)
            @test maximum(abs.(sim.total_population[:, 1] .- 1.0)) < 1.0e-13
            @test maximum(abs.(sim.total_population[:, 2] .- 0.6)) < 1.0e-13
            @test minimum(sim.states) >= -1.0e-14
        end

        # Closed SIS & SIR coinfection conserve total host population to < 1e-13
        for v in (:SIS, :SIR)
            co = CoinfectionModel(;
                variant = v, beta1 = 0.55, beta2 = 0.45, gamma1 = 0.2,
                gamma2 = 0.18, sigma12 = 0.4, sigma21 = 1.5, N0 = 1.0,
                I1_0 = 0.02, I2_0 = 0.02
            )
            sim = simulate_coinfection(co; tspan = (0.0, 50.0), dt = 0.02)
            @test maximum(abs.(sim.total_population .- 1.0)) < 1.0e-13
            @test minimum(sim.states) >= -1.0e-14
        end

        # Seasonal Floquet R0 reduces to static NGM R0 (< 1e-10) and obeys ρ(Φ(T;1)) < 1 <=> R0 < 1
        F0 = [0.2 0.5; 0.4 0.1]
        V0 = [0.4 0.0; -0.1 0.6]
        r0_stat = next_generation_matrix(F0, V0).r0
        sf = seasonal_floquet_r0(t -> F0, t -> V0, 2.0; n_steps = 120)
        @test abs(sf.r0 - r0_stat) < 1.0e-10
        @test (maximum(abs, eigvals(sf.monodromy_at_one)) < 1.0) == (sf.r0 < 1.0)

        # Subcritical periodic case
        sf_sub = seasonal_floquet_r0(
            t -> 0.3 .* F0 .* (1.0 + 0.5 * cos(2π * t)),
            t -> V0, 1.0; n_steps = 150
        )
        @test sf_sub.r0 < 1.0
        @test maximum(abs, eigvals(sf_sub.monodromy_at_one)) < 1.0
    end

    @testset "4. Thermal performance positivity, compact support, and unimodality" begin
        for tpc in (
                BriereTPC(1.93e-4, 12.22, 37.46),
                BriereTPC(1.2e-4, 10.0, 38.0; m = 3.0),
                QuadraticTPC(8.49e-4, 17.05, 35.83),
            )
            # Vanish identically outside [Tmin, Tmax]
            for T in (-5.0, 0.0, tpc.Tmin - 2.0, tpc.Tmin, tpc.Tmax, tpc.Tmax + 5.0)
                @test evaluate_tpc(tpc, T) == 0.0
            end
            # Strictly positive on open interior and maximised uniquely at tpc_optimum
            opt = tpc_optimum(tpc)
            grid = range(tpc.Tmin + 0.05, tpc.Tmax - 0.05; length = 200)
            vals = evaluate_tpc(tpc, collect(grid))
            @test all(>(0.0), vals)
            @test all(v -> v <= opt.rmax + 1.0e-14, vals)
            @test abs(tpc_derivative(tpc, opt.Topt)) < 1.0e-12
        end
    end
end
