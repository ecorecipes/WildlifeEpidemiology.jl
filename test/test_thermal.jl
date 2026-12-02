@testset "Thermal performance curves and climate-driven R0(T)" begin
    @testset "BriereTPC" begin
        b1 = BriereTPC(1.93e-4, 12.22, 37.46)
        @test evaluate_tpc(b1, 12.22) == 0.0
        @test evaluate_tpc(b1, 5.0) == 0.0
        @test evaluate_tpc(b1, 37.46) == 0.0
        @test evaluate_tpc(b1, 45.0) == 0.0
        @test b1(25.0) == evaluate_tpc(b1, 25.0)
        @test b1(25.0) > 0.0

        opt = tpc_optimum(b1)
        @test 12.22 < opt.Topt < 37.46
        @test abs(tpc_derivative(b1, opt.Topt)) < 1.0e-12
        @test tpc_derivative(b1, opt.Topt - 1.0) > 0.0
        @test tpc_derivative(b1, opt.Topt + 1.0) < 0.0

        br = tpc_thermal_breadth(b1; fraction = 0.5)
        @test br.Tlow < opt.Topt < br.Thigh
        @test br.breadth ≈ br.Thigh - br.Tlow
        @test b1(br.Tlow) ≈ 0.5 * opt.rmax atol = 1.0e-9
        @test b1(br.Thigh) ≈ 0.5 * opt.rmax atol = 1.0e-9

        @test_throws ThermalDomainError BriereTPC(-1.0, 10.0, 30.0)
        @test_throws ThermalDomainError BriereTPC(1.0e-4, 30.0, 20.0)
        @test_throws ThermalDomainError BriereTPC(1.0e-4, 10.0, 30.0; m = 0.0)
    end

    @testset "QuadraticTPC" begin
        q = QuadraticTPC(8.49e-4, 17.05, 35.83)
        @test q(17.05) == 0.0
        @test q(35.83) == 0.0
        @test q(10.0) == 0.0
        @test q(40.0) == 0.0
        opt = tpc_optimum(q)
        @test opt.Topt ≈ 0.5 * (17.05 + 35.83)
        @test opt.rmax ≈ 8.49e-4 * (0.5 * (35.83 - 17.05))^2
        @test abs(tpc_derivative(q, opt.Topt)) < 1.0e-12

        br = tpc_thermal_breadth(q; fraction = 0.5)
        @test br.breadth ≈ (35.83 - 17.05) * sqrt(0.5) atol = 1.0e-12
        @test q(br.Tlow) ≈ 0.5 * opt.rmax atol = 1.0e-12
        @test q(br.Thigh) ≈ 0.5 * opt.rmax atol = 1.0e-12

        @test_throws ThermalDomainError QuadraticTPC(0.0, 10.0, 30.0)
        @test_throws ThermalDomainError QuadraticTPC(1.0e-3, 30.0, 30.0)
    end

    @testset "GaussianTPC" begin
        g = GaussianTPC(0.85, 24.0, 5.5)
        opt = tpc_optimum(g)
        @test opt.Topt == 24.0
        @test opt.rmax == 0.85
        @test g(24.0) == 0.85
        @test abs(tpc_derivative(g, 24.0)) < 1.0e-14
        br = tpc_thermal_breadth(g; fraction = 0.5)
        @test br.breadth ≈ 2.0 * 5.5 * sqrt(2.0 * log(2.0)) atol = 1.0e-12
        @test g(br.Tlow) ≈ 0.5 * 0.85 atol = 1.0e-12
        @test g(br.Thigh) ≈ 0.5 * 0.85 atol = 1.0e-12

        @test_throws ThermalDomainError GaussianTPC(-1.0, 20.0, 5.0)
        @test_throws ThermalDomainError GaussianTPC(1.0, 20.0, 0.0)
    end

    @testset "SharpeSchoolfieldTPC" begin
        ss = SharpeSchoolfieldTPC(1.0, 0.65, 3.2, 31.0, 20.0)
        opt = tpc_optimum(ss)
        @test 20.0 < opt.Topt < 35.0
        @test abs(tpc_derivative(ss, opt.Topt)) < 1.0e-10
        @test ss(opt.Topt) > ss(opt.Topt - 0.5)
        @test ss(opt.Topt) > ss(opt.Topt + 0.5)

        br = tpc_thermal_breadth(ss; fraction = 0.5)
        @test br.Tlow < opt.Topt < br.Thigh
        @test ss(br.Tlow) ≈ 0.5 * opt.rmax atol = 1.0e-8
        @test ss(br.Thigh) ≈ 0.5 * opt.rmax atol = 1.0e-8

        # High temperature numerical stability (no NaN / Inf)
        @test isfinite(ss(100.0)) && ss(100.0) >= 0.0

        @test_throws ThermalDomainError SharpeSchoolfieldTPC(1.0, 2.0, 1.5, 30.0, 20.0)
        @test_throws ThermalDomainError ss(-300.0)
    end

    @testset "thermal_r0_curve (Mordecai mechanistic & callable)" begin
        Ts = collect(10.0:0.5:40.0)
        a_tpc = BriereTPC(2.02e-4, 13.35, 40.08)
        bc_tpc = QuadraticTPC(8.49e-4, 17.05, 35.83)
        pdr_tpc = BriereTPC(6.65e-5, 10.68, 45.9)
        lf_tpc = QuadraticTPC(1.48e-1, 9.16, 37.73)
        efd_tpc = BriereTPC(8.56e-3, 14.58, 34.61)
        pea_tpc = QuadraticTPC(5.99e-3, 13.56, 38.29)
        mdr_tpc = BriereTPC(7.86e-5, 11.36, 39.17)

        curve = thermal_r0_curve(
            Ts; a = a_tpc, bc = bc_tpc, pdr = pdr_tpc, lifespan = lf_tpc,
            EFD = efd_tpc, pEA = pea_tpc, MDR = mdr_tpc,
            density_scale = 0.02, r_h = 0.14
        )
        @test 26.0 < curve.Topt < 31.0
        @test curve.r0_max > 2.0
        @test 17.0 < curve.Tmin_persistence < curve.Topt < curve.Tmax_persistence < 35.0
        @test maximum(curve.relative_r0) <= 1.0 + 1.0e-12
        @test curve.breadth_half_max > 0.0
        @test Tables.istable(ThermalR0Curve)
        @test length(collect(Tables.rows(curve))) == length(Ts)

        # Cycle convention equals square of next_generation convention
        curve_cyc = thermal_r0_curve(
            Ts; a = a_tpc, bc = bc_tpc, pdr = pdr_tpc, lifespan = lf_tpc,
            EFD = efd_tpc, pEA = pea_tpc, MDR = mdr_tpc,
            density_scale = 0.02, r_h = 0.14,
            generation_convention = :cycle
        )
        @test curve_cyc.r0 ≈ curve.r0 .^ 2 atol = 1.0e-10
        @test curve_cyc.Topt ≈ curve.Topt atol = 1.0e-5

        # Custom ectotherm R0(T) callable
        ect = thermal_r0_curve(
            T -> 3.0 * GaussianTPC(1.0, 18.0, 4.0)(T),
            collect(5.0:0.5:35.0)
        )
        @test ect.Topt ≈ 18.0 atol = 1.0e-6
        @test ect.r0_max ≈ 3.0 atol = 1.0e-9

        @test_throws ThermalDomainError thermal_r0_curve(
            [10.0, 20.0]; a = 0.2, bc = 0.5,
            pdr = 0.1, mu_v = 0.1
        )
    end
end
