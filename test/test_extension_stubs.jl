@testset "Weak-dependency extension stubs before loading" begin
    mh = MultiHostEnvModel(; beta=[0.4 0.1; 0.1 0.2], gamma=[0.2, 0.2], N0=[1.0, 1.0])
    cwd = CWDPrionModel()
    prob = DiseaseManagementProblem(cwd,
                                    [:bau => no_intervention,
                                     :cull => CullingAction(0.3; selective=true)],
                                    [:low => (; tau_E=0.25), :high => (; tau_E=0.10)];
                                    tspan=(0.0, 5.0), dt=0.1)

    err_sc = try
        epidemic_ode_problem(mh)
        nothing
    catch e
        e
    end
    @test err_sc isa MissingEpidemiologyExtensionError
    @test err_sc.operation === :epidemic_ode_problem
    @test err_sc.package === :SciMLBase
    @test occursin("SciMLBase", sprint(showerror, err_sc))

    err_da = try
        disease_decision_problem(prob)
        nothing
    catch e
        e
    end
    @test err_da isa MissingEpidemiologyExtensionError
    @test err_da.operation === :disease_decision_problem
    @test err_da.package === :DecisionAnalysis
    @test occursin("DecisionAnalysis", sprint(showerror, err_da))

    err_em = try
        sentinel_surveillance_channel((; absent=0.0, endemic=0.1);
                                      n_sampled=20, sensitivity=0.85, specificity=0.99)
        nothing
    catch e
        e
    end
    @test err_em isa MissingEpidemiologyExtensionError
    @test err_em.operation === :sentinel_surveillance_channel
    @test err_em.package === :EcologicalMonitoring
    @test occursin("EcologicalMonitoring", sprint(showerror, err_em))
end
