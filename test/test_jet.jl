using JET
using WildlifeEpidemiology
using Test

@testset "JET static analysis" begin
    JET.test_package(WildlifeEpidemiology; target_modules = (WildlifeEpidemiology,), toplevel_logger = nothing)
end
