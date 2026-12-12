using JRunGTAP
using Test

@testset "JRunGTAP" begin
    # Verify the package loads and exports its public API.
    # Full integration tests require proprietary GTAP data files
    # and are run locally only.
    @test isdefined(JRunGTAP, :run_gtap)
    @test isdefined(JRunGTAP, :run_gtap_v7)
    @test isdefined(JRunGTAP, :load_data)
    @test isdefined(JRunGTAP, :load_data_v7)
    @test isdefined(JRunGTAP, :parse_config)
    @test isdefined(JRunGTAP, :Swap)
    @test isdefined(JRunGTAP, :GTAPExperiment)
end
