module BoundedDispatchDefaultTests

using MySRCore, Test
const SR = MySRCore.SymbolicRegression

@testset "Short wall-time budgets reduce implicit dispatch length" begin
    default_cycles = SR.Options().ncycles_per_iteration
    @test SR.Options(;timeout_in_seconds=20,populations=30).ncycles_per_iteration == 80
    @test SR.Options(;timeout_in_seconds=20,populations=60).ncycles_per_iteration == 40
    @test SR.Options(;timeout_in_seconds=0.01,populations=30).ncycles_per_iteration == 24
    @test SR.Options(;timeout_in_seconds=3600).ncycles_per_iteration == default_cycles
    @test SR.Options(;timeout_in_seconds=Inf).ncycles_per_iteration == default_cycles
    @test SR.Options(;timeout_in_seconds=20,ncycles_per_iteration=550).ncycles_per_iteration == 550
end

@testset "An exhausted initialization deadline leaves no auxiliary proposal work" begin
    options = SR.Options(;binary_operators=(+,*,/),unary_operators=(sin,),timeout_in_seconds=20)
    x = reshape(collect(range(-0.8,0.8;length=128)),1,128)
    data = SR.Dataset(x,sin.(vec(x)))
    SR.update_baseline_loss!(data,options)
    @test SR.PopulationSeedingModule.short_term_projection_seed(
        data,options; deadline_ns=0
    ) == (nothing,0.0)
end

end
