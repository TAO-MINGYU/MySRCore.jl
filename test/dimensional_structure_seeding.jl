module DimensionalStructureSeedingTests

using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const seeds = SR.PopulationSeedingModule
const DA = SR.DimensionalAnalysisModule

@testset "Dimension-coordinate initialization uses legal native trees and original loss" begin
    rng=MersenneTwister(550)
    X=0.2 .+ rand(rng,5,96)
    a,b,c,d,e=eachrow(X)
    len=[1,0,0,0,0,0,0]; time_unit=[0,0,1,0,0,0,0]
    units=[len,len,len,time_unit,time_unit]
    for mode in (:theoretical,:semi_theoretical)
        opts=SR.Options(;formula_type=mode,binary_operators=(+, -, *, /),unary_operators=(exp,),
            populations=1,population_size=8,tournament_selection_n=2,default_plugins=(),
            maxsize=35,seed=11,deterministic=true,save_to_file=false)
        C=mode===:theoretical ? 1.0 : 2.5
        y=@. C*a*exp(b/c-d/e)
        dataset=SR.Dataset(X,y;X_dimensions=units,y_dimensions=(mode===:theoretical ? len : time_unit))
        SR.update_baseline_loss!(dataset,opts)
        member,ev=seeds.dimensional_structure_seed(dataset,opts)
        @test member!==nothing
        @test ev>1
        @test SR.check_constraints(member.tree,dataset,opts,35)
        @test member.loss<1e-20
        @test (DA.dimensional_scale_coefficient(member.tree,opts)!==nothing)==(mode===:semi_theoretical)
        evals,complete=SR.eval_tree_array(member.tree,X,opts)
        @test complete && evals≈y
        limited_member, limited_evals = seeds.dimensional_structure_seed(
            dataset, opts; remaining_evaluations=5,
        )
        @test limited_member === nothing && 0 <= limited_evals <= 5
        limited_opts = SR.Options(; formula_type=mode, binary_operators=(+, -, *, /),
            unary_operators=(exp,), max_evals=40, default_plugins=(), save_to_file=false)
        _, capped_evals = seeds.dimensional_structure_seed(dataset, limited_opts)
        @test capped_evals <= 40 / 4
        weighted=SR.Dataset(X,y;weights=ones(length(y)),X_dimensions=units,y_dimensions=len)
        SR.update_baseline_loss!(weighted,opts)
        @test seeds.dimensional_structure_seed(weighted,opts)==(nothing,0.0)
    end
end

@testset "Joint numerator and denominator use original-scale native loss" begin
    rng = MersenneTwister(91)
    X = 0.4 .+ rand(rng,5,100)
    carrier,a,b,c,d = eachrow(X)
    u,v = a ./ b, c ./ d
    y = @. 1.7 * carrier * (cos(u) - sqrt(1+v)) / (1+u+v*v)
    len=[1,0,0,0,0,0,0]; time_unit=[0,0,1,0,0,0,0]
    opts=SR.Options(;formula_type=:semi_theoretical,binary_operators=(+, -, *, /),
        unary_operators=(cos,sqrt),default_plugins=(),maxsize=48,save_to_file=false)
    data=SR.Dataset(X,y;X_dimensions=[len,len,len,time_unit,time_unit],y_dimensions=time_unit)
    SR.update_baseline_loss!(data,opts)
    member, evaluations=seeds.dimensional_structure_seed(data,opts)
    @test member !== nothing
    @test evaluations >= 1
    @test SR.check_constraints(member.tree,data,opts,48)
    @test DA.dimensional_scale_coefficient(member.tree,opts) !== nothing
    pred,ok=SR.eval_tree_array(member.tree,X,opts)
    @test ok && pred ≈ y
end

@testset "Inverse factor fits count row evaluations and stop at the shared limit" begin
    rng=MersenneTwister(882)
    g=0.4 .+ rand(rng,80); f=rand(rng,80); h=randn(rng,80)
    y=@. g*(1.6+0.72*f)*exp(-0.37*h)
    evaluations=Ref(0.0)
    k,(offset,linear)=seeds._inverse_affine_fit(
        g,f,h,y,-0.2,evaluations,0.75,()->false,
    )
    @test k ≈ -0.37
    @test offset ≈ 1.6
    @test linear ≈ 0.72
    @test evaluations[]>=1.5
    evaluations[]=0.
    seeds._inverse_affine_fit(g,f,h,y,-0.2,evaluations,0.75,()->evaluations[]>=1.5)
    @test evaluations[]==1.5
end
@testset "Strict initial carrier needs three scoped feature leaves" begin
    rng = MersenneTwister(281)
    X = rand(rng, 3, 16) .+ 0.5
    units = [[1,0,0,0,0,0,0], [0,1,0,0,0,0,0], [0,0,1,0,0,0,0]]
    data = SR.Dataset(X, X[1,:] .* X[2,:] ./ X[3,:]; X_dimensions=units,
                      y_dimensions=units[1] + units[2] - units[3])
    options(; kw...) = SR.Options(; formula_type=:theoretical, default_plugins=(), kw...)
    build(o) = SR.DimensionGenerationModule.three_factor_carrier(data, o, 3, Float64, rng)
    full = options(; binary_operators=(+, *, /), maxsize=9)
    tree = build(full)
    @test !isnothing(tree) && SR.check_constraints(tree, data, full, 9)
    @test SR.compute_complexity(tree, full) == 5
    @test isnothing(build(options(; binary_operators=(+, *))))
    base = options(; binary_operators=(*, /), populations=2,
        population_profiles=[SR.IslandProfile(name=:raw), SR.IslandProfile(name=:AFE)])
    scoped = SR.with_feature_scope(base, [1,2,0],
        Dict(:raw=>[true,true,false], :AFE=>trues(3)); afe_profile=:AFE)
    @test isnothing(build(SR.profiled_options(scoped,1)))
end
end
