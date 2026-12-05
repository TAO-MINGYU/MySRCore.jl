module CompactLinkFinalizationTests

using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const Compact = SR.CompactLinkFinalizationModule

@testset "Compact analytic expressions preserve native predictions and simplify HOF" begin
    options = SR.Options(; binary_operators=(+, -, *, /), unary_operators=(sin, cos, exp, log, sqrt),
        deterministic=true, default_plugins=(), save_to_file=false)
    expression(text) = SR.parse_expression(text; operators=options.operators,
        variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
    target(x) = 2 .* sqrt.(exp.(0.7 .* x[1,:]) .+ 1) .+ x[2,:]
    train = 2 .* rand(Xoshiro(88431), 2, 80) .- 1
    probe = 4 .* rand(Xoshiro(1372), 2, 40) .- 2
    raw = expression("sqrt(exp(0.7*x1+1.3862943611198906)+4+1e-15*x2)+0.7*x2+0.3*x2")
    concise = Compact.compact_expression(raw, options, true)
    @test concise !== nothing
    predicted, valid = SR.eval_tree_array(concise, probe, options)
    @test valid
    @test predicted ≈ target(probe) rtol=1e-12
    @test SR.compute_complexity(concise, options) < SR.compute_complexity(raw, options)
    data = SR.Dataset(train, target(train))
    SR.update_baseline_loss!(data, options)
    hof = SR.HallOfFame(options, data)
    old = SR.strip_metadata(SR.PopMember(data, raw, options; deterministic=true), options, data)
    SR.update_hall_of_fame!(hof, old, data, options)
    Compact.publish_concise!([hof], [data], options)
    @test count(hof.exists) >= 2
    @test minimum(SR.compute_complexity(m, options) for m in hof.members[hof.exists]) <
        SR.compute_complexity(raw, options)
    for text in ("log(exp(0.3*x1+0.2))", "log(3*x1*x1-1.8*x1+3.27)", "log(4*(1/(2*x1+6)))",
                 "1+cos(1.2*x1-1.2707963267948965)")
        raw = expression(text)
        concise = Compact.compact_expression(raw, options, true)
        @test concise !== nothing
        a, valid_a = SR.eval_tree_array(raw, probe, options)
        b, valid_b = SR.eval_tree_array(concise, probe, options)
        @test valid_a && valid_b
        @test a ≈ b atol=1e-12
    end
end

@testset "Equivalent logarithms can retain a concise unit intercept" begin
    opts = SR.Options(;binary_operators=(+, -, *, /),unary_operators=(log,exp,sqrt),
        deterministic=true,default_plugins=(),save_to_file=false)
    scale = 1.27
    offset = 0.36-1.41*log(scale)
    raw = SR.parse_expression("$offset + 1.41*log($(scale*0.064)*x1 + $scale) + 0.002*x1*x1";
        operators=opts.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    X = reshape(collect(range(-0.78,0.91;length=128)),1,:)
    target(x) = 0.36 .+ 1.41 .* log.(1 .+ 0.064 .* vec(x)) .+ 0.002 .* vec(x).^2
    concise = Compact.compact_expression(raw,opts,true;constant_scale=true)
    @test concise !== nothing
    @test Compact.scalar_description_length(concise) < Compact.scalar_description_length(raw)
    outside = reshape(collect(range(-1.4,1.7;length=80)),1,:)
    predicted,valid = SR.eval_tree_array(concise,outside,opts)
    @test valid
    @test predicted ≈ target(outside) rtol=1e-12
    data = SR.Dataset(X,target(X))
    SR.update_baseline_loss!(data,opts)
    hof = SR.HallOfFame(opts,data)
    member = SR.strip_metadata(SR.PopMember(data,raw,opts;deterministic=true),opts,data)
    SR.update_hall_of_fame!(hof,member,data,opts)
    Compact.publish_concise!([hof],[data],opts)
    @test minimum(Compact.scalar_description_length(m.tree)
                  for m in SR.calculate_pareto_frontier(hof)) < Compact.scalar_description_length(raw)
end

@testset "Compact ratios move denominator scale into the numerator" begin
    opts = SR.Options(;binary_operators=(+, -, *, /),unary_operators=(sqrt,),
        deterministic=true,default_plugins=(),save_to_file=false)
    raw = SR.parse_expression("sqrt(x2+0.61)/(x1*x1/1.31+0.87/1.31)-0.32";
        operators=opts.operators,variable_names=["x1","x2"],node_type=SR.Node{Float64,2})
    concise = Compact.compact_expression(raw,opts,true)
    @test concise !== nothing
    @test SR.compute_complexity(concise,opts) <= SR.compute_complexity(raw,opts)
    X = rand(Xoshiro(817),2,150)
    actual,valid = SR.eval_tree_array(concise,X,opts)
    target = 1.31 .* sqrt.(X[2,:] .+ 0.61) ./ (X[1,:].^2 .+ 0.87) .- 0.32
    @test valid && actual ≈ target
end

@testset "Collecting a shared nonlinear factor keeps a shorter native expression" begin
    opts = SR.Options(;binary_operators=(+, -, *, /),unary_operators=(sqrt,),
        deterministic=true,default_plugins=(),save_to_file=false)
    raw = SR.parse_expression("0.54*x1+1.41*x2*sqrt(x4*x4+0.91)-0.85*x3*sqrt(x4*x4+0.91)";
        operators=opts.operators,variable_names=["x1","x2","x3","x4"],
        node_type=SR.Node{Float64,2})
    revised = Compact.compact_expression(raw,opts,true;collect_factors=true)
    @test revised !== nothing
    @test SR.compute_complexity(revised,opts) < SR.compute_complexity(raw,opts)
    X = 4rand(Xoshiro(9517),4,120).-2
    expected,valid_expected = SR.eval_tree_array(raw,X,opts)
    actual,valid_actual = SR.eval_tree_array(revised,X,opts)
    @test valid_actual && valid_expected
    @test actual ≈ expected rtol=1e-12
end

@testset "Trigonometric shifts and separable square roots keep shorter normal forms" begin
    opts = SR.Options(; binary_operators=(+, -, *, /), unary_operators=(sin, cos, sqrt),
        deterministic=true, default_plugins=(), save_to_file=false)
    expression(text) = SR.parse_expression(text; operators=opts.operators,
        variable_names=["x1","x2"], node_type=SR.Node{Float64,2})
    probe = 5rand(Xoshiro(43931),2,160).-2.5
    periodic = expression("1.7*sin(1.5707963267948968-3.1/(0.83+x1*x1))+0.43")
    revised = Compact.compact_expression(periodic, opts, true)
    @test revised !== nothing
    printed = SR.string_tree(revised, opts; variable_names=["x1","x2"])
    @test occursin("cos(", printed)
    @test !occursin("sin(", printed)
    actual, valid = SR.eval_tree_array(revised, probe, opts)
    @test valid && actual ≈ 1.7 .* cos.(3.1 ./ (0.83 .+ probe[1,:].^2)) .+ 0.43

    gain = 1.8/sqrt(0.35)
    radical = expression("$gain*sqrt(0.35*x1*x1+0.42*x1+0.35*x2*x2-0.63*x2+0.4095)")
    shorter = Compact.compact_expression(radical, opts, true; radical_scale=true)
    @test shorter !== nothing
    @test Compact.scalar_description_length(shorter) < Compact.scalar_description_length(radical)
    actual, valid = SR.eval_tree_array(shorter, probe, opts)
    @test valid && actual ≈ 1.8 .* sqrt.((probe[1,:].+0.6).^2 .+ (probe[2,:].-0.9).^2)
end

end
