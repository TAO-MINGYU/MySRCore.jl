# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
using PrecompileTools: @compile_workload, @setup_workload
using Preferences: @load_preference

# The precompile workload can be tuned with Preferences.jl. For example, to
# disable the Float64 precompilation, set the `precompile_float64` preference
# to `false`:
#
#     using Preferences
#     Preferences.set_preferences!(SymbolicRegression, "precompile_float64" => false)
#
# (Changing this requires a restart of Julia to trigger re-precompilation.)
const PRECOMPILE_FLOAT64 = @load_preference("precompile_float64", true)
const PRECOMPILE_TYPES = PRECOMPILE_FLOAT64 ? (Float32, Float64) : (Float32,)

macro maybe_setup_workload(mode, ex)
    precompile_ex = Expr(
        :macrocall, Symbol("@setup_workload"), LineNumberNode(@__LINE__), ex
    )
    return quote
        if $(esc(mode)) == :compile
            $(esc(ex))
        elseif $(esc(mode)) == :precompile
            $(esc(precompile_ex))
        else
            error("Invalid value for mode: " * show($(esc(mode))))
        end
    end
end

macro maybe_compile_workload(mode, ex)
    precompile_ex = Expr(
        :macrocall, Symbol("@compile_workload"), LineNumberNode(@__LINE__), ex
    )
    return quote
        if $(esc(mode)) == :compile
            $(esc(ex))
        elseif $(esc(mode)) == :precompile
            $(esc(precompile_ex))
        else
            error("Invalid value for mode: " * show($(esc(mode))))
        end
    end
end

"""`mode=:precompile` will use `@precompile_*` directives; `mode=:compile` runs."""
function do_precompilation(::Val{mode}) where {mode}
    @maybe_setup_workload mode begin
        for T in PRECOMPILE_TYPES, nout in (1,)
            start = nout == 1
            N = 30
            X = randn(T, 3, N)
            y = start ? randn(T, N) : randn(T, nout, N)
            @maybe_compile_workload mode begin
                options = SymbolicRegression.Options(;
                    binary_operators=[+, *, /, -, ^],
                    unary_operators=[sin, cos, exp, log, sqrt, abs],
                    populations=3,
                    population_size=start ? 50 : 12,
                    tournament_selection_n=6,
                    ncycles_per_iteration=start ? 30 : 1,
                    mutation_weights=(;
                        mutate_constant=1.0,
                        mutate_operator=1.0,
                        swap_operands=1.0,
                        add_node=1.0,
                        insert_node=1.0,
                        delete_node=1.0,
                        simplify=1.0,
                        randomize=1.0,
                        do_nothing=1.0,
                        optimize=1.0,
                    ),
                    fraction_replaced=0.2,
                    fraction_replaced_hof=0.2,
                    define_helper_functions=false,
                    optimizer_probability=0.05,
                    save_to_file=false,
                )
                state = equation_search(
                    X,
                    y;
                    niterations=start ? 3 : 1,
                    options=options,
                    parallelism=:multithreading,
                    return_state=true,
                    verbosity=0,
                )
                hof = equation_search(
                    X,
                    y;
                    niterations=0,
                    options=options,
                    parallelism=:multithreading,
                    saved_state=state,
                    return_state=false,
                    verbosity=0,
                )
                nout == 1 && calculate_pareto_frontier(hof::HallOfFame)
            end
        end
        for T in PRECOMPILE_TYPES
            X = [T(sin(i+7j) + 0.2*cos(j*j+i)) for i in 1:4, j in 1:128]
            x1,x2,x3,x4 = eachrow(X)
            y = x1 .* x2 .- x3 .* cos.(x4) .+ x2 ./ (1 .+ x4.^2) .+
                T(0.003) .* T.(sin.(1:128))
            @maybe_compile_workload mode begin
                options = Options(;
                    formula_type=:empirical, binary_operators=(+, -, *, /),
                    unary_operators=(sin, cos, exp, log, sqrt),
                    optimizer_algorithm="LeastSquaresBFGS", save_to_file=false,
                    populations=3, population_size=16, tournament_selection_n=4,
                    ncycles_per_iteration=2, early_stop_condition=(loss,size) -> false,
                )
                data = Dataset(X,y)
                update_baseline_loss!(data,options)
                alternates = eltype(HallOfFame(options,data))[]
                # Reach the late proposal paths during package compilation so
                # their first-use cost does not consume a caller's search budget.
                PopulationSeedingModule.short_term_projection_seed(
                    data,options; alternates
                )
                PopulationSeedingModule.product_residual_seed(data,options)
                wave = T(0.29).*x1 .+ T(1.4).*exp.(-T(0.73).*x1.^2).*sin.(T(3.1).*x1)
                wave_data = Dataset(X,wave)
                update_baseline_loss!(wave_data,options)
                PopulationSeedingModule.wave_envelope_seed(wave_data,options)
                PopulationSeedingModule.periodic_phase_seed(wave_data,options)
                PopulationSeedingModule.third_branch_seed(data,options)
                PopulationSeedingModule.triple_product_seed(data,options)
                PopulationSeedingModule.logsum_composition_seed(data,options)
                PopulationSeedingModule.spectral_third_seed(data,options)
                PopulationSeedingModule.deep_composition_seed(wave_data,options)
                PopulationSeedingModule.carrier_phase_seed(data,options)
                PopulationSeedingModule.sparse_mixed_quotient_seed(data,options;role_pairs=true)
                PopulationSeedingModule.phase_product_seed(data,options)
                equation_search(
                    X,y; options, niterations=1, parallelism=:serial, runtests=false,
                    verbosity=0, progress=false, return_state=true, return_statistics=true,
                )
            end
        end
    end
    return nothing
end
