"""Version of the opt-in, invocation-local `equation_search` statistics report."""
search_statistics_schema_version() = 1

# This observer stays outside Options, RuntimeOptions and SearchState so native
# warm-start payloads retain their types and layouts. Only the head touches it;
# it is never captured by a search worker or a differentiated objective.
mutable struct SearchStatisticsObserver
    started_ns::UInt64
    phase_seconds::Vector{Float64}
    initial_submitted::Vector{Vector{Int}}
    continuation_submitted::Vector{Vector{Int}}
    received::Vector{Vector{Int}}
    uncollected_at_stop::Vector{Vector{Int}}
    reported_evaluations::Vector{Vector{Float64}}
    stop_flags::NTuple{4,Bool}
    iterations_exhausted::Bool
end

function SearchStatisticsObserver(nout::Int, populations::Int)
    started_ns = time_ns()
    counters() = [zeros(Int, populations) for _ in 1:nout]
    return SearchStatisticsObserver(
        started_ns, zeros(Float64, 8), counters(), counters(), counters(), counters(),
        [zeros(Float64, populations) for _ in 1:nout],
        (false, false, false, false), false,
    )
end

_statistics_start(::Nothing) = nothing
_statistics_start(::SearchStatisticsObserver) = time_ns()
_statistics_phase!(::Nothing, ::Int, ::Nothing) = nothing
function _statistics_phase!(observer::SearchStatisticsObserver, phase::Int, started_ns::UInt64)
    observer.phase_seconds[phase] = Float64(time_ns() - started_ns) / 1.0e9
    return nothing
end

_statistics_submitted!(::Nothing, ::Int, ::Int, ::Bool) = nothing
function _statistics_submitted!(observer::SearchStatisticsObserver, out::Int, pop::Int, initial::Bool)
    counters = initial ? observer.initial_submitted : observer.continuation_submitted
    counters[out][pop] += 1
    return nothing
end
_statistics_received!(::Nothing, ::Int, ::Int) = nothing
function _statistics_received!(observer::SearchStatisticsObserver, out::Int, pop::Int)
    observer.received[out][pop] += 1
    return nothing
end
_statistics_stop!(::Nothing, ::NTuple{4,Bool}) = nothing
function _statistics_stop!(observer::SearchStatisticsObserver, flags::NTuple{4,Bool})
    observer.stop_flags = flags
    return nothing
end
_statistics_loop_finished!(::Nothing, _) = nothing
function _statistics_loop_finished!(observer::SearchStatisticsObserver, state)
    observer.iterations_exhausted = all(iszero, state.cycles_remaining)
    for j in eachindex(observer.received), i in eachindex(observer.received[j])
        observer.uncollected_at_stop[j][i] = observer.initial_submitted[j][i] +
            observer.continuation_submitted[j][i] - observer.received[j][i]
        observer.reported_evaluations[j][i] = state.num_evals[j][i]
    end
    return nothing
end

function _format_search_statistics(observer::SearchStatisticsObserver, ropt, options)
    flag_names = (:loss_threshold, :user_quit, :timeout, :max_evals)
    primary_flag = findfirst(identity, observer.stop_flags)
    phases = observer.phase_seconds
    return (;
        schema_version=search_statistics_schema_version(),
        scope=:equation_search_invocation,
        parallelism=ropt.parallelism,
        n_outputs=length(observer.received),
        populations=options.populations,
        requested_limits=(;
            niterations=ropt.niterations,
            timeout_in_seconds=options.timeout_in_seconds,
            max_evals=options.max_evals,
            early_stop_condition_enabled=options.early_stop_condition !== nothing,
        ),
        stop_reason=primary_flag === nothing ? :iterations : flag_names[primary_flag],
        stop_flags=NamedTuple{flag_names}(observer.stop_flags),
        iterations_exhausted=observer.iterations_exhausted,
        elapsed_seconds=(;
            validation=phases[1], worker_setup=phases[2], initialization=phases[3],
            initial_population_search=phases[4], main_search_loop=phases[5],
            final_refinement=phases[6], teardown=phases[7], output=phases[8],
            internal_search_envelope=Float64(time_ns() - observer.started_ns) / 1.0e9,
        ),
        dispatches=(;
            scope=:search_cycles_only,
            initial_submitted=observer.initial_submitted,
            continuation_submitted=observer.continuation_submitted,
            received=observer.received,
            uncollected_at_stop=observer.uncollected_at_stop,
            uncollected_work_unmeasured=any(row -> any(>(0), row), observer.uncollected_at_stop),
        ),
        reported_evaluations_by_output_population=observer.reported_evaluations,
        evaluation_accounting=(;
            basis=:native_received_bookkeeping,
            optimizer_budget_basis=options.optimizer_algorithm isa Union{CoreModule.OptionsModule.LeastSquaresBFGSOptimizer,CoreModule.OptionsModule.FrontierLeastSquaresBFGSOptimizer} ?
                :scalar_calls_plus_linear_basis_trees_plus_residual_trees_plus_ad_request_proxy :
                options.optimizer_algorithm isa CoreModule.OptionsModule.LinearBFGSOptimizer ?
                :scalar_calls_plus_linear_basis_trees_plus_ad_request_proxy :
                :scalar_calls_plus_ad_request_proxy,
            physical_work_complete=false,
        ),
    )
end
