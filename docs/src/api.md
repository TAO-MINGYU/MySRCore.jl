# API

> Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.

## Regressor interface

```@docs
SRRegressor
MultitargetSRRegressor
```

## Low-Level API

```@docs
equation_search
```

### Search statistics

`equation_search(...; return_statistics=true)` returns
`(result=ordinary_result, statistics=report)`. The default is `false` and keeps
the ordinary return value. `result` also retains the existing `return_state`
and final-refinement shapes, so save that field for native warm continuation.
The report is separate from the native checkpoint and describes this invocation.

Native `return_state=true` checkpoints retain the existing populations/HOF pair.
They do not serialize RNG counters or the dispatch schedule. Every invocation,
including warm continuation, restarts local output/population event indices at
zero; it does not promise uninterrupted-run trajectory equivalence. During one
invocation, completed slot events advance independently of tracing and polling.

```julia
observed = equation_search(X, y; options, return_state=true, return_statistics=true)
saved_state = observed.result
report = observed.statistics
report.stop_reason
report.elapsed_seconds.main_search_loop
report.reported_evaluations_by_output_population
```

`search_statistics_schema_version()` reports the supported schema, currently 1.
It is also available through `MySRCore.SymbolicRegression` for bridges that must
detect an older backend before passing the new keyword.

The report contains requested limits, the actual stopping flags, parent wall
durations, submitted and received search-cycle counts, and the existing native
evaluation counters. It does not call the stopping callback again. If several
flags are true, `stop_reason` follows their existing order: `loss_threshold`,
`user_quit`, `timeout`, `max_evals`; normal exhaustion is `iterations`.
`iterations_exhausted` is recorded independently.

`elapsed_seconds.initial_population_search` measures the existing first real
population-search dispatch, which can perform actual search before the main
loop starts. It is not a pure compilation measurement. The other phases are
`validation`, `worker_setup`, `initialization`, `main_search_loop`,
`final_refinement`, `teardown`, and `output`.
`internal_search_envelope` spans internal validation through output formatting;
it excludes public dataset construction, Python preparation and report conversion.
These are parent wall intervals: asynchronous work can overlap phases.

`dispatches` contains output-by-population nested vectors named
`initial_submitted`, `continuation_submitted`, `received` and
`uncollected_at_stop`. Their scope is `search_cycles_only`, excluding separate
initialization dispatches. Uncollected outputs can already be complete, even in
serial mode. Their work is unmeasured, and the report does not fetch them or add
their Hall of Fame entries. Existing teardown behavior is unchanged.

`reported_evaluations_by_output_population` is received native bookkeeping.
The optimizer budget includes actual scalar loss calls and an explicit automatic
differentiation request proxy. Initialization, derivative internals and uncollected
work can fall outside those counters. Accordingly,
`evaluation_accounting.physical_work_complete` is always `false`.

Timing observation has overhead and can affect a wall-budget boundary. It does
not change the existing timeout comparison or stop order. Exceptions still
propagate and produce no successful statistics result.

## Template Expressions

```@docs
@template_spec
```

## Options

```@docs
Options
MutationWeights
```

## Printing

```@docs
string_tree
```

## Evaluation

```@docs
eval_tree_array
EvalContext
```

## Derivatives

`SymbolicRegression.jl` can automatically and efficiently compute derivatives
of expressions with respect to variables or constants. This is done using
either `eval_diff_tree_array`, to compute derivative with respect to a single
variable, or with `eval_grad_tree_array`, to compute the gradient with respect
all variables (or, all constants). Both use forward-mode automatic, but use
`Zygote.jl` to compute derivatives of each operator, so this is very efficient.

```@docs
eval_diff_tree_array
eval_grad_tree_array
```

## SymbolicUtils.jl interface

```@docs
node_to_symbolic
```

Note that use of this function requires `SymbolicUtils.jl` to be installed and loaded.

## Pareto frontier

```@docs
calculate_pareto_frontier
```

## Logging

```@docs
SRLogger
```

The `SRLogger` allows you to track the progress of symbolic regression searches.
It can wrap any `AbstractLogger` that implements the Julia logging interface,
such as from TensorBoardLogger.jl or Wandb.jl.

```julia
using TensorBoardLogger

logger = SRLogger(TBLogger("logs/run"), log_interval=2)

model = SRRegressor(;
    logger=logger,
    kws...
)
```
# Affine coefficient optimization

Python users can opt in with `optimizer_algorithm="LinearBFGS"`. Ordinary real
expressions whose optimized constants are structurally affine use a training-only
least-squares solve, including observation weights and indexed batches. The
native loss verifies each proposal. Nonlinear constant interactions, custom
objectives, templates, restricted exponents and AD use the ordinary Newton/BFGS
path. The default remains `"BFGS"`.

The local optimizer ledger separately counts `linear_basis_tree_calls`; these
are charged alongside actual scalar loss calls. When present, its report uses
schema version 2. This local accounting does not imply global physical-work
completeness or a demonstrated advantage over PySR. All data-dependent fitting
belongs inside the search budget.

Invocation-level search statistics name the linear basis calls in
`evaluation_accounting.optimizer_budget_basis` when this optimizer is configured.
They retain `physical_work_complete=false`; received native bookkeeping is not
a global measurement of all physical work.

`optimizer_algorithm="LeastSquaresBFGS"` additionally fits nonlinear constants
from native prediction residuals on ordinary real L2 objectives. A bounded,
column-scaled Gauss--Newton solve uses damped SVD and native-loss backtracking;
unsupported objectives retain the ordinary optimizer. Rejected proposals restore
the original tree. Every residual tree probe is charged separately as
`residual_tree_calls`; reports containing these calls use local ledger schema3.
`optimizer_algorithm="FrontierLeastSquaresBFGS"` additionally refits at most two native frontier members on the complete
training dataset after each population dispatch. The coefficient-only stage
preserves member lineage, uses no restarts, honors smaller caller limits, and
caps its own work at eight iterations and 128 probes per member. All its work
is charged inside the search budget; unsupported objectives skip this stage.
Neither this optional optimizer nor its accounting establishes a PySR advantage.

`with_feature_sampling(options, positive_weights)` wraps ordinary variable
generation and legal point mutation with an explicit positive prior. The base
Options layout and uniform RNG path remain unchanged. Priors compose with legal
profile targets and existing mutation affinities; typed dimensional generation
retains its existing selection scheme. Sampling changes require a fresh warm
state, and weights must match the full input count. The Python opt-in
`feature_sampling="relevance"` derives these weights from training data alone,
using bounded U-centered distance kernels with half the mass kept uniform.
Every input remains available. Templates, dimensional modes, complex data and
nonuniform sample weights report a uniform fallback. Its setup time belongs to
the whole-fit search budget and is recorded in `feature_sampling_report_`, not
the native tree-call ledger; physical-work completeness remains false.

The G11 development candidate lets native coefficient probes borrow their owning
optimizer evaluator's array arena. Each probe resets its arena index; offsets,
basis columns and residuals are copied before any later evaluation. Arenas are
call-local and are not checkpoint state. This internal optimization requires
exact numerical/work equivalence and matched native-search latency validation;
public optimizer defaults and stopping rules are unchanged.
