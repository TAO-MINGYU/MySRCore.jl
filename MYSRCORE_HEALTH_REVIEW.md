# MySRCore backend review and improvement proposals

Date 2026-09-22

Baseline `MySRCore.jl/main@87b5d82`, version series `1.1.3`

Upstream reference `SymbolicRegression.jl 2.0.0-beta.8` (see `FORK_CHANGES.md`)

Status. This first-phase record documents the assessment. Implementation and
performance improvements require their own evidence.

Survival update, 2026-10-12. The available strategies are now
`regularized_evolution` and `age_fitness_pareto` (the default). The reference
to competitive age-fitness in section 11 reflects the state on 2026-09-22.
Removing that strategy also removed the parent-child gate, structural
representative selection, and its dedicated complexity tie-breaker. AFP does
not inherit those behaviors. The old option value raises an explicit error
and prevents migration or search from silently proceeding. Existing checkpoints
for standard expressions still support prediction and export. To train again,
select a survival strategy explicitly and disable warm start. This change
provides no benchmark evidence of improved search quality or speed.

## 1. Purpose, scope, and evidence

This document introduces the MySRCore backend and provides a common factual
reference for subsequent changes. The review covers the following areas.

- Parent selection, including tournament, epsilon-lexicase, the epsilon API,
  and the default policy.
- Mutation and crossover, including the current operator set, probability
  levels, mutation affinity, size-matched crossover, and design options for
  semantic back-propagation.
- Competition between existing and new members, including regularized
  evolution and age-fitness Pareto.
- Loss and uncertainty, including built-in presets, asymmetric uncertainty,
  case loss, cost, and numerical stability.
- Population specialization and migration, including `IslandProfile`, profile
  groups, random migration within a group, and HOF migration.
- Shared infrastructure, including the Options contract, random numbers,
  dimensional constraints, expression wrappers, HOF/Pareto, workers, tests,
  and benchmark evidence.

The following labels indicate the status of each item.

- **Confirmed** means the source, tests, or development records verify the claim.
- **Decision** means the project has adopted an interface or behavior.
- **Unknown** means the available evidence does not support a conclusion.
- **Proposal** means a possible future design or experiment awaits implementation.

Source locations provide navigation and evidence for this review. Treat
them as implementation references and recheck line numbers and behavior
after implementation changes.

## 2. Backend structure

### 2.1 Public entry points and Options

- `src/MySRCore.jl` and `src/SymbolicRegression.jl` define the package
  boundary, public exports, `equation_search`, and search state. The search
  flow enters through `_equation_search` in `src/SymbolicRegression.jl`.
- `src/Core.jl` assembles the modules and coordinates their exports. It
  exposes Options, Dataset, mutation and crossover, and profile and migration
  in the public namespace.
- `src/OptionsStruct.jl` defines the `Options` fields, the `AbstractOptions`
  contract, `IslandProfile`, `PopulationProfileGroup`, and profile views.
- `src/Options.jl` handles Options construction, defaults, input validation,
  plugin merging, mutation and crossover weight resolution, and loss and
  uncertainty validation.

`Options` is a large parameterized immutable configuration object with many
derived fields. The public constructor defines the parent and survival
defaults in its arguments in `src/Options.jl`. `default_options()` provides
another layer of search-scale defaults and mutation weights. Check both layers
when making changes.

### 2.2 Search loop and data flow

A search proceeds roughly as follows.

1. `Dataset` stores inputs, targets, weights, uncertainty, and dimensional metadata.
2. `Population` creates the initial members and can use the dimensional
   generator, guesses, or RNN-GPSR seeds.
3. `SingleIteration`, `RegularizedEvolution`, and related helpers select
   parents, run mutation or crossover, evaluate children, and update the
   population under the survival policy.
4. `HallOfFame` updates the global candidates and Pareto frontier.
5. The search loop in `SymbolicRegression.jl` runs ordinary population
   migration, HOF migration, and seed or guess injection.
6. Worker, head, and plugin state synchronize at cycle or generation boundaries.

A new policy must define its configuration entry point, serializable form for
workers, random-number source, fallback on failure, evaluation budget,
visibility to the HOF, and observation points for tests.

### 2.3 Parent selection and survival

`src/ParentSelection.jl` contains these entry points.

- `parent_selection_diagnostic` determines whether epsilon-lexicase can run.
- `ParentSelectionContext` holds the full dataset, RNG, case-loss cache, and
  fallback reason for a cycle.
- `_epsilon_lexicase_index` and `epsilon_lexicase_index` filter candidates
  in random case order.
- `age_fitness_pareto_survivor_indices` selects Pareto survivors based on
  cost and birth or age.

`best_of_sample` in `Population.jl` uses epsilon-lexicase where supported and
falls back to tournament selection otherwise. The search loop still supports
regularized evolution. The `Options` constructor, search entry point, and
replacement dispatch validate both classes of survival policies.

### 2.4 Mutation and crossover

- `src/Mutations.jl` defines built-in mutation types and `default_mutations()`.
  The list includes constant, operator, and feature changes, swapping and
  rotation, addition, insertion, and deletion, simplification and randomization,
  optimization and backsolving, connection, and do-nothing mutations.
- `src/MutationWeights.jl` provides the legacy `MutationWeights`
  compatibility layer, resolves names, and converts weights into mutation lists.
- `src/MutationFunctions.jl` handles tree-level mutation, legal candidate
  generation, dimension-aware operator targets, affinity sampling, and the
  ordinary subtree crossover helper.
- `src/Mutate.jl` dispatches mutation events and handles plugin hooks,
  acceptance and rejection, fallback on failure, and member updates.
- `src/Crossovers.jl` defines `SubtreeCrossover`, the opt-in
  `SizeMatchedCrossover`, and the default list.
- `src/Crossover.jl` handles public crossover dispatch, outer expression
  wrappers, unwrapping and restoring dimensional scale, and tracing.
- `src/MutationAffinity.jl` defines operator and feature affinity matrices
  and mixes in exploration.

The current mutation and crossover weights list candidate types and
nonnegative weights. Sampling normalizes those weights. They do not constitute
a strongly typed policy graph of probabilities summing to one. Plugins and
profiles can change the effective list after Options construction.

### 2.5 Loss and uncertainty

`src/LossFunctions.jl` evaluates expressions and implements ordinary
aggregate loss, per-case loss, built-in loss presets, weight and uncertainty
handling, and `loss_to_cost`. `Options.loss_preset` and
`Options.uncertainty_mode` control these branches. The Options documentation
lists `l1`, `l2`, Huber, pseudo-Huber, log-cosh, Gaussian NLL, continuous
asymmetric Gaussian NLL, asymmetric robust presets, and asymmetric Student-t NLL.

Asymmetric mode reads the scales from `Dataset.extra.sigma_minus` and
`sigma_plus`. Symmetric mode reads `sigma`. Likelihood presets require
`loss_scale=:linear` because NLL can be negative. `loss_scale` controls the
scale of scores and costs, while the residual remains in its original space.

### 2.6 Profiles, ordinary migration, and HOF migration

`src/PopulationMigration.jl` defines the following pieces.

- The effective `IslandProfile` view, including operator affinity, mutation
  weights, crossover weights, and the exploration floor.
- Built-in role biases such as generalist, algebraic, rational, trigonometric,
  and transcendental.
- `profiled_options`, `profile_for_population`, and `migration_profile`.
- `population_profile_indices` and `random_migration_source`, which support
  random source selection within a profile group.

`src/Migration.jl` defines the candidate pool, profile compatibility,
structural novelty, and `migrate!`. For ordinary migration, the search loop
randomly selects a source in the same group before choosing candidates under
`migration_policy`. HOF migration takes candidates from the global dominating
frontier and filters them against the destination profile. Searches without a
profile retain the global compatibility behavior.

## 3. Current functionality and gaps against user goals

| Area | Confirmed state | Gaps or decisions still open |
|---|---|---|
| Parent selection | Tournament and epsilon-lexicase are supported. Batching, custom aggregate loss, and custom loss that cannot safely be decomposed fall back to tournament and expose a diagnostic. | `Options` still defaults to `:tournament`. There is no public epsilon parameter, system epsilon default, or policy record. A fallback may leave users thinking they ran lexicase when the search used tournament. |
| Survival | `:regularized_evolution` and `:age_fitness_pareto` are supported. AFP is the default as of the 2026-10-12 update. | Survivor identity, nonfinite costs, and birth semantics need regression checks under these policies. Search quality still requires matched benchmarks. |
| Mutation | Built-in mutations, static operator and feature affinity, plugin weights, and profile weights are available. | There is no built-in semantic back-propagation operator. Configuration and telemetry do not consistently distinguish the probability of selecting a mutation type from probabilities within that mutation. |
| Crossover | The default is `SubtreeCrossover() => 1.0`. `SizeMatchedCrossover` is available as an explicit opt-in and retains the fallback for custom wrappers. | The new crossover policy remains opt-in. Semantic crossover, semantic candidate screening, the extra evaluation budget, and fallback on failure still need definitions. |
| Loss | Built-in presets cover ordinary loss, symmetric and asymmetric uncertainty, robust loss, and Student-t loss. Case loss and aggregate loss share the main path. | Independently check normalization, continuity, gradients and extreme-value behavior, heteroscedastic calibration, and agreement with the costs used for parent selection and survival. |
| Profile specialization | `IslandProfile` can override operator affinity, mutation and crossover multipliers, and the exploration floor. Profile groups can expand according to their shares. | Profiles express soft search preferences. They do not yet cover higher-level policies for parent selection, survival, loss, or budgets. Built-in role biases have limited generality for custom operators. |
| Ordinary migration | The source is random within the same profile. Best-only and best-plus-novelty policies are supported. Profile compatibility can filter by operator. | Frequency, direction, replacement count, and randomness need systematic calibration. The compatibility matrix captures operator reachability, which is one part of profile semantics. |
| HOF migration | The search injects global HOF/Pareto candidates after filtering them for the target profile. | Check whether HOF filtering deprives specialized islands of cross-domain innovations over time. Define the boundary between the global HOF and any profile-local HOF. |

## 4. Main issues

### 4.1 API, defaults, and observability

**Confirmed. The default policies differ from the target design.**
The constructor defaults for `Options.parent_selection` and
`Options.survival_strategy`, along with `default_options()`, still use
tournament selection and regularized evolution (`src/Options.jl`). This
behavior is valid, but the code at this point does not provide the product
goal of defaulting to epsilon-lexicase and age-fitness Pareto.

**Confirmed. Epsilon has no dedicated API.** `_epsilon_lexicase_index`
uses the median absolute deviation (MAD) for each case as epsilon. Users
cannot supply absolute epsilon, relative epsilon, or an epsilon mode. The
implementation reads no system default from Options.
`epsilon_lexicase_index(errors)` accepts only errors and an RNG.

**Confirmed. Fallback may hide the effective policy.** Batching, custom
aggregate loss, custom expression loss, and custom elementwise loss can cause
requested epsilon-lexicase to fall back to tournament. The existing diagnostic
is a useful start. Results, traces, and benchmark metrics still need a common
way to record `requested`, `effective`, and `fallback_reason`.

**Proposal. Define an explicit policy contract.** Add strongly typed or
validated Symbol parameters for parent selection, an epsilon mode and value,
effective-policy diagnostics, and per-cycle counters. Use the same names and
defaults in the Python frontend and Julia Options. Establish fallback
semantics and benchmark evidence before changing defaults.

### 4.2 Parent-selection algorithm and performance

**Confirmed. Epsilon-lexicase allocates temporary arrays for case values,
finite values, and retained candidates on each screening pass.** For large
populations, long datasets, or high cycle counts, parent selection can
dominate allocation and elapsed search time.

**Confirmed. The case-loss cache lasts for one cycle context.** This prevents
the use of stale loss across mutations. Changes to member objects, plugin
multipliers, and profile views must respect the invariants of that context.

**Unknown. MAD epsilon may behave differently across data distributions.**
Outliers, repeated targets, heteroscedasticity, weights, or very small sample
sizes can make MAD too narrow or too broad. There are no systematic metrics
for epsilon sensitivity, case order, or candidate diversity.

**Proposal. Support several epsilon modes.** Keep MAD as a compatibility
mode and add `:mad`, an absolute value, a relative value based on the case
scale, and an optional quantile mode. Define how ties work for zero-MAD cases.
Reuse buffers, apply partial selection, or scan without allocations while
preserving the existing random case order.

**Proposal. Record parent-selection statistics.** For each cycle, record the
number of candidates and cases, the average number of screening rounds, the
number of final candidates, the number of fallbacks, and the number of case-loss
evaluations. Use these metrics in performance and behavior benchmarks.

### 4.3 Probability levels in mutation and crossover

**Confirmed. Mutation defaults come from two places.** `default_mutations()`
returns general-purpose weights. `default_options()` defines another set of
search defaults via `_mutation_weights(...)` and then merges plugin mutations.
The names, purposes, and effective values of the two sets of weights can be
confused.

**Confirmed. Sampling interprets or normalizes weights.** Before sampling,
mutation and crossover weights are normalized or passed to StatsBase for
interpretation. Profile multipliers and the adaptive mutation plugin can
change the effective distribution dynamically. Users cannot read the actual
per-cycle sampling probabilities directly from the configuration object.

**Confirmed. Semantic back-propagation has not been implemented.** At this
point, the source and built-in mutation list contain no semantic
back-propagation mutation. `EvaluateInverse` and `Backsolve` provide related
capabilities with distinct behavior.

**Confirmed. `SizeMatchedCrossover` is implemented as an opt-in.** The
default remains `SubtreeCrossover() => 1.0`. The size tolerance matches node
counts. Weighted complexity, semantic change, and dimensional difficulty
are outside that comparison.

**Unknown. The extra evaluation cost of new operators may be significant.**
Semantic mutation and crossover generally require solving inverse functions,
evaluating candidate semantics, or generating several offspring in a brood.
This can change the actual number of evaluations per cycle and the budgets
required for a fair comparison.

**Proposal. Separate the two probability levels.** The first selects
`mutation_kind` or `crossover_kind`. The second selects the operator target,
node position, semantic step size, brood size, size tolerance, or fallback.
After normalizing the weights, provide a read-only report of effective
probabilities and count accepted, rejected, and failed events.

**Proposal. Specify a minimum contract for semantic back-propagation.** The
operator should accept target semantics or a local residual, declare an upper
bound on extra evaluations, and use an explicit inverse-function registry.
Fall back to ordinary mutation for noninvertible or nonfinite candidates,
domain failures, invalid dimensions, or candidates exceeding maxsize.
Continue to enforce `check_constraints`, `validate_search_candidate`,
complexity limits, and the loss contract.

**Proposal. Introduce crossover changes gradually.** Measure complexity,
tree height, and semantic changes under size-matched crossover before adding
semantic brood or context-aware candidates. Candidates share an evaluation
context and cache. Fall back immediately to single-candidate crossover if the
budget is exceeded. Preserve the default until benchmarks demonstrate a benefit.

### 4.4 Survival, competition between existing and new members, and HOF

**Confirmed. AFP repeatedly computes dominance counts in the active set.**
The cost grows rapidly as the parent and offspring pool grows. The
2026-10-12 update removed the competitive strategy's structural hashing,
representative selection, and duplicate fill.

**Confirmed. Structural deduplication relies on a `UInt` hash.** Hashing
allows fast grouping, but this path does not confirm structural equality
when hashes match. A rare collision can group different candidates. In
addition, this definition of matching structure considers only the shape
of operators, features, and constants. Numerical expressions,
parameterized templates, and semantic equivalence require other checks.

**Unknown. The direction of `birth` and the resulting AFP selection pressure
need verification.** The code treats a larger `birth` as younger and uses
higher recency as a Pareto objective. Check the long-run distributions
under reset_birth, migration, guess injection, and deterministic mode.

**Proposal. Define a testable survival policy contract.** Specify the
child-parent gate, duplicate handling, nonfinite handling, tie-breaking,
complexity preferences, and birth resets during migration. For each
strategy, report the reasons for retaining or removing members and the
population age distribution.

**Proposal. Make AFP incremental.** For larger populations, maintain
approximate Pareto layers, a cost and age index, or a candidate window to
avoid a full O(n²) recomputation each cycle. Use a reference implementation
for differential tests before replacing the hot path.

### 4.5 Loss, asymmetric uncertainty, and numerical stability

**Confirmed. Explicit validation covers loss presets, uncertainty modes,
weights, and custom loss.** It checks valid values and mutual exclusivity.
This is among the better-defined contracts. `eval_case_losses` returns
`nothing` for custom objectives that cannot be safely decomposed, causing
parent selection to fall back to a scalar tournament.

**Confirmed. Asymmetric mode chooses the sigma side from the sign of the
residual and includes split-normal, robust, and Student-t branches.** This
path affects initialization, parent selection, constant optimization,
survival cost, HOF, and RNN-GPSR candidate quality.

**Unknown. The mathematical and statistical properties of all presets
still need an independent audit table.** Confirm the normalization
constants, continuity from both sides at residual zero, gradients or
subgradients, very small and very large sigma, very large residuals,
negative NLL, NaN and Inf, and data type promotion.

**Unknown. There is no uncertainty calibration benchmark.** The
implementation takes the supplied sigma as the likelihood scale. Coverage,
standardized residuals, NLL calibration, misspecified sigma, and side-specific
calibration still need metrics.

**Proposal. Build a loss reference suite.** Use hand-calculated values,
finite differences or automatic differentiation, extreme cases, and
multi-output or sliced data to verify agreement across `eval_loss`,
`eval_case_losses`, `eval_cost`, the constant optimizer, and HOF ordering.
Record mathematical conventions separately so that `loss_scale` stays
distinct from a log-space residual transform.

**Proposal. Include uncertainty diagnostics in search reports.** Record the
mode, preset, sigma summary, standardized residual distribution, and
calibration metrics in addition to the selected equation's raw loss.

### 4.6 Population specialization and migration

**Confirmed. A profile is a view of soft preferences.** The global
expression type, hard constraints, loss, and population size remain global.
This prevents profiles from bypassing dimensional or structural constraints.
The documentation should state more clearly which fields are always shared.

**Confirmed. Built-in role biases identify operator families by function
object identity.** To handle custom operator enumerations, wrapped
functions, parameterized operators, or new operator families, users may
need to supply a matrix manually. The built-in profiles can behave
neutrally in those cases.

**Confirmed. Profile validation checks matrix shapes, finite and
nonnegative values, and mutation and crossover list lengths.** Check
zero rows, zero destination columns, empty mutation or crossover lists,
duplicate profile IDs, and behavior after changes to roles or operator sets.

**Confirmed. Ordinary migration randomly selects a source in a population
group with the same profile ID.** HOF migration filters the global
frontier for the target profile. This implements the two-level topology
described by the user and depends on the destination's effective profile
view and candidate compatibility.

**Confirmed. The migration path uses `default_rng()`.** The search loop
has no shared explicit RNG parameter at its migration source selection and
`migrate!` calls. **Unknown. The migration guarantees for deterministic
mode and seeding need verification.** For reproducibility across workers,
cycles, and profiles, define the source of seed streams and worker-local
RNGs explicitly. Global RNG state alone is insufficient.

**Confirmed. `migrate!` samples the replacement count from a Poisson
distribution.** `fraction_replaced` sets the expected count. With small
populations or fractions, many cycles may have no actual replacements.
**Unknown.** Whether to keep this stochastic behavior or offer exact,
binomial, and Poisson modes remains open.

**Unknown. Specialization may affect global HOF quality in either
direction.** Role biases might increase structural diversity or restrict
islands to unsuitable operator families. There is no long-run evidence
on profile-local diversity, cross-profile novelty, migration acceptance,
or HOF contribution.

**Proposal. Divide profile responsibilities into three layers.**

1. `ProfileSpec` declares operator, mutation, and crossover preferences.
2. `ProfileRuntime` caches effective weights, RNG streams, statistics,
   and failure reasons.
3. `MigrationPolicy` independently declares source topology, candidate
   compatibility, novelty, fraction, and replacement count.

This gives the specialization and migration policies separate owners
instead of combining them in a single `IslandProfile` structure.

### 4.7 Cross-system behavior, constraints, and engineering quality

**Confirmed. MySRCore has its own package identity and retains much of the
upstream module organization.** Upstream synchronization, the MySRCore
public wrapper, the MySR bridge, and frontend parameter normalization need
to stay aligned. A default changed in Julia alone can change the policy
that Python actually uses.

**Confirmed. Dimensional constraints apply to initial trees, mutation,
crossover, constant optimization, seeding, HOF, and prediction.** Semantic
operators must cover templates, shared graphs, the `C_dim` wrapper, and
the fallback for custom expressions in addition to ordinary `Expression`.

**Confirmed. Backend tests run through `test/runtests.jl`.** The harness
has many focused testsets. The combination matrix for parent selection
and survival, loss, profiles and migration, templates, RNN, and dimensions
still needs clearly layered test entry points.

**Unknown. Resource behavior for the full combinations needs measurement.**
For example, epsilon-lexicase, uncertainty, profiles, migration, and
semantic candidate evaluation together can raise loss evaluations, memory
use, and worker serialization costs. Focused smoke tests do not establish
performance on searches with long budgets.

**Proposal. Establish contract tests before algorithm benchmarks.**
Contract tests check types, defaults, fallbacks, seeds, dimensional
constraints, and HOF invariants. Benchmarks compare recovery, frontier,
test error, evaluations, elapsed time, memory, failure rates, and profile
contribution.

## 5. Proposed algorithm improvements

### Phase A. Unify contracts and diagnostics

- Define shared names for parent selection, epsilon, survival, mutation and
  crossover probabilities, profiles, and migration.
- Define requested, effective, and fallback states and retain them in
  traces and reports.
- Standardize RNG injection so that serial, multithreading, multiprocessing,
  and deterministic modes have clear behavior.
- Expose final effective mutation and crossover weights and counters for each
  event type.
- Establish mathematical reference tables and numerical boundary tests for
  loss presets.

### Phase B. Control the default-policy transition

- Retain the previous defaults as a compatibility mode and add an explicit
  `default_policy` or a versioned policy set.
- Compare the four combinations of tournament and epsilon-lexicase with
  regularized evolution and AFP in a matched benchmark with identical data,
  seeds, budgets, and resources.
- Decide whether to set epsilon-lexicase and AFP as the default once evidence
  for fallbacks, timeouts, evaluation counts, and the HOF and frontier is complete.

### Phase C. Refine mutation and crossover

- Implement the basic semantic back-propagation contract first, covering
  inverse-function registration, local semantic targets, constraint checks,
  fallback on failure, and the extra evaluation budget.
- Compare ordinary mutation, semantic mutation, size-matched crossover,
  semantic brood, and combined strategies.
- Record success rate, mean additional evaluations, change in tree size,
  semantic distance, loss improvement, constraint failures, and elapsed time
  for each new policy.

### Phase D. Adapt profiles and migration

- Verify whether static role profiles increase cross-island structural
  diversity and HOF contribution.
- Consider adapting profile strength using case loss, operator usage, novelty,
  or local stagnation.
- Make migration frequency, candidate policy, and replacement count
  independently ablatable.
- Investigate maintaining both profile-local and global HOFs to avoid
  long-term bias from global HOF filtering.

### Phase E. Improve performance and long-term stability

- Optimize epsilon-lexicase buffers and caches and repeated AFP computations.
- Add collision-free confirmation or a structural equality fallback for
  structural signatures.
- Measure allocation, evaluation throughput, worker communication, garbage
  collection, and peak memory separately.
- Run stability experiments with long budgets across seeds, operator families,
  uncertainty modes, and population sizes.

## 6. Benchmark and acceptance matrix

Retain the full HOF and Pareto frontier, per-complexity metrics, evaluations,
elapsed time, resource use, and failure information for every algorithmic
conclusion. The minimum comparison matrix is as follows.

| Axis | Minimum comparisons |
|---|---|
| Parent | Tournament and epsilon-lexicase. MAD and explicit epsilon after implementation. |
| Survival | Regularized evolution and AFP. |
| Mutation | Baseline, affinity, and semantic back-propagation. |
| Crossover | Subtree, size-matched, and semantic candidate after implementation. |
| Population | Generalist, fixed profiles, and profile groups. |
| Migration | Off, ordinary within-profile, HOF, and both. |
| Loss | Ordinary, symmetric uncertainty, and asymmetric uncertainty. |
| Execution | Serial, multithreading, and multiprocessing with fixed thread counts, seeds, and budgets. |

Report these metrics separately.

- Search quality, including validation and test error, exact and semantic
  recovery, and recovery across the full frontier.
- Diversity, including unique structure count, operator usage, profile-local
  novelty, and HOF contribution.
- Cost, including actual evaluations, elapsed time, allocation, peak memory,
  and worker communication.
- Stability, including variance across seeds, timeouts, nonfinite results,
  constraint failures, fallbacks, and crash categories.
- Loss, including NLL, standardized residuals, and coverage and calibration
  in uncertainty modes.

Pipeline smoke tests, a single serial fit, a single selected equation, and
focused unit tests provide limited evidence. Claims of general performance
improvement require the matched comparisons above.

## 7. Decisions required before the next implementation phase

Decide each of the following before changing the code.

1. Whether the epsilon API takes a single `Float64`, a value relative to
   the case or data scale, or a configuration object with several modes.
2. The default epsilon value and behavior for zero MAD, weighted cases,
   and nonfinite loss.
3. Whether to change the parent and survival defaults through a versioned
   policy or by changing the defaults in `Options` directly.
4. The target semantics, inverse-function set, extra evaluation budget,
   and fallback on failure for semantic back-propagation.
5. Whether to expose both levels of mutation and crossover weights to Python.
6. Whether the first semantic crossover uses a single candidate, a brood,
   context-aware selection, or a combination.
7. Whether profiles can affect parent selection, survival, loss, and budgets
   or stay limited to soft operator preferences.
8. Whether the migration replacement count uses a Poisson distribution,
   a binomial distribution, an exact fraction, or configurable modes.
9. Whether deterministic mode requires identical events across parallel
   backends or guarantees reproducible seeds and statistics only.
10. Benchmark thresholds and tolerances for failures and timeouts before a
    new policy becomes the default.

## 8. First-phase conclusions

**Confirmed.** At this stage MySRCore had a working foundation for parent
selection, three survival strategies, loss and uncertainty, mutation
affinity, size-matched crossover, population profiles, ordinary migration,
and HOF migration. Existing tests covered many local contracts.

**Confirmed.** At this stage the system still defaulted to tournament and
regularized evolution. Epsilon-lexicase had no public epsilon configuration,
semantic back-propagation mutation did not exist, and size-matched crossover
was opt-in.

**Unknown.** Whether new policies improve the HOF, Pareto frontier,
generalization, speed, or resource efficiency remains open. Whether
specialized profiles outperform generalists or asymmetric loss improves
calibration and recovery also requires matched benchmarks.

**Decision for this phase.** Define contracts, defaults, fallback behavior,
randomness, probability diagnostics, loss mathematics, and combined
acceptance checks before introducing operators and changing default
policies in stages. Treat proposals as future work and use algorithmic
evidence to assess algorithmic claims.

## 9. Main evidence sources

- Options, defaults, and validation in `src/Options.jl` and
  `src/OptionsStruct.jl`.
- Parent selection and survival in `src/ParentSelection.jl`,
  `src/Population.jl`, and `src/RegularizedEvolution.jl`.
- Mutation and crossover in `src/Mutations.jl`, `src/MutationWeights.jl`,
  `src/MutationFunctions.jl`, `src/Mutate.jl`, `src/Crossovers.jl`, and
  `src/Crossover.jl`.
- Loss and uncertainty in `src/LossFunctions.jl` and `src/Dataset.jl`.
- Profiles and migration in `src/PopulationMigration.jl`,
  `src/Migration.jl`, and `src/SymbolicRegression.jl`.
- Regression and combination tests in `test/runtests.jl`.
- Upstream and release boundaries in `FORK_CHANGES.md` and `CHANGELOG.md`.
- Workspace evidence rules in the root `AGENTS.md`,
  `reference/DEVELOPMENT_SUMMARY.md`, and `review.md`.

## 10. First-phase implementation update (2026-09-22)

The isolated branch `feature/core-quality-v1-20260922` implemented these
changes. The canonical default policies stayed as they were at this stage.

- `Options` gained `epsilon` and `epsilon_mode`. The system defaults are
  `epsilon=nothing, epsilon_mode=:mad`, which adapt to the current case's
  MAD. The `:absolute` and `:relative` modes require explicit values.
  With `:mad`, an explicit value is a lower bound on MAD, which avoids
  incorrectly narrowing the candidate set when MAD is zero.
- Added `SemanticBackpropMutation` with a default weight of `0.0`. The
  first version follows the inverse semantic path, checks finiteness, and
  robustly replaces constants for ordinary binary trees. Shared graphs,
  nonbinary nodes, noninvertible operators, and nonfinite targets use a
  safe fallback. This serves as a testable contract baseline for a future
  sparse semantic fitter.
- Key sampling steps in mutation, crossover, parent selection, cycles,
  optimization, and migration now use explicit RNGs. A fixed-seed serial
  search reproduced the same sequence of expressions. Parallel execution
  guarantees independent streams and reproducible statistics at this
  stage. Event-by-event reproducibility remains open.
- Key Options inputs now raise `ArgumentError`. AFP reuses dominance counts
  within a round. Survival and migration confirm matching structural hashes
  through recursive equality checks. Profile affinity requires at least one
  positive destination weight per source operator.
- Added tests for the API, semantic mutation, epsilon modes, and failure
  boundaries. The full MySRCore `Pkg.test` passed, and the focused MySR
  population-migration bridge tests reported `4 passed`.

Local diagnostics gave a median of about `3.09e-5 s` for a 64×128
epsilon-lexicase absolute-threshold case and about `0.00358 s` after warmup
for a small serial search with 1 population, 10 members, and 4 cycles.
These figures support regression tracking and order-of-magnitude checks.
Use the matched benchmark in section 6 for broader comparisons.

## 11. Second-phase default-policy and quality review update (2026-09-22)

- At this stage, v2 switched the defaults to
  `parent_selection=:epsilon_lexicase` and
  `survival_strategy=:age_fitness_pareto`. Explicit tournament,
  regularized evolution, and competitive age-fitness were still available.
- `default_options(v"1.0.0")` retains the previous policies.
  `default_options(v"2.0.0-alpha")` and the current `default_options()`
  use the new policies. `Options(defaults=...)` resolves any policies
  left unspecified from the selected profile.
- The default lexicase policy still falls back safely to tournament
  with batching, a custom aggregate loss, or an elementwise loss that
  cannot be decomposed. It retains the effective policy and fallback reason
  diagnostics.
- A second review of the main search path closed explicit RNG gaps in
  surrogate exploration and deprecated `sample_mutation`. The plugin
  wrapper keeps its legacy two-argument calling convention.
- The full MySRCore test suite passed. The new parent-policy tests passed
  `50/50` and the surrogate-gate tests passed `11/11`. The focused Python
  tests reported `10 passed`. A bridge smoke test confirmed that Julia
  received lexicase and AFP as the default policies.
