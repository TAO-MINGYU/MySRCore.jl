<div align="center">
  <img src="assets/mysrcore-lockup.svg" alt="MySRCore" width="600">
  <p><strong>A search core for interpretable symbolic regression.</strong><br>
  Evolutionary expression search, dimensional contracts, and Pareto frontiers for MySR.</p>
  <p>
    <a href="https://github.com/TAO-MINGYU/MySRCore.jl/releases"><img src="https://img.shields.io/github/v/release/TAO-MINGYU/MySRCore.jl?display_name=tag&amp;style=flat-square&amp;label=release" alt="Latest release"></a>
    <a href="https://github.com/TAO-MINGYU/MySRCore.jl/blob/main/LICENSE"><img src="https://img.shields.io/github/license/TAO-MINGYU/MySRCore.jl?style=flat-square" alt="Apache 2.0 license"></a>
    <a href="https://github.com/TAO-MINGYU/MySRCore.jl"><img src="https://img.shields.io/github/stars/TAO-MINGYU/MySRCore.jl?style=flat-square&amp;label=stars" alt="GitHub stars"></a>
  </p>
  <p>
    <a href="#quickstart">Quickstart</a>&nbsp;&middot;&nbsp;
    <a href="#result-preview">Result preview</a>&nbsp;&middot;&nbsp;
    <a href="#capabilities">Capabilities</a>&nbsp;&middot;&nbsp;
    <a href="#architecture">Architecture</a>&nbsp;&middot;&nbsp;
    <a href="#development">Development</a>
  </p>
</div>

> MySRCore is an independent fork derived from SymbolicRegression.jl. It is not an official SymbolicRegression.jl release.

## Overview

MySRCore is the search core behind [MySR](https://github.com/TAO-MINGYU/MySR), a general-purpose symbolic regression project. It searches over mathematical expressions, evaluates their loss, optimizes constants, applies structural and dimensional checks, and maintains an inspectable Hall of Fame (HOF) / Pareto frontier.

The package keeps a low-level interface available for direct research use while giving MySR a stable backend boundary. Python users normally encounter MySRCore through MySR, while direct callers can use the core API itself.

> [MySRCore 0.3.1](https://github.com/TAO-MINGYU/MySRCore.jl/releases/tag/v0.3.1)
> expands GPSR initialization for nested, rational, and compositional expressions.
> [MySR 0.3.1](https://github.com/TAO-MINGYU/MySR/releases/tag/0.3.1) pins this
> exact backend commit through JuliaPkg.

| Choose MySRCore when you want | Choose MySR when you want |
| --- | --- |
| Direct control over search and expression internals | A Python and scikit-learn-style workflow |
| HOF/Pareto results, dimensions, and custom options | Data preparation, prediction replay, and exports |

## Why MySRCore?

- **A focused search engine**: configure operators, populations, evolution budgets, and parallelism at the Julia layer.
- **Inspectable equations**: retain expression trees, losses, complexity, and Pareto-dominating candidates instead of returning only one opaque model.
- **Physical contracts**: use empirical, semi-theoretical, or theoretical policies with explicit input and output dimensions.
- **A stable product boundary**: connect the MySR Python frontend to a package whose public identity is `MySRCore`.

## Installation

Install the pinned release directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/TAO-MINGYU/MySRCore.jl", rev="v0.3.1")
using MySRCore
```

MySR installs the compatible MySRCore release automatically through JuliaPkg. Direct Julia users only need this repository when they want to work with the backend API itself or develop the two repositories together.

## Quickstart

This example is adapted from the SymbolicRegression.jl 2.0.0-beta.8 quickstart.

The low-level interface accepts column-major data with shape `features x rows`:

```julia
using MySRCore

X = randn(Float32, 2, 100)
y = 2 * cos.(X[2, :]) + X[1, :] .^ 2 .- 2

options = Options(
    binary_operators=[+, *, /, -],
    unary_operators=[cos, exp],
    populations=20,
)

hall_of_fame = equation_search(
    X,
    y;
    niterations=40,
    options=options,
    parallelism=:multithreading,
)

dominating = calculate_pareto_frontier(hall_of_fame)

for member in dominating
    complexity = compute_complexity(member, options)
    equation = string_tree(member.tree, options)
    println("complexity=$(complexity)\tloss=$(member.loss)\t$(equation)")
end
```

Each `PopMember` stores an expression tree and its loss. The Pareto frontier provides a compact view of the accuracy-complexity tradeoff, and the expression tree can be evaluated directly:

```julia
tree = dominating[end].tree
prediction, did_succeed = eval_tree_array(tree, X, options)
```

## Result preview

<div align="center">
  <img src="assets/result-preview.svg" alt="Illustrative MySRCore Hall of Fame and Pareto view with complexity, loss, and string trees" width="960">
</div>

The figure shows the shape of a low-level result: expression representations
remain inspectable while loss and complexity expose the Pareto tradeoff. The
values are synthetic and are not benchmark evidence.

<div align="center">
  <img src="assets/mysrcore-icon-tree.svg" alt="MySRCore expression tree" width="108">
  <img src="assets/mysrcore-icon-pareto.svg" alt="MySRCore Pareto frontier" width="108">
  <img src="assets/mysrcore-icon-dimensions.svg" alt="MySRCore dimensional contract" width="108">
</div>

<p align="center"><sub>Expression trees&nbsp;&nbsp;·&nbsp;&nbsp;Pareto search&nbsp;&nbsp;·&nbsp;&nbsp;Dimensional contracts</sub></p>

## Capabilities

| Area | What MySRCore provides |
| --- | --- |
| Expression search | Evolutionary symbolic regression with configurable operators and search budgets. |
| Evaluation | Fast expression evaluation with explicit success flags for invalid numerical results. |
| Complexity control | Complexity scoring and Pareto-frontier maintenance for interpretable model selection. |
| Constant optimization | Backend-owned optimization of numeric constants in candidate expressions. |
| Child refinement | Optional bounded optimization and simplification of newly generated children before acceptance. |
| Parent selection | Tournament or epsilon-lexicase selection with adaptive MAD, absolute, or relative epsilon thresholds. |
| Surrogate-assisted evaluation | Optional local KNN gating of expensive candidate evaluations; disabled by default, trained only from true evaluations, and synchronized between populations through immutable round snapshots. |
| Dimensional analysis | Static dimension inference and hard candidate checks for constrained formula types. |
| Initialization | User guesses and optional RNN-GPSR proposal callbacks before formal search. |
| Core integration | Direct API plus compatibility with the MySR Python frontend through JuliaPkg. |

When `rnn_gpsr_seeding=true`, the callback seeding stage uses an independent
lightweight GPSR budget: `rnn_gpsr_populations=1`,
`rnn_gpsr_population_size=8`, `rnn_gpsr_niterations=1`, and
`rnn_gpsr_ncycles_per_iteration=4` by default. These values do not inherit the
formal search population or iteration settings. `rnn_gpsr_cycles` is retained
as a compatibility alias for `rnn_gpsr_ncycles_per_iteration`.

## Dimensional workflows

For dimension-aware search, pass seven-component exponent vectors in the order length, mass, time, current, temperature, luminosity, and amount. The policy is selected by `formula_type`:

- `:empirical` ignores dimensions.
- `:semi_theoretical` requires dimension metadata and permits a single dimensionful outer coefficient after the internal expression is validated.
- `:theoretical` requires dimension metadata and validates the final expression against the target dimension.

```julia
using MySRCore

X = reshape(Float64[1, 2, 3, 4], 1, :)
y = 3 .* vec(X) .^ 2

options = Options(
    formula_type=:theoretical,
    binary_operators=[+, *, /, -],
    default_plugins=(),
)

hall_of_fame = equation_search(
    X,
    y;
    options=options,
    niterations=20,
    variable_names=["x1"],
    X_dimensions=[[1, 0, 0, 0, 0, 0, 0]],
    y_dimensions=[2, 0, 0, 0, 0, 0, 0],
    parallelism=:serial,
)
```

These checks are backend contracts. They are also used when MySR's Python feature-engineering and RNN-GPSR layers propose candidates for the formal search.

## MySR integration

The two repositories have deliberately separate responsibilities:

| Repository | Public role |
| --- | --- |
| [MySR](https://github.com/TAO-MINGYU/MySR) | Python frontend, data preparation, feature proposals, prediction replay, and exports. |
| **MySRCore** | Expression search, evaluation, dimensional legality, constant optimization, and HOF maintenance. |

Use MySR when you want a Python and scikit-learn style workflow. Use MySRCore directly when you need low-level search control, custom integration, or direct access to expression and search internals.

The Python bridge forwards the canonical `populations` and `population_size`
fields and exposes the optional `child_refinement`, `epsilon`, and
`epsilon_mode` controls without changing their backend defaults. MySRCore remains
the authority for validating these search options.

## Architecture

<div align="center">
  <img src="diagrams/mysrcore-stack.svg" alt="MySRCore architecture: MySR frontend and Julia callers connect to the MySRCore search engine and Pareto results" width="980">
</div>

MySRCore keeps the retained SymbolicRegression.jl engine behind the package identity `MySRCore` and re-exports its public search interface. The backend owns the expression search and candidate legality; the MySR frontend owns Python-facing orchestration and feature preparation.

## Relationship to SymbolicRegression.jl

MySRCore is derived from [SymbolicRegression.jl](https://github.com/astroautomata/SymbolicRegression.jl), version 2.0.0-beta.8 at commit `35d45fd625dc8df0067df60c72b615d83518ed44`. Upstream attribution and the independent changes are recorded in [NOTICE](https://github.com/TAO-MINGYU/MySRCore.jl/blob/main/NOTICE), [VENDORING.md](https://github.com/TAO-MINGYU/MySRCore.jl/blob/main/VENDORING.md), and [FORK_CHANGES.md](https://github.com/TAO-MINGYU/MySRCore.jl/blob/main/FORK_CHANGES.md).

MySRCore preserves the upstream algorithmic lineage while maintaining its own package identity, release version, dimensional contracts, and MySR bridge. It does not represent the upstream project's official release channel.

### Development assistance

OpenAI Codex assisted with parts of the MySRCore implementation and regression tests, including integration with MySR for RNN-guided population seeding. It also helped prepare release documentation and attribution notices.

## Development

Clone the backend and load it as a development package:

```bash
git clone https://github.com/TAO-MINGYU/MySRCore.jl.git
cd MySRCore.jl
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

For joint frontend/backend development, keep the repositories as siblings:

```text
MySR/
|-- MySR/          # Python frontend
`-- MySRCore.jl/   # search core
```

The Python frontend can temporarily point JuliaPkg at this local checkout during development. The released MySR configuration pins an exact MySRCore commit.

## Status

MySRCore is research software under active development. The core search path and package-contract tests are maintained; dimensional workflows, feature engineering, and RNN-GPSR should still be evaluated against the intended dataset and search budget before being used for scientific conclusions.

## Citation

For software citations, see [CITATION.md](CITATION.md). MySRCore retains
upstream attribution and documents the independent package changes in
[NOTICE](NOTICE), [VENDORING.md](VENDORING.md), and [FORK_CHANGES.md](FORK_CHANGES.md).

## License

MySRCore is released under the [Apache License 2.0](https://github.com/TAO-MINGYU/MySRCore.jl/blob/main/LICENSE). Upstream copyright and attribution are retained.
