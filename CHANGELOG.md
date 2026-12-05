## 0.3.1 — 2026-12-04

- Add training-data initialization for nested links, sparse quotients,
  multivariate phases, and compositional expressions.
- Shorten default population dispatches under finite search time limits.
- Integrate these search changes with the 0.2.5 dimensional initializers and
  opt-in exact child-refinement reuse.

## 0.1.4 — 2026-11-26

In bounded subtree crossover, select the best legal offspring separately for
each lineage and allow reciprocal swaps at two context-aligned sites.

## 0.1.3 — 2026-11-25

Variable mutation can compare two legal replacements on up to 16 training rows before passing the selected expression to the usual evaluation and constant optimization.

## 0.1.2 — 2026-11-21

Release the broodcopy1 search snapshot, paired with MySR 0.1.2.

- Add bounded brood subtree crossover as the default crossover for supported
  standard L2 searches. Each crossover evaluates a bounded set of legal child
  pairs on a sampled probe and preserves the existing fallback path for
  unsupported configurations.
- Add the retained bounded initialization proposals used by the released
  broodcopy1 benchmark snapshot.
- Preserve the source-matched tests for crossover, initialization, and existing
  Core contracts.

The release selection is based on the preserved 24-task recovery-first
comparison. The benchmark-scoped result was 16 wins, 7 ties, and 1 loss against
PySR. This evidence does not establish universal performance superiority.

# Changelog

## 0.1.1 — 2026-10-27

Record the retained G116 cumulative enhancements with MySR 0.1.1.

- Linear/residual constant optimization and stable affine/rational finalization.
- Weighted and dimensional feature priors and physical optimizer-work accounting.
- Search statistics, independent initialized population snapshots, and serial
  loss stopping between initial population searches.

Production code and tests retain the qualified G116 implementation. Its completed
package suite recorded 54,939 passed assertions across 196 testsets; version
metadata does not represent a new full-suite run or a general performance claim.

## 0.1.0 — 2026-10-16

First official paired release with MySR 0.1.0, starting from the completed local
codebase. Previous development labels are retired; the full Git history remains.

- Evolutionary expression search, HOF/Pareto state, constant optimization,
  expression/template support and dimensional contracts.
- Configurable selection/survival, profiles, migration, mutation/crossover,
  semantic refinement and optional AFE/RNN-GPSR integration.
- Optional parent/offspring surrogate scoring with true-score verification.
- Synchronized MySR bridge and Agent handbook/skill.

This version reset changes product identity and release metadata. It does not
establish a new algorithmic speed or quality claim. Earlier development notes
remain in [the historical changelog](docs/history/pre-0.1-development-changelog.md).
