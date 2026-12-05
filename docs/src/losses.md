# Losses

> Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.

These losses, and their documentation, are included
from the [LossFunctions.jl](https://github.com/JuliaML/LossFunctions.jl)
package.

Pass the function as, e.g., `elementwise_loss=L1DistLoss()`.

You can also declare your own loss as a function that takes
two (unweighted) or three (weighted) scalar arguments. For example,

```
f(x, y, w) = abs(x-y)*w
options = Options(elementwise_loss=f)
```

## Regression

Regression losses work on the distance between targets
and predictions: `r = x - y`.

```@docs
LPDistLoss{P}
L1DistLoss
L2DistLoss
PeriodicLoss
HuberLoss
L1EpsilonInsLoss
L2EpsilonInsLoss
LogitDistLoss
QuantileLoss
```

## Classification

Classifications losses (assuming binary) work on the margin between targets
and predictions: `r = x y`, assuming the target `y` is either `-1`
or `+1`.

```@docs
ZeroOneLoss
PerceptronLoss
LogitMarginLoss
L1HingeLoss
L2HingeLoss
SmoothedL1HingeLoss
ModifiedHuberLoss
L2MarginLoss
ExpLoss
SigmoidLoss
DWDMarginLoss
```

## Native pseudo-Huber numerical range

The `pseudo_huber` and `asymmetric_pseudo_huber` presets use a scaled,
rationalized expression for ordinary Float32/Float64 residuals and thresholds.
This retains small positive losses and avoids intermediate overflow when the
mathematical loss is representable. Genuine result underflow and overflow still
follow the output floating-point type. Observation weights and measurement
uncertainty keep their existing aggregation and standardization rules.

The mathematical loss and threshold retain their usual meaning. This numerical
change does not establish faster fitting; assess the complete search with the
chosen robust objective and compute budget.
