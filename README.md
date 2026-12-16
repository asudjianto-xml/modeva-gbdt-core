# modeva-gbdt Core

`modeva-gbdt-core` fits gradient-boosted trees with XGBoost, LightGBM or CatBoost and rewrites the fitted
ensemble exactly as a purified functional-ANOVA model: an intercept plus main effects and two-way interactions.
Each component has mean zero under the product of the training marginals, so the decomposition is unique and
each component's variance share says how much of the model it carries.

The Core edition is limited to two-way interactions. A request that implies an interaction of three or more
features raises `ValueError`. Trees deeper than two are allowed when their interactions are restricted to pairs,
which is what the two-stage `FANOVASelect*` estimators do: a depth-2 screen picks the pairs, and the final trees
may use only those pairs. Linear-leaf trees (`FANOVALinearGBDT*`, LightGBM) are limited to depth 1, so their
components are main effects.

It is distributed as compiled wheels under the PolyForm Internal Use License 1.0.0 and builds on
[`modeva-tfm-core`](https://github.com/knowlytix/modeva-tfm-core), the Core edition of modeva-tfm, which pip
installs with it. Plotting (plotly) is included: every component plot, the main-effects grid and the effects report
work out of the box.

## Install

Download the wheel for your platform and Python version from the
[releases](https://github.com/knowlytix/modeva-gbdt-core/releases), or let pip pick it:

```
pip install modeva-gbdt-core xgboost \
    --find-links https://github.com/knowlytix/modeva-gbdt-core/releases/expanded_assets/v0.1.1 \
    --find-links https://github.com/knowlytix/modeva-tfm-core/releases/expanded_assets/v0.1.0
```

Wheels are built for CPython 3.11 to 3.13 on Windows (x86-64), Linux (manylinux, x86-64) and macOS 11 or later
(arm64 and x86-64). The import name is `modeva_gbdt`. Install `xgboost`, `lightgbm` or `catboost` for the backend
you use. On macOS, XGBoost and LightGBM need the OpenMP runtime: `brew install libomp`.

## Example

```python
from modeva_gbdt import FANOVAGBDTClassifier, FANOVASelectGBDTClassifier

# main effects and all pairs; non-decreasing in "utilization", non-increasing in "income"
m = FANOVAGBDTClassifier("xgboost", max_depth=2, monotonic_cst={"utilization": 1, "income": -1},
                         n_estimators=3000, early_stopping_rounds=100, random_state=0).fit(X, y)
m.effect_importance()            # variance share of every component
m.monotonicity_certificate_      # exact check of the constraints on the fitted score

# depth-2 screen selects pairs; final trees of depth 4 restricted to them
s = FANOVASelectGBDTClassifier("xgboost", screen_depth=2, final_depth=4, min_variance_share=0.001,
                               early_stopping_rounds=100, random_state=0).fit(X, y)
s.selected_interactions_
s.predict_components(X)          # per-row value of every component

from modeva_gbdt import plot_component, plot_main_effects
plot_main_effects(m, X=X)        # every main effect on one grid
plot_component(m, ("utilization", "income"), X=X)   # a pair as a heatmap
m.report(X, y)                   # effects report (variance shares by component and order)
```

## License

PolyForm Internal Use License 1.0.0; see `LICENSE` and `NOTICE`. It allows any organization, commercial ones included, to use the software for its internal business operations, and does not allow redistribution. Higher-order interactions and the other Pro features are in modeva-gbdt Pro, which is free for noncommercial use under the PolyForm Noncommercial License 1.0.0; commercial use of Pro requires a commercial license.
