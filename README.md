# modeva-gbdt Basic

`modeva-gbdt-basic` fits gradient-boosted trees with XGBoost, LightGBM or CatBoost and rewrites the fitted
ensemble exactly as a purified functional-ANOVA model: an intercept plus main effects and two-way interactions.
Each component has mean zero under the product of the training marginals, so the decomposition is unique and
each component's variance share says how much of the model it carries.

The Basic edition is limited to two-way interactions. A request that implies an interaction of three or more
features raises `ValueError`. Trees deeper than two are allowed when their interactions are restricted to pairs,
which is what the two-stage `FANOVASelect*` estimators do: a depth-2 screen picks the pairs, and the final trees
may use only those pairs.

It is distributed as compiled wheels under the Apache License 2.0 and depends on the Apache-licensed
[`modeva-core`](https://github.com/asudjianto-xml/modeva-core).

## Install

Each [release](https://github.com/asudjianto-xml/modeva-gbdt-basic/releases) carries one wheel per platform and
Python version, and the `modeva-core` wheel it depends on. pip picks nothing automatically from a release page, so
install `modeva-core` first and then the wheel that matches your system, for example on Linux with Python 3.12:

```
R=https://github.com/asudjianto-xml/modeva-gbdt-basic/releases/download/v0.1.0
pip install $R/modeva_core-0.1.0-py3-none-any.whl
pip install $R/modeva_gbdt_basic-0.1.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl
pip install xgboost        # or lightgbm / catboost
```

| Platform | Wheel suffix |
|---|---|
| Windows x86-64 | `cp3XX-cp3XX-win_amd64.whl` |
| Linux x86-64 (glibc 2.17 or later) | `cp3XX-cp3XX-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl` |
| macOS 11 or later, Apple silicon | `cp3XX-cp3XX-macosx_11_0_arm64.whl` |
| macOS 11 or later, Intel | `cp3XX-cp3XX-macosx_11_0_x86_64.whl` |

`cp3XX` is `cp311`, `cp312` or `cp313` for CPython 3.11, 3.12 or 3.13. The import name is `modeva_gbdt`. On macOS,
XGBoost needs the OpenMP runtime: `brew install libomp`. The source of `modeva-core` is at
[asudjianto-xml/modeva-core](https://github.com/asudjianto-xml/modeva-core).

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
```

## License

Apache License 2.0; see `LICENSE`.
