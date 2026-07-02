# ridge-collinearity-valley

L2 regularization is usually introduced as an overfitting fix. This demo
shows its *other* job: resolving multicollinearity — and, along the way,
explains why the method is literally named **ridge** regression.

## Why

When two features are (nearly) copies of each other, the least-squares loss
over the coefficients (θ1, θ2) is not a bowl but a **valley**: any split of
the total weight between the two collinear features fits equally well, so
there is no unique minimizer. Flip the sign (maximize likelihood instead of
minimizing squared error) and the valley becomes a *ridge* — hence the name.

Adding the penalty `λ·(θ1² + θ2²)` curves the valley floor into a bowl with
one global minimum. This repo makes that visible twice:

1. **Geometrically** — 3D loss surfaces with and without the penalty.
2. **Statistically** — bootstrap refits where the OLS coefficients swing by
   orders of magnitude while ridge coefficients barely move (and the OLS
   *sum* θ1+θ2 stays stable, which is the valley in numeric form).

## Code map

| File | What it does |
|------|--------------|
| `surface.py` | Generates two nearly-collinear features, evaluates the loss on a (θ1, θ2) grid for λ=0 and λ=10, plots both 3D surfaces to `rss_surfaces.png`, and prints a "near-minimum fraction" diagnostic that quantifies the flat valley. |
| `stability.py` | 500 bootstrap resamples: closed-form OLS vs. ridge `(XᵀX + λI)⁻¹Xᵀy`. Reports per-coefficient means ± stds and the OLS instability ratio. |
| `requirements.txt` | numpy, matplotlib. |

## How the pieces fit

```mermaid
flowchart LR
    D[Synthetic data\nx2 = x1 + tiny noise] --> S[surface.py\nloss grid, lam=0 vs lam=10]
    D --> B[stability.py\n500 bootstrap refits]
    S --> P[rss_surfaces.png\nvalley vs bowl]
    B --> T[console: coefficient\nstd OLS vs ridge]
```

## Run it

```bash
pip install -r requirements.txt
python surface.py     # 3D surfaces + valley diagnostic
python stability.py   # bootstrap coefficient stability
```

Expected outcome: the unpenalized surface reports a large near-minimum grid
fraction (a flat valley of minimizers); the penalized one collapses to a
single point. The bootstrap shows OLS coefficient standard deviations tens
of times larger than ridge's, while θ1+θ2 stays pinned in both.

Related reading: scikit-learn's
[Ridge regression](https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression)
docs cover the estimator used in practice; this repo re-derives the effect
from scratch with numpy so the geometry is explicit.
