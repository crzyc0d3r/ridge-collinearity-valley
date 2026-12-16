# Ridge regression with nearly collinear features

Fit two highly correlated features with ordinary least squares (OLS)
and ridge regression. A loss surface and repeated bootstrap fits show
how the penalty affects the stability of individual coefficients.

## Why the loss surface has a valley

With two identical columns, the prediction depends only on
$`\theta_1+\theta_2`$. Any pair with the same sum gives the same loss.
Nearly identical columns produce a shallow valley. The optimum can still
be unique, but a small change in the sample can move it far along the valley.

Adding the ridge penalty $`\lambda(\theta_1^2+\theta_2^2)`$ for positive
$`\lambda`$ adds curvature in that direction. Compare the two surfaces, then
look at the bootstrap spread of the individual coefficients and their sum.

## Code map

| File | What it does |
|------|--------------|
| `surface.py` | Generates two nearly-collinear features, evaluates the loss on a $`(\theta_1,\theta_2)`$ grid for $`\lambda=0`$ and $`\lambda=10`$, plots both 3D surfaces to `rss_surfaces.png`, and prints a "near-minimum fraction" diagnostic that quantifies the flat valley. |
| `stability.py` | 500 bootstrap resamples: closed-form OLS vs. ridge $`(X^{\mathsf T}X+\lambda I)^{-1}X^{\mathsf T}y`$. Reports per-coefficient means ± stds and the OLS instability ratio. |
| `requirements.txt` | numpy, matplotlib. |

## How the pieces fit

![Ridge regression with nearly collinear features · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python surface.py     # 3D surfaces + valley diagnostic
python stability.py   # bootstrap coefficient stability
```

Compare the fraction of grid points near the minimum before and after
regularization. The OLS coefficients can vary substantially across bootstrap
samples even when their sum stays stable.

Related reading: scikit-learn's
[Ridge regression](https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression)
docs cover the estimator used in practice; this repo re-derives the effect
from scratch with numpy so the geometry is explicit.
