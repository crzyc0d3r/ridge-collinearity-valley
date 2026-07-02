"""Bootstrap demonstration: OLS coefficients explode under collinearity, ridge stays put.

The non-unique valley isn't just a plotting curiosity. Refit ordinary least
squares on bootstrap resamples of collinear data and the individual
coefficients swing wildly (only their *sum* is pinned down). The ridge
solution barely moves.

Usage:
    python stability.py
"""

from __future__ import annotations

import numpy as np

from surface import make_data


def fit(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form (X'X + lam*I)^-1 X'y — lam=0 recovers OLS (via pinv)."""
    d = X.shape[1]
    if lam == 0.0:
        return np.linalg.pinv(X) @ y
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def bootstrap_coefs(X, y, lam: float, n_boot: int, rng) -> np.ndarray:
    n = len(y)
    coefs = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        # lam=0: solve the normal equations directly to expose instability.
        Xb, yb = X[idx], y[idx]
        if lam == 0.0:
            coefs[b] = np.linalg.lstsq(Xb, yb, rcond=None)[0]
        else:
            coefs[b] = fit(Xb, yb, lam)
    return coefs


def report(name: str, coefs: np.ndarray) -> None:
    means = coefs.mean(axis=0)
    stds = coefs.std(axis=0)
    print(f"{name:<18} θ1 = {means[0]:8.3f} ± {stds[0]:7.3f}   "
          f"θ2 = {means[1]:8.3f} ± {stds[1]:7.3f}   "
          f"θ1+θ2 = {(coefs.sum(axis=1)).mean():6.3f} ± {(coefs.sum(axis=1)).std():.3f}")


def main() -> None:
    rng = np.random.default_rng(1)
    X, y = make_data(n=200, noise=0.05, seed=0)

    ols = bootstrap_coefs(X, y, lam=0.0, n_boot=500, rng=rng)
    ridge = bootstrap_coefs(X, y, lam=10.0, n_boot=500, rng=rng)

    print("Bootstrap over 500 resamples (true signal: 3·x on the shared direction)\n")
    report("OLS", ols)
    report("ridge (λ=10)", ridge)

    ratio = ols.std(axis=0).max() / ridge.std(axis=0).max()
    print(f"\nWorst-case coefficient std is {ratio:.0f}x larger for OLS than for ridge.")
    print("Note how the OLS *sum* θ1+θ2 is stable even while each coefficient is not —")
    print("that's the valley: many splits of the same total fit equally well.")


if __name__ == "__main__":
    main()
