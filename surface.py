"""Visualize how the L2 penalty removes the loss 'valley' caused by collinearity.

With two perfectly (or nearly) collinear features, the residual sum of
squares has a flat valley: infinitely many (theta1, theta2) pairs reach the
same minimum, so the least-squares solution is not unique. Adding an L2
penalty bends that valley into a bowl with a single global minimum — which
is exactly why the method is called *ridge* regression (in likelihood space
the valley is a ridge).

Usage:
    python surface.py
Produces rss_surfaces.png and prints a flatness diagnostic.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def make_data(n: int = 200, noise: float = 0.05, seed: int = 0):
    """Two collinear features: x2 is x1 plus a whisper of noise."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = x1 + rng.normal(0, noise, n)
    X = np.column_stack([x1, x2])
    y = 3.0 * x1 + rng.normal(0, 0.5, n)  # true signal lives on the shared direction
    return X, y


def loss_grid(X, y, lam: float, lim: float = 6.0, steps: int = 161):
    thetas = np.linspace(-lim, lim, steps)
    T1, T2 = np.meshgrid(thetas, thetas)
    # residuals for every grid point at once: (steps, steps, n)
    pred = T1[..., None] * X[:, 0] + T2[..., None] * X[:, 1]
    rss = ((y - pred) ** 2).sum(axis=-1)
    penalty = lam * (T1**2 + T2**2)
    return T1, T2, rss + penalty


def near_minimum_fraction(Z: np.ndarray, tol: float = 0.01) -> float:
    """Fraction of grid points within tol (relative) of the minimum.

    A flat valley shows up as many near-minimal points; a bowl as very few.
    """
    zmin = Z.min()
    return float((Z <= zmin * (1 + tol) + 1e-12).mean())


def main() -> None:
    X, y = make_data()
    corr = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
    print(f"feature correlation: {corr:.4f}")

    fig = plt.figure(figsize=(12, 5))
    for i, lam in enumerate([0.0, 10.0]):
        T1, T2, Z = loss_grid(X, y, lam)
        frac = near_minimum_fraction(Z)
        label = "RSS (no penalty)" if lam == 0 else f"RSS + {lam:g}·||θ||²"
        print(f"{label:<22} near-minimum grid fraction: {frac:.4%} "
              f"({'valley — many minimizers' if frac > 0.005 else 'bowl — unique minimum'})")

        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.plot_surface(T1, T2, Z, cmap="viridis", linewidth=0, antialiased=True)
        ax.set_xlabel("θ1")
        ax.set_ylabel("θ2")
        ax.set_zlabel("loss")
        ax.set_title(label)

    plt.tight_layout()
    plt.savefig("rss_surfaces.png", dpi=130)
    print("Saved rss_surfaces.png")


if __name__ == "__main__":
    main()
