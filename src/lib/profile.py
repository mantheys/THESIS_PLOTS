"""One-dimensional projections of two-dimensional delta-chi-square maps.

A map is a grid z[i, j] over the kept parameter y[i] and the parameter x[j] that is
projected out. Two projections are used:

  * profiled: min over x of z at every y, the one-parameter test statistic of y
    when x is a free parameter of the fit;
  * fixed: z at one value of x, i.e. x taken as known without uncertainty.

Both follow a chi-square distribution with one degree of freedom, so the n sigma
interval is delta-chi-square < n^2. The grids are coarser than the minimum along x
(0.005 in sin^2 theta_12 against a valley of similar width when the signal
normalisation is fixed), so the map is interpolated with a cubic spline first.
"""

import numpy as np
from scipy.interpolate import RectBivariateSpline


def _spline(x, y, z):
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    if z.shape != (y.size, x.size):
        raise ValueError(f"Grid mismatch: expected {(y.size, x.size)}, got {z.shape}.")
    if not np.isfinite(z).all():
        raise ValueError("The delta-chi-square map has non-finite entries.")
    # Rescaled so that both axes are of order one for the spline.
    y_unit = np.abs(y).max()
    spline = RectBivariateSpline(y / y_unit, x, z)
    return lambda yy, xx: spline(np.atleast_1d(yy) / y_unit, np.atleast_1d(xx))


def project_map(x, y, z, fixed_x=None, points=1401, x_points=6001):
    """Return (y_fine, delta_chi2, x_at_minimum), delta_chi2 relative to its minimum."""
    evaluate = _spline(x, y, z)
    y_fine = np.unique(np.concatenate([np.linspace(np.min(y), np.max(y), points), y]))
    if fixed_x is not None:
        chi2 = evaluate(y_fine, fixed_x)[:, 0]
        x_min = np.full_like(y_fine, float(fixed_x))
    else:
        x_fine = np.linspace(np.min(x), np.max(x), x_points)
        surface = evaluate(y_fine, x_fine)
        index = surface.argmin(axis=1)
        chi2, x_min = surface[np.arange(y_fine.size), index], x_fine[index]
    return y_fine, chi2 - chi2.min(), x_min


def refine_map(x, y, z, factor):
    """(x, y, z) on a grid `factor` times finer, for contours of valleys as narrow as the grid spacing."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x = x[0] if x.ndim == 2 else x
    y = y[:, 0] if y.ndim == 2 else y
    evaluate = _spline(x, y, z)

    def finer(axis):
        steps = np.arange((axis.size - 1) * factor + 1) / factor
        return np.interp(steps, np.arange(axis.size), axis)

    x_fine, y_fine = finer(x), finer(y)
    return x_fine, y_fine, evaluate(y_fine, x_fine)


def significance_at(y_fine, delta_chi2, value):
    """sqrt(delta-chi-square) at `value`: the significance that excludes it (one parameter)."""
    return float(np.sqrt(max(np.interp(value, y_fine, delta_chi2), 0.0)))


def interval(y_fine, delta_chi2, n_sigma=1.0):
    """(low, high) edges of delta-chi-square < n_sigma^2 around the minimum; nan if not closed."""
    level = float(n_sigma) ** 2
    best = int(np.argmin(delta_chi2))

    def edge(indices):
        previous = best
        for i in indices:
            if delta_chi2[i] >= level:
                y0, y1, c0, c1 = y_fine[previous], y_fine[i], delta_chi2[previous], delta_chi2[i]
                return float(y0 + (level - c0) * (y1 - y0) / (c1 - c0))
            previous = i
        return float("nan")

    return edge(range(best - 1, -1, -1)), edge(range(best + 1, len(y_fine)))
