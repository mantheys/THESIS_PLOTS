import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lib.profile import interval, project_map, significance_at

X = np.linspace(-3, 3, 25)
Y = np.linspace(-6, 6, 49)
RHO = 0.6


def correlated_map():
    """Delta-chi-square of two unit-width parameters with correlation RHO."""
    xx, yy = np.meshgrid(X, Y)
    return (xx**2 - 2 * RHO * xx * yy + yy**2) / (1 - RHO**2)


def test_profiled_interval_is_the_marginal_width():
    y, chi2, _ = project_map(X, Y, correlated_map())
    assert interval(y, chi2, 1) == pytest.approx((-1, 1), abs=1e-3)
    assert interval(y, chi2, 2) == pytest.approx((-2, 2), abs=1e-3)
    assert significance_at(y, chi2, 1.5) == pytest.approx(1.5, abs=1e-3)


def test_fixed_interval_is_the_conditional_width():
    y, chi2, _ = project_map(X, Y, correlated_map(), fixed_x=0.0)
    width = np.sqrt(1 - RHO**2)
    assert interval(y, chi2, 1) == pytest.approx((-width, width), abs=1e-3)


def test_open_interval_is_nan():
    y, chi2, _ = project_map(X, Y, correlated_map())
    assert np.isnan(interval(y, chi2, 10)).all()


def test_transposed_map_is_rejected():
    with pytest.raises(ValueError):
        project_map(X, Y, correlated_map().T)
