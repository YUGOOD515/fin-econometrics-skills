"""Time-series syntax, sampling, likelihood, and independent numerical checks.

Missing-data references: [TS] arima, Methods and formulas / Missing data;
[TS] arch, Methods and formulas / Missing data and Priming values;
[TS] var, Methods and formulas (common OLS design with actual calendar lags).
"""

import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "fin-econometrics" / "scripts"))

from econkit import stata, stata_ext_ts as ts  # noqa: E402
from econkit.stata_ext import ExtError  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(219)
    n, burn = 400, 400
    x = rng.normal(size=n)
    noise = rng.normal(size=n + burn)
    u = np.zeros(n + burn)
    for t in range(1, len(u)):
        u[t] = 0.55 * u[t - 1] + noise[t] + 0.25 * noise[t - 1]
    values = np.zeros((n + burn, 2))
    for t in range(2, len(values)):
        values[t] = ([0.2, -0.1] + np.array([[0.4, 0.2], [0.1, 0.45]]) @ values[t - 1]
                     + np.array([[-0.1, 0.05], [0.03, 0.1]]) @ values[t - 2]
                     + rng.normal(size=2))
    eps = np.zeros(n + burn)
    h = np.ones(n + burn)
    for t in range(1, len(eps)):
        h[t] = 0.12 + 0.22 * eps[t - 1] ** 2 + 0.65 * h[t - 1]
        eps[t] = rng.normal() * np.sqrt(h[t])
    return pd.DataFrame({"t": np.arange(1, n + 1), "x": x,
                         "y": 0.2 + 0.6 * x + u[burn:],
                         "lvl": np.cumsum(rng.normal(size=n) + 0.04),
                         "y1": values[burn:, 0], "y2": values[burn:, 1],
                         "r": 0.1 + 0.25 * x + eps[burn:]})


def session(data, tsset=True):
    S = stata.Session()
    S.df = data.copy()
    if tsset:
        S.run_text("tsset t")
        assert not S.errors
    return S


def estimate(data, command):
    S = session(data)
    S.run_text(command)
    assert not S.errors, S.errors
    assert len(S.estimates) == 1
    return S.last


def coefficients(result):
    return np.array([result["coefs"][n]["coef"] for n in result["names"]])


@pytest.mark.parametrize("fn,rest", [(ts.c_arima, "y, ar(1)"),
                                    (ts.c_var, "y1 y2, lags(1)"),
                                    (ts.c_arch, "r, arch(1)")])
def test_requires_tsset(data, fn, rest):
    with pytest.raises(ExtError, match="tsset"):
        fn(session(data, tsset=False), rest)


def test_dispatch_converts_error(data):
    with pytest.raises(stata.StataError, match="tsset"):
        ts.dispatch(session(data, tsset=False), 1, "arch", "r, arch(1)", "arch r, arch(1)", None)


@pytest.mark.parametrize("command", ["arima y x if t > 50, ar(1) ma(1)",
                                      "var y1 y2 if t > 50, lags(1/2)",
                                      "arch r x if t > 50, arch(1) garch(1)"])
def test_if_sample_keeps_available_presample_lags(data, command):
    result = estimate(data, command)
    assert result["N"] == 350
    assert result["sample_start"] == 51
    assert result["sample_end"] == 400
    assert np.isfinite(result["ll"])


@pytest.mark.parametrize("command", ["arima y in 51/150, ar(1)",
                                      "var y1 y2 in 51/150, lags(1/2)",
                                      "arch r in 51/150, arch(1)"])
def test_in_sample(data, command):
    result = estimate(data, command)
    assert result["N"] == 100
    assert (result["sample_start"], result["sample_end"]) == (51, 150)


def test_var_numlist_forms_are_equivalent(data):
    slash = estimate(data, "var y1 y2, lags(1/2)")
    spaces = estimate(data, "var y1 y2, lags(1 2)")
    assert slash["names"] == spaces["names"]
    np.testing.assert_allclose(coefficients(slash), coefficients(spaces), rtol=0, atol=0)
    np.testing.assert_allclose(slash["vcov"], spaces["vcov"], rtol=0, atol=0)
    assert slash["ll"] == spaces["ll"]


def test_arima_names_and_sigma(data):
    result = estimate(data, "arima y x, ar(1/2) ma(1)")
    assert result["names"] == ["y:x", "y:_cons", "ARMA:L.ar", "ARMA:L2.ar", "ARMA:L.ma", "sigma:_cons"]
    assert result["coefs"]["sigma:_cons"]["coef"] > 0
    assert list(result["coefs"]) == result["names"]
    assert result["vce"] == "opg"


def test_arima_differencing_and_equation_names(data):
    option = estimate(data, "arima lvl, arima(1,1,0)")
    operator = estimate(data, "arima D.lvl, ar(1)")
    assert option["N"] == operator["N"] == len(data) - 1
    assert option["names"] == operator["names"] == ["lvl:_cons", "ARMA:L.ar", "sigma:_cons"]
    np.testing.assert_allclose(coefficients(option), coefficients(operator), atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(option["vcov"], operator["vcov"], atol=1e-8, rtol=1e-8)
    assert option["ll"] == pytest.approx(operator["ll"], abs=1e-8)


def test_arima_white_noise_exact_mle(data):
    result = estimate(data, "arima y, arima(0,0,0) vce(oim)")
    y = data.y.to_numpy()
    sigma, n = y.std(ddof=0), len(y)
    assert result["names"] == ["y:_cons", "sigma:_cons"]
    assert result["coefs"]["y:_cons"]["coef"] == pytest.approx(y.mean(), abs=1e-5)
    assert result["coefs"]["sigma:_cons"]["coef"] == pytest.approx(sigma, rel=1e-5)
    assert result["coefs"]["y:_cons"]["se"] == pytest.approx(sigma / np.sqrt(n), rel=1e-4)
    assert result["coefs"]["sigma:_cons"]["se"] == pytest.approx(sigma / np.sqrt(2 * n), rel=1e-4)
    assert result["ll"] == pytest.approx(-n * (math.log(2 * math.pi) + 2 * math.log(sigma) + 1) / 2,
                                           abs=1e-6)


def ar1_loglike(data, coefs):
    """Scalar Kalman filter independent of the production statespace model."""
    mean, phi, sigma = (coefs[n]["coef"] for n in ("y:_cons", "ARMA:L.ar", "sigma:_cons"))
    slope = coefs["y:x"]["coef"]
    state, variance, ll = 0.0, sigma ** 2 / (1 - phi ** 2), 0.0
    for row in data.itertuples():
        if math.isfinite(row.y) and math.isfinite(row.x):
            innovation = row.y - mean - slope * row.x - state
            ll -= (math.log(2 * math.pi * variance) + innovation ** 2 / variance) / 2
            state, variance = row.y - mean - slope * row.x, 0.0
        state, variance = phi * state, phi ** 2 * variance + sigma ** 2
    return ll


def test_arima_missing_and_calendar_gaps_use_kalman_prediction(data):
    damaged = data.copy()
    damaged.loc[damaged.t == 100, "y"] = np.nan
    damaged.loc[damaged.t == 150, "x"] = np.nan
    damaged = damaged.loc[damaged.t != 200]
    result = estimate(damaged, "arima y x, ar(1)")
    assert result["N"] == 397
    assert result["missing_periods"] == 3
    padded = damaged.set_index("t").reindex(range(1, 401))
    assert result["ll"] == pytest.approx(ar1_loglike(padded, result["coefs"]), abs=1e-6)


def test_var_missing_and_calendar_gaps_use_actual_lags(data):
    damaged = data.copy()
    damaged.loc[damaged.t == 100, "y1"] = np.nan
    damaged = damaged.loc[damaged.t != 200]
    result = estimate(damaged, "var y1 y2, lags(1/2)")
    assert result["N"] == 392  # 1/2, 100/102, and 200/202 are unavailable.
    padded = damaged.set_index("t").reindex(range(1, 401))
    design = pd.concat([padded[["y1", "y2"]].shift(k) for k in (1, 2)], axis=1)
    ok = np.isfinite(design).all(axis=1) & np.isfinite(padded[["y1", "y2"]]).all(axis=1)
    X = np.column_stack([design.loc[ok].to_numpy(), np.ones(ok.sum())])
    expected = np.linalg.lstsq(X, padded.loc[ok, ["y1", "y2"]], rcond=None)[0]
    # The independent design is lag-major; Stata stripes are variable-major.
    np.testing.assert_allclose(coefficients(result), expected[[0, 2, 1, 3, 4]].T.ravel(),
                               atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("exogenous", [False, True])
def test_var_matches_statsmodels_coefficients_and_ml_covariance(data, exogenous):
    from statsmodels.tsa.api import VAR

    command = "var y1 y2, lags(1/2)" + (" exog(x)" if exogenous else "")
    result = estimate(data, command)
    reference = VAR(data[["y1", "y2"]], exog=data[["x"]] if exogenous else None).fit(2)
    for eq in ("y1", "y2"):
        for name in ("L.y1", "L2.y1", "L.y2", "L2.y2", "_cons") + (("x",) if exogenous else ()):
            refname = "const" if name == "_cons" else name.replace("L.", "L1.")
            coef = result["coefs"][f"{eq}:{name}"]
            assert coef["coef"] == pytest.approx(reference.params.loc[refname, eq], abs=1e-12)
            # statsmodels reports df-adjusted OLS standard errors by default.
            ml_se = reference.bse.loc[refname, eq] * np.sqrt(reference.df_resid / reference.nobs)
            assert coef["se"] == pytest.approx(ml_se, rel=1e-10)
    assert result["N"] == reference.nobs == 398
    assert result["ll"] == pytest.approx(reference.llf, abs=1e-9)
    np.testing.assert_allclose(result["sigma"], reference.sigma_u_mle, atol=1e-12)


def test_arch_parameters_and_priming(data):
    result = estimate(data, "arch r x, arch(1) garch(1)")
    assert result["names"] == ["r:x", "r:_cons", "ARCH:L.arch", "ARCH:L.garch", "ARCH:_cons"]
    assert all(result["coefs"][name]["coef"] > 0 for name in
               ("ARCH:_cons", "ARCH:L.arch", "ARCH:L.garch"))
    residual = data.r - (result["coefs"]["r:x"]["coef"] * data.x + result["coefs"]["r:_cons"]["coef"])
    assert result["arch_priming"] == pytest.approx(np.mean(residual ** 2), rel=1e-12)
    assert result["persistence"] == pytest.approx(result["coefs"]["ARCH:L.arch"]["coef"]
                                                + result["coefs"]["ARCH:L.garch"]["coef"])


def arch_loglike(data, b, arch, garch):
    """Explicit recursion: missing dynamic components take arch0(xb), not zero."""
    eps = (data.r - b[0] * data.x - b[1]).to_numpy()
    good = np.isfinite(eps)
    prime = np.mean(eps[good] ** 2)
    eps2, h, ll = np.full(len(eps), prime), np.full(len(eps), prime), 0.0
    for t in range(len(eps)):
        if not good[t]:
            continue
        ht = b[-1]
        for a, lag in zip(b[2:2 + len(arch)], arch):
            ht += a * (eps2[t - lag] if t >= lag else prime)
        for beta, lag in zip(b[2 + len(arch):-1], garch):
            ht += beta * (h[t - lag] if t >= lag else prime)
        h[t], eps2[t] = ht, eps[t] ** 2
        ll -= (math.log(2 * math.pi * ht) + eps2[t] / ht) / 2
    return ll


@pytest.mark.parametrize("arch,garch", [([1], []), ([1], [1]), ([1, 3], [1, 2])])
def test_arch_missing_priming_recursion(arch, garch):
    # Hand-specified inputs, unrelated to any Stata golden.
    y = np.array([1.0, np.nan, 2.0, -1.0, 0.5, np.nan, 0.8])
    X = np.column_stack([np.linspace(-1, 1, len(y)), np.ones(len(y))])
    b = np.r_[0.2, 0.1, np.full(len(arch), 0.2 / len(arch)),
              np.full(len(garch), 0.6 / len(garch)) if garch else [], 0.3]
    table = pd.DataFrame({"r": y, "x": X[:, 0]})
    ll = ts._arch_llobs(b, y, X, np.isfinite(y), arch, garch)
    assert np.all(ll[~np.isfinite(y)] == 0)
    assert ll.sum() == pytest.approx(arch_loglike(table, b, arch, garch), abs=1e-12)


def test_arch_estimation_with_missing_covariate_and_time_gap(data):
    damaged = data.copy()
    damaged.loc[damaged.t == 100, "r"] = np.nan
    damaged.loc[damaged.t == 150, "x"] = np.nan
    damaged = damaged.loc[damaged.t != 200]
    result = estimate(damaged, "arch r x, arch(1) garch(1)")
    assert result["N"] == 397
    assert result["missing_periods"] == 3
    padded = damaged.set_index("t").reindex(range(1, 401))
    assert result["ll"] == pytest.approx(arch_loglike(padded, coefficients(result), [1], [1]), abs=1e-7)


def test_arch_scores_include_dynamic_priming_derivatives(data):
    y, X = data.r.to_numpy(), np.column_stack([data.x, np.ones(len(data))])
    b = np.array([0.2, 0.1, 0.2, 0.6, 0.15])
    args = (y, X, np.isfinite(y), [1], [1])
    scores = ts._arch_scores(b, *args)
    for j in range(len(b)):
        plus, minus = b.copy(), b.copy()
        plus[j] += 1e-5
        minus[j] -= 1e-5
        finite_difference = (ts._arch_llobs(plus, *args) - ts._arch_llobs(minus, *args)) / 2e-5
        np.testing.assert_allclose(scores[:, j], finite_difference, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("command", ["arima y x, ar(1) ma(1)", "arch r x, arch(1) garch(1)"])
def test_vce_changes_covariance_and_preserves_optimum(data, command):
    opg = estimate(data, command)
    robust = estimate(data, command + " vce(robust)")
    oim = estimate(data, command + " vce(oim)")
    np.testing.assert_allclose(coefficients(opg), coefficients(robust), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(coefficients(opg), coefficients(oim), atol=1e-6, rtol=1e-6)
    assert robust["ll"] == pytest.approx(opg["ll"], abs=1e-7)
    for result in (opg, robust, oim):
        assert np.all(np.linalg.eigvalsh(result["vcov"]) > 0)
    assert not np.allclose(opg["vcov"], robust["vcov"])


def test_repeated_times_have_clear_error(data):
    S = session(data)
    S.df.loc[1, "t"] = S.df.loc[0, "t"]
    with pytest.raises(ExtError, match="repeated time"):
        ts.c_arch(S, "r, arch(1)")


@pytest.mark.parametrize("rest", ["y1 y2, lags(0)", "y1 y2, lags(1.5)", "y1 y2, lags()"])
def test_invalid_lags_raise_clear_error(data, rest):
    with pytest.raises(ExtError, match="lags"):
        ts.c_var(session(data), rest)


def test_store_metadata_and_eststo(data):
    S = session(data)
    command = "eststo tsfit: var y1 y2, lags(1) exog(x)"
    S.run_text(command)
    assert not S.errors
    assert S.stored["tsfit"] is S.last is S.estimates[0]
    assert S.last["cmd"] == "var"
    assert S.last["id"] == 1
    assert S.last["line"] == 1
    assert S.last["extra_lines"]


@pytest.mark.parametrize("command", ["arima y x, ar(1) ma(1)", "arch r x, arch(1) garch(1)"])
def test_n400_estimation_under_five_seconds(data, command):
    # Exclude one-time imports; the budget concerns estimation on N=400.
    from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: F401

    S = session(data)
    started = perf_counter()
    name, rest = command.split(" ", 1)
    ts.dispatch(S, 1, name, rest, command, None)
    elapsed = perf_counter() - started
    assert S.last["N"] == 400
    assert elapsed < 5, f"{name} took {elapsed:.3f}s for N=400"
