"""Analytic ML derivatives, censoring conventions, and high-dimensional runtime."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/fin-econometrics/scripts"))
from econkit import mlx


@pytest.mark.parametrize("ll,ul", [(0., None), (None, 1.), (-.5, 1.)])
def test_tobit_analytic_hessian(ll, ul):
    rng = np.random.default_rng(420)
    X = np.c_[rng.normal(size=(700, 5)), np.ones(700)]
    y = X @ np.array([.4, -.2, .1, .3, -.5, .2]) + rng.normal(size=700)
    if ll is not None:
        y = np.maximum(y, ll)
    if ul is not None:
        y = np.minimum(y, ul)
    model = mlx._TobitLikelihood(y, X, ll, ul)
    # Check away from the optimum, including cross derivatives with log sigma.
    th = np.r_[rng.normal(scale=.3, size=X.shape[1]), .2]
    numeric = approx_derivative(model.score, th, method="3-point")
    analytic = model.hessian(th)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) < 1e-6
    np.testing.assert_allclose(model.score(th),
                               approx_derivative(model.loglike, th).ravel(), rtol=1e-6, atol=1e-7)
    precision = np.r_[th[:-1] * np.exp(-th[-1]), np.exp(-th[-1])]
    _, score, hessian = model.precision_eval(precision)
    np.testing.assert_allclose(score, approx_derivative(
        lambda p: model.precision_eval(p, deriv=False)[0], precision).ravel(), rtol=1e-6)
    numeric = approx_derivative(lambda p: model.precision_eval(p)[1], precision)
    assert np.linalg.norm(hessian - numeric) / np.linalg.norm(numeric) < 1e-6
    result = mlx.tobit(y, X, [f"x{i}" for i in range(X.shape[1])], ll, ul)
    fitted = np.r_[result["_b"], np.log(result["coefs"]["sigma"]["coef"])]
    assert np.linalg.norm(model.score(fitted)) < 1e-4
    assert result["N_lc"] == (int((y <= ll).sum()) if ll is not None else 0)
    assert result["N_rc"] == (int((y >= ul).sum()) if ul is not None else 0)


def test_tobit_high_dimensional_runtime():
    rng = np.random.default_rng(738)
    N, K = 20_000, 300
    X = np.c_[rng.normal(size=(N, K - 1)), np.ones(N)]
    b = rng.normal(scale=.05, size=K)
    y = np.maximum(0, X @ b + rng.normal(size=N))
    start = time.perf_counter()
    result = mlx.tobit(y, X, [f"x{i}" for i in range(K)], ll=0)
    elapsed = time.perf_counter() - start
    print(f"\nTobit N={N}, K={K}: {elapsed:.3f}s")
    assert elapsed < 30
    fitted = np.r_[result["_b"], np.log(result["coefs"]["sigma"]["coef"])]
    assert np.linalg.norm(mlx._TobitLikelihood(y, X, 0).score(fitted)) < 1e-3
    assert np.all(np.isfinite(result["vcov"]))


@pytest.mark.parametrize("vce", ["iid", "robust", "cluster"])
def test_uncensored_tobit_gaussian_covariance(vce):
    rng = np.random.default_rng(207)
    N = 600
    X = np.c_[rng.normal(size=(N, 3)), np.ones(N)]
    y = X @ np.array([.4, -.3, .1, 1.2]) + .8 * rng.normal(size=N)
    groups = np.repeat(np.arange(60), 10)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ b; sig = np.sqrt(residual @ residual / N)
    bread = np.zeros((5, 5))
    bread[:4, :4] = sig ** 2 * np.linalg.inv(X.T @ X)
    bread[-1, -1] = sig ** 2 / (2 * N)
    expected = bread.copy()
    if vce != "iid":
        scores = np.c_[X * (residual / sig ** 2)[:, None],
                       (residual ** 2 / sig ** 2 - 1) / sig]
        if vce == "cluster":
            scores = np.array([scores[groups == g].sum(0) for g in range(60)])
        count = len(scores)
        expected = bread @ (scores.T @ scores) @ bread * count / (count - 1)
    # Deliberately unequal units exercise scaling and the covariance delta method.
    units = np.array([1e5, 1e-4, 3., 1.])
    result = mlx.tobit(y, X * units, ["a", "b", "c", "_cons"], vce=vce, cl=groups)
    np.testing.assert_allclose(result["_b"] * units, b, rtol=1e-6)
    np.testing.assert_allclose(result["coefs"]["sigma"]["coef"], sig, rtol=1e-6)
    transform = np.diag(np.r_[units, 1.])
    np.testing.assert_allclose(transform @ np.array(result["vcov"]) @ transform, expected, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("distr", ["logit", "probit"])
def test_ordered_analytic_derivatives(distr):
    rng = np.random.default_rng(17)
    X = rng.normal(size=(400, 4))
    y = np.digitize(X[:, 0] + rng.normal(size=400), [-.6, .2, 1.1])
    model = mlx._OrderedLikelihood(y, X, distr)
    th = np.r_[np.array([.5, -.2, .1, .3]), -.7, np.log(.9), np.log(1.2)]
    ll, score, hessian = model.evaluate(th)
    numeric_score = approx_derivative(lambda p: model.evaluate(p)[0], th).ravel()
    np.testing.assert_allclose(score.sum(0), numeric_score, rtol=1e-6, atol=1e-7)
    numeric = approx_derivative(lambda p: model.evaluate(p)[1].sum(0), th)
    assert np.linalg.norm(hessian - numeric) / np.linalg.norm(numeric) < 1e-6
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    reference = OrderedModel(y, X, distr=distr).fit(method="bfgs", disp=0, gtol=1e-9)
    result = mlx.ordered(y, X, [f"x{i}" for i in range(4)], distr)
    np.testing.assert_allclose(result["_b"], reference.params[:4], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(result["vcov"])[:4, :4],
                               reference.cov_params()[:4, :4], rtol=1e-3, atol=1e-7)


def test_conditional_logit_subset_moments():
    from itertools import combinations
    rng = np.random.default_rng(13)
    data = []
    th = np.array([.4, -.2, .1])
    expected_ll = 0.; expected_score = np.zeros(3); expected_H = np.zeros((3, 3))
    for n, count in [(5, 2), (7, 6), (6, 1)]:
        X = rng.normal(size=(n, 3)); y = np.r_[np.ones(count), np.zeros(n - count)]
        data.append((y, X))
        sums = np.array([X[list(ix)].sum(0) for ix in combinations(range(n), count)])
        lp = sums @ th; logden = np.logaddexp.reduce(lp); weights = np.exp(lp - logden)
        mean = weights @ sums
        expected_ll += y @ X @ th - logden
        expected_score += y @ X - mean
        centered = sums - mean
        expected_H -= centered.T @ (centered * weights[:, None])
    ll, scores, H = mlx._conditional_eval(data, th, hessian=True)
    np.testing.assert_allclose(ll, expected_ll, atol=1e-12)
    np.testing.assert_allclose(scores.sum(0), expected_score, atol=1e-12)
    np.testing.assert_allclose(H, expected_H, atol=1e-12)
    numeric = approx_derivative(lambda p: mlx._conditional_eval(data, p)[1].sum(0), th)
    assert np.linalg.norm(H - numeric) / np.linalg.norm(numeric) < 1e-6


def test_conditional_logit_fit_and_stratum_robust_covariance():
    from statsmodels.discrete.conditional_models import ConditionalLogit
    from scipy.special import expit
    rng = np.random.default_rng(54)
    X = rng.normal(size=(300, 3)); groups = np.repeat(np.arange(60), 5)
    y = rng.binomial(1, expit(X @ np.array([.5, -.3, .2])))
    reference = ConditionalLogit(y, X, groups=groups)
    fitted = reference.fit(method="bfgs", disp=0, maxiter=1000)
    result = mlx.clogit(y, X, ["a", "b", "c"], groups)
    np.testing.assert_allclose(result["_b"], fitted.params, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(result["vcov"], fitted.cov_params(), rtol=1e-3, atol=1e-6)
    robust = mlx.clogit(y, X, ["a", "b", "c"], groups, "cluster")
    scores = np.array([reference.score_grp(g, robust["_b"]) for g in range(reference._n_groups)])
    bread = np.asarray(result["vcov"]); G = len(scores)
    expected = bread @ (scores.T @ scores) @ bread * G / (G - 1)
    np.testing.assert_allclose(robust["vcov"], expected, rtol=1e-6, atol=1e-10)


def test_logit_perfect_prediction_sample():
    # Two strata perfectly predict failure/success; the remaining two contain both outcomes.
    group = np.repeat(np.arange(4), 8)
    y = np.r_[np.zeros(8), np.ones(8), [0, 1] * 8]
    X = np.c_[group == 0, group == 1, group == 2].astype(float)
    keep = mlx._logit_sample(y, X)
    np.testing.assert_array_equal(keep, group >= 2)
    # A different reference category leads to the same retained sample.
    alternative = np.c_[group == 0, group == 1, group == 3].astype(float)
    np.testing.assert_array_equal(mlx._logit_sample(y, alternative), keep)
    # Without an intercept the zero level cannot be shifted to predict a class.
    np.testing.assert_array_equal(mlx._logit_sample(
        np.array([0., 0., 0., 1.]), np.array([[0.], [0.], [1.], [1.]]), constant=False),
        np.ones(4, bool))


def test_logit_average_margins_delta_method():
    rng = np.random.default_rng(31)
    X = np.c_[rng.normal(size=(800, 5)), np.ones(800)]
    params = rng.normal(scale=.4, size=6)
    A = rng.normal(size=(6, 6)); V = A @ A.T / 800
    from scipy.special import expit
    def effect(p):
        prob = expit(X @ p)
        return p * np.mean(prob * (1 - prob))
    jac = approx_derivative(effect, params)
    se = np.sqrt(np.diag(jac @ V @ jac.T))
    names = [f"x{i}" for i in range(5)] + ["_cons"]
    result = mlx._logit_margins(params, X, V, names)
    assert "_cons" not in result
    np.testing.assert_allclose([result[n]["dydx"] for n in names[:-1]], effect(params)[:-1], rtol=1e-10)
    np.testing.assert_allclose([result[n]["se"] for n in names[:-1]], se[:-1], rtol=1e-6)


@pytest.mark.parametrize("k,ties", [(1, False), (4, False), (1, True), (4, True)])
def test_nearest_indices_stable_ties(k, ties):
    distance = np.array([.3, .1, .2, .1, .4, .2, .1, np.inf])
    expected = (np.flatnonzero(distance <= np.sort(distance)[k - 1] + 1e-15)
                if ties else np.argsort(distance, kind="stable")[:k])
    np.testing.assert_array_equal(mlx._nearest_indices(distance, k, ties), expected)


def test_reghdfe_nested_and_pairwise_dof():
    import pandas as pd
    from econkit import hdfe

    rng = np.random.default_rng(381)
    unit = np.repeat(np.arange(8), 4)
    period = np.tile(np.arange(4), 8)
    # Four disconnected mobility groups between the two absorbed dimensions.
    other = 2 * (unit // 2) + period % 2
    data = pd.DataFrame({"unit": unit, "other": other, "x": rng.normal(size=32)})
    data["y"] = .7 * data["x"] + unit / 3 + other / 5 + rng.normal(size=32)
    result = hdfe.estimate(data, "y", ["x"], fe=[["unit"], ["other"]],
                           vce="cluster", cluster=[["unit"]], convention="reghdfe")
    # The nested unit FE contributes zero to the VCE DoF, but all eight levels
    # enter fit-statistic DoF. The remaining FE loses its common intercept.
    assert result["df_a"] == 7
    first, second = result["absorbed_dof"]
    assert (first["categories"], first["redundant"], first["coefs"]) == (8, 8, 0)
    assert first["nested_in_cluster"]
    assert (second["categories"], second["redundant"], second["coefs"]) == (8, 1, 7)
    fit_df = len(data) - 1 - (7 + 8)
    expected = 1 - (1 - result["r2"]) * (len(data) - 1) / fit_df
    np.testing.assert_allclose(result["adj_r2"], expected, rtol=1e-12)

    # Pairwise checking must also examine later FEs: the third duplicates the
    # first, so all its levels are redundant, rather than only one level.
    a = np.repeat(np.arange(3), 2); b = np.tile(np.arange(2), 3)
    rows, vce_df, fit_df = hdfe._reghdfe_dof([a, b, a], ["a", "b", "duplicate_a"])
    assert (vce_df, fit_df) == (4, 4)
    assert rows[2]["coefs"] == 0

    # Slope-only groups lose all-zero slopes; with an intercept, a nonzero
    # constant slope is redundant too.
    groups = np.repeat(np.arange(3), 2)
    x = np.array([0., 0., 2., 2., -1., 1.])
    rows, vce_df, fit_df = hdfe._reghdfe_dof(
        [], [], slopes=[(groups, x, False)], slope_names=["g#c.x"])
    assert (rows[0]["redundant"], vce_df, fit_df) == (1, 2, 2)
    rows, vce_df, fit_df = hdfe._reghdfe_dof(
        [], [], slopes=[(groups, x, True)], slope_names=["g##c.x"])
    assert (rows[1]["redundant"], vce_df, fit_df) == (2, 4, 4)


def test_reghdfe_omits_variable_absorbed_by_slopes():
    import pandas as pd
    from econkit import hdfe

    rng = np.random.default_rng(992)
    unit = np.repeat(np.arange(16), 8); period = np.tile(np.arange(8), 16)
    N = len(unit)
    absorbed = (10 + rng.normal(size=N)) * 1e4
    signal = rng.normal(size=N); tiny = rng.normal(size=N) * 1e-5
    y = (3 + .7 * signal + 2e4 * tiny + rng.normal(size=16)[unit]
         + rng.normal(size=8)[period] + absorbed * rng.normal(size=8)[period] * 1e-5
         + rng.normal(size=N) * .2)
    data = pd.DataFrame(dict(y=y, absorbed=absorbed, signal=signal, tiny=tiny,
                             unit=unit, period=period))
    result = hdfe.estimate(data, "y", ["absorbed", "signal", "tiny"],
                           fe=[["unit"], ["period"]], slopes=[(["period"], "absorbed", False)],
                           vce="cluster", cluster=[["unit"]], convention="reghdfe")
    assert "absorbed" in result["omitted_collinear"]
    assert "absorbed" not in result["coefs"]
    assert "tiny" in result["coefs"]  # a small unit alone is no reason for omission
    # Independent explicit-dummy least squares; normalize columns for accuracy.
    period_dummies = np.eye(8)[period]
    design = np.c_[signal, tiny, np.eye(16)[unit], period_dummies,
                   period_dummies * absorbed[:, None]]
    norms = np.linalg.norm(design, axis=0)
    b = np.linalg.lstsq(design / norms, y, rcond=None)[0] / norms
    np.testing.assert_allclose([result["coefs"][n]["coef"] for n in ["signal", "tiny"]],
                               b[:2], rtol=1e-9, atol=1e-9)
    expected_cons = y.mean() - np.array([signal.mean(), tiny.mean()]) @ b[:2]
    np.testing.assert_allclose(result["coefs"]["_cons"]["coef"], expected_cons, rtol=1e-9)
