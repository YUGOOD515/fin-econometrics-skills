"""GLS edge cases and independent reference-regression checks."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pytest
from scipy import stats
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/fin-econometrics/scripts"))
from econkit.stata import Session, StataError
from econkit import stata_ext_gls as gls


@pytest.fixture
def panel():
    rng = np.random.default_rng(2407)
    m, t = 10, 25
    x = rng.normal(size=(m, t, 2))
    innovations = rng.normal(size=(m, t)) * np.linspace(0.5, 2, m)[:, None]
    innovations += 0.5 * rng.normal(size=t)
    e = innovations.copy()
    for j in range(1, t):
        e[:, j] += np.linspace(0.2, 0.7, m) * e[:, j - 1]
    return pd.DataFrame({"id": np.repeat(np.arange(m), t), "year": np.tile(np.arange(t), m),
                         "x1": x[:, :, 0].ravel(), "x2": x[:, :, 1].ravel(),
                         "y": (2 + x[:, :, 0] - 0.5 * x[:, :, 1] + e).ravel()})


@pytest.fixture
def series():
    rng = np.random.default_rng(1902)
    n = 400
    x = rng.normal(size=n) + rng.normal(size=n).cumsum() / 10
    e = rng.normal(size=n)
    for j in range(1, n):
        e[j] += 0.72 * e[j - 1]
    return pd.DataFrame({"t": np.arange(n), "x": x, "yp": 1 + 0.5 * x + e})


def _session(data, setting=None):
    session = Session()
    session.df = data.copy()
    if setting:
        session.run_text(setting)
        assert not session.errors
    return session


def _fit(session, command):
    count = len(session.estimates)
    session.run_text(command)
    assert not session.errors, session.errors
    assert len(session.estimates) == count + 1, session.events
    result = session.last
    assert any("rho" in line for line in result["extra_lines"])
    assert np.isfinite(result["vcov"]).all()
    return result


def _b(result):
    return np.array([result["coefs"][name]["coef"] for name in result["names"]])


@pytest.mark.parametrize("command", ["xtgls", "xtpcse", "prais"])
def test_requires_panel_or_time_declaration(panel, command):
    session = _session(panel)
    with pytest.raises(StataError, match="tsset" if command == "prais" else "xtset"):
        gls.dispatch(session, 1, command, "y x1 x2", f"{command} y x1 x2", None)
    assert not session.estimates


def test_correlated_panels_need_enough_periods(panel):
    session = _session(panel.loc[panel.year < 5], "xtset id year")
    with pytest.raises(StataError, match="T >=.*panels"):
        gls.dispatch(session, 1, "xtgls", "y x1 x2, panels(correlated)", "xtgls", None)


@pytest.mark.parametrize("command", ["xtgls y x1 x2", "xtgls y x1 x2, p(h)",
                                     "xtpcse y x1 x2", "xtpcse y x1 x2, het"])
def test_unbalanced_panels_keep_all_available_observations(panel, command):
    dropped = np.random.default_rng(77).choice(panel.index, size=13, replace=False)
    data = panel.drop(index=dropped).copy()
    data.loc[data.index[2], "x1"] = np.nan
    session = _session(data, "xtset id year")
    result = _fit(session, command)
    assert result["N"] == len(data) - 1
    assert result["n_groups"] == data.id.nunique()


def test_iid_gls_is_ols_with_ml_variance(panel):
    result = _fit(_session(panel, "xtset id year"), "xtgls y x1 x2")
    X = np.column_stack([panel.x1, panel.x2, np.ones(len(panel))])
    reference = sm.OLS(panel.y, X).fit()
    np.testing.assert_allclose(_b(result), reference.params, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["vcov"], reference.normalized_cov_params * (reference.ssr / len(panel)), rtol=1e-12)
    assert result["ll"] == pytest.approx(reference.llf)
    coefficient = result["coefs"]["x1"]
    assert coefficient["p"] == pytest.approx(2 * stats.norm.sf(abs(coefficient["t"])))


def test_twostep_and_iterated_rho_differ(series):
    session = _session(series, "tsset t")
    two = _fit(session, "prais yp x, twostep")
    iterated = _fit(session, "prais yp x")
    assert -1 < two["rho"] < 1
    assert -1 < iterated["rho"] < 1
    assert abs(two["rho"] - iterated["rho"]) > 1e-6
    assert two["iterations"] == 1
    assert iterated["iterations"] > 1 and iterated["converged"]


def test_corc_drops_first_observation(series):
    session = _session(series, "tsset t")
    pw = _fit(session, "prais yp x")
    co = _fit(session, "prais yp x, corc")
    assert co["N"] == pw["N"] - 1 == len(series) - 1
    assert co["df_r"] == co["N"] - 2


@pytest.mark.parametrize("command", ["xtgls", "xtpcse"])
def test_if_and_in_panel_subsample(panel, command):
    result = _fit(_session(panel, "xtset id year"), f"{command} y x1 x2 if year >= 5 in 1/200")
    sample = panel.iloc[:200].loc[lambda d: d.year >= 5]
    assert result["N"] == len(sample)
    reference = sm.OLS(sample.y, np.column_stack([sample.x1, sample.x2, np.ones(len(sample))])).fit()
    np.testing.assert_allclose(_b(result), reference.params, rtol=1e-12, atol=1e-12)


def test_prais_if_and_in_subsample(series):
    result = _fit(_session(series, "tsset t"), "prais yp x if t >= 50 in 21/350")
    assert result["N"] == len(series.iloc[20:350].loc[lambda d: d.t >= 50])


@pytest.mark.parametrize("full,short", [
    ("xtgls y x1 x2, panels(heteroskedastic) corr(ar1) igls rhotype(regress)",
     "xtgls y x1 x2, p(h) c(a) i rho(reg)"),
    ("xtpcse y x1 x2, hetonly correlation(psar1)", "xtpcse y x1 x2, het c(ps)"),
])
def test_panel_option_abbreviations(panel, full, short):
    session = _session(panel, "xtset id year")
    a, b = _fit(session, full), _fit(session, short)
    np.testing.assert_array_equal(_b(a), _b(b))
    np.testing.assert_array_equal(a["vcov"], b["vcov"])
    assert a["rho"] == b["rho"]


def test_prais_option_abbreviations(series):
    session = _session(series, "tsset t")
    a = _fit(session, "prais yp x, twostep vce(robust)")
    b = _fit(session, "prais yp x, two vce(r)")
    np.testing.assert_array_equal(_b(a), _b(b))
    np.testing.assert_array_equal(a["vcov"], b["vcov"])


@pytest.mark.parametrize("unbalanced,pairwise", [(False, False), (True, False), (True, True)])
def test_pcse_matches_beck_katz_covariance(panel, unbalanced, pairwise):
    data = panel.drop(index=[3, 41, 101, 151, 202]) if unbalanced else panel
    result = _fit(_session(data, "xtset id year"), "xtpcse y x1 x2" + (", pairwise" if pairwise else ""))
    X = np.column_stack([data.x1, data.x2, np.ones(len(data))])
    reference = sm.OLS(data.y, X).fit()
    residuals = data[["id", "year"]].assign(e=reference.resid.to_numpy()).pivot(index="year", columns="id", values="e")
    m = data.id.nunique()
    sigma = np.empty((m, m))
    for i in range(m):
        for j in range(m):
            common = residuals[[i, j]].dropna() if pairwise else residuals.dropna()
            sigma[i, j] = (common.iloc[:, 0] @ common.iloc[:, 1] / len(common)) if pairwise else (common[i] @ common[j] / len(common))
    meat = np.zeros((3, 3))
    for _, group in data.groupby("year"):
        design = np.column_stack([group.x1, group.x2, np.ones(len(group))])
        ids = group.id.to_numpy()
        meat += design.T @ sigma[np.ix_(ids, ids)] @ design
    bread = np.asarray(reference.normalized_cov_params)
    np.testing.assert_allclose(result["vcov"], bread @ meat @ bread, rtol=1e-11, atol=1e-13)
    assert result["r2"] == pytest.approx(reference.rsquared)
    assert result["rmse"] == pytest.approx(np.sqrt(reference.mse_resid))


@pytest.mark.parametrize("robust", [False, True])
def test_prais_transformed_regression_statistics(series, robust):
    result = _fit(_session(series, "tsset t"), "prais yp x" + (", vce(robust)" if robust else ""))
    rho = result["rho"]
    X = np.column_stack([series.x, np.ones(len(series))])
    y = series.yp.to_numpy()
    transformed = np.vstack([np.sqrt(1 - rho ** 2) * X[0], X[1:] - rho * X[:-1]])
    outcome = np.r_[np.sqrt(1 - rho ** 2) * y[0], y[1:] - rho * y[:-1]]
    reference = sm.OLS(outcome, transformed).fit()
    if robust:
        reference = reference.get_robustcov_results(cov_type="HC1", use_t=True)
    np.testing.assert_allclose(result["vcov"], reference.cov_params(), rtol=1e-11)
    np.testing.assert_allclose([v["p"] for v in result["coefs"].values()], reference.pvalues, rtol=1e-11)
    rss = reference.ssr
    r2 = 1 - rss / np.sum((outcome - outcome.mean()) ** 2)
    assert result["r2"] == pytest.approx(r2)
    assert result["adj_r2"] == pytest.approx(1 - (1 - r2) * (len(y) - 1) / (len(y) - 2))
    assert result["ll"] == pytest.approx(reference.llf)
    raw_residuals = sm.OLS(y, X).fit().resid
    assert result["dw_original"] == pytest.approx(sm.stats.durbin_watson(raw_residuals))
    assert result["dw_transformed"] == pytest.approx(sm.stats.durbin_watson(reference.resid))


def test_igls_keeps_initial_rho_and_updates_covariance(panel):
    session = _session(panel, "xtset id year")
    two = _fit(session, "xtgls y x1 x2, p(h) c(ar1)")
    iterated = _fit(session, "xtgls y x1 x2, p(h) c(ar1) igls")
    assert iterated["converged"] and iterated["iterations"] > 1
    assert iterated["rho"] == two["rho"]
    assert not np.allclose(_b(two), _b(iterated), rtol=1e-5)


@pytest.mark.parametrize("command", ["xtgls", "xtpcse"])
def test_time_series_operators_respect_panel_boundaries(panel, command):
    result = _fit(_session(panel, "xtset id year"), f"{command} D.y L.x1 L2.x2")
    assert result["N"] == len(panel) - 2 * panel.id.nunique()
    assert result["names"] == ["L.x1", "L2.x2", "_cons"]
    sample = pd.DataFrame({"y": panel.groupby("id").y.diff(),
                           "x1": panel.groupby("id").x1.shift(),
                           "x2": panel.groupby("id").x2.shift(2)}).dropna()
    expected = sm.OLS(sample.y, np.column_stack([sample.x1, sample.x2, np.ones(len(sample))])).fit()
    np.testing.assert_allclose(_b(result), expected.params, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("command", [
    "xtgls y x1 x2", "xtgls y x1 x2, p(h)", "xtgls y x1 x2, p(h) c(ar1)",
    "xtgls y x1 x2, p(c) c(psar1)", "xtgls y x1 x2, p(h) c(ar1) igls",
    "xtpcse y x1 x2", "xtpcse y x1 x2, c(ar1)", "xtpcse y x1 x2, het c(psar1)",
    "prais yp x", "prais yp x, corc", "prais yp x, vce(robust)",
])
def test_each_estimation_under_two_seconds(panel, series, command):
    session = _session(series, "tsset t") if command.startswith("prais") else _session(panel, "xtset id year")
    start = perf_counter()
    _fit(session, command)
    assert perf_counter() - start < 2.0
