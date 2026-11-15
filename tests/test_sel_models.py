"""Selection-model syntax, sample semantics, likelihood and inference contracts."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special
from scipy.optimize._numdiff import approx_derivative

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "fin-econometrics" / "scripts"))
from econkit import stata, stata_ext_sel as sel  # noqa: E402


@pytest.fixture
def data():
    rng = np.random.default_rng(87316)
    n = 2000
    x, z, v, e = rng.normal(size=(4, n))
    u = 0.45 * v + np.sqrt(1 - 0.45 ** 2) * e
    s = (0.15 + 0.6 * x + 0.9 * z + v > 0).astype(int)
    latent = 0.3 + 0.7 * x + u
    return pd.DataFrame({"y": np.where(s, latent, np.nan), "s": s.astype(float),
                         "hi": np.where(s, latent > 0.5, np.nan), "x": x, "z": z,
                         "group": np.arange(n) % 31})


def estimate(data, command):
    S = stata.Session()
    S.df = data.copy()
    S.run_text(command)
    assert not S.errors, S.errors
    assert len(S.estimates) == 1, S.events
    return S.last


@pytest.mark.parametrize("command,dep", [("heckman", "y"), ("heckprobit", "hi")])
def test_implicit_selection_indicator(data, command, dep):
    implicit = estimate(data, f"{command} {dep} x, select(x z)")
    explicit = estimate(data, f"{command} {dep} x, select(s = x z)")
    assert implicit["N"] == len(data)
    assert implicit["selection_dep"] == "select"
    assert "select:z" in implicit["coefs"]
    np.testing.assert_allclose([c["coef"] for c in implicit["coefs"].values()],
                               [c["coef"] for c in explicit["coefs"].values()], atol=1e-9)
    np.testing.assert_allclose(implicit["vcov"], explicit["vcov"], atol=1e-9)


def test_twostep_lambda_and_corrected_inference(data):
    r = estimate(data, "heckman y x, select(s = x z) twostep")
    lam = r["coefs"]["/mills:lambda"]
    assert lam["coef"] == pytest.approx(r["rho"] * r["sigma"])
    assert r["lambda"] == pytest.approx(lam["coef"])
    assert r["vce"] == "conventional"
    assert "ll" not in r
    assert r["selection_test"]["z"] == pytest.approx(lam["coef"] / lam["se"])
    assert r["selection_test"]["p"] == pytest.approx(lam["p"])
    assert any("sigma=" in line and "rho=" in line for line in r["extra_lines"])
    V = np.asarray(r["vcov"])
    np.testing.assert_allclose(V, V.T, atol=1e-12)
    assert np.linalg.eigvalsh(V).min() > 0


def test_missing_exclusion_warning(data):
    r = estimate(data, "heckman y x, select(s = x) twostep")
    assert any("识别只依赖函数形式" in line for line in r["extra_lines"])
    r = estimate(data, "heckman y x, select(s = x z) twostep")
    assert not any("识别只依赖函数形式" in line for line in r["extra_lines"])


def test_if_and_in_sample_count(data):
    r = estimate(data, "heckman y x if x > -0.4 in 101/1600, select(s = x z)")
    use = (data.index >= 100) & (data.index < 1600) & (data.x > -0.4)
    assert r["N"] == int(use.sum())
    assert r["N_selected"] == int(data.loc[use, "s"].sum())
    assert r["N_nonselected"] == r["N"] - r["N_selected"]


@pytest.mark.parametrize("command,dep,options", [
    ("heckman", "y", "vce(cluster group)"),
    ("heckman", "y", "twostep"),
    ("heckprobit", "hi", "vce(cluster group)"),
])
def test_readonly_sample_mask_is_not_modified(data, monkeypatch, command, dep, options):
    data["group"] = data.group.astype(float)
    data.loc[[120, 140], "group"] = np.nan
    data.loc[[125, 145], "z"] = np.nan
    S = stata.Session()
    S.df = data.copy()
    original = S.mask("x > -0.4", "101/1600")
    backing = original.to_numpy(copy=True)
    backing.setflags(write=False)
    shared = pd.Series(backing, index=data.index, copy=False)
    assert not shared.to_numpy().flags.writeable
    monkeypatch.setattr(S, "mask", lambda cond, inrange: shared)
    S.run_text(f"{command} {dep} x if x > -0.4 in 101/1600, select(s = x z) {options}")
    assert not S.errors, S.errors
    assert len(S.estimates) == 1
    valid = original & data.z.notna()
    if "cluster" in options:
        valid = valid & data.group.notna()
    assert S.last["N"] == int(valid.sum())
    pd.testing.assert_series_equal(shared, original)
    pd.testing.assert_frame_equal(S.df, data)


def test_selection_covariate_missing_in_either_group(data):
    missing = [data.index[data.s == flag][0] for flag in (0, 1)]
    data.loc[missing, "z"] = np.nan
    r = estimate(data, "heckman y x, select(s = x z)")
    clean = estimate(data.drop(index=missing), "heckman y x, select(s = x z)")
    assert r["N"] == len(data) - 2
    assert r["N_selected"] == int(data.s.sum()) - 1
    np.testing.assert_allclose(r["vcov"], clean["vcov"], atol=1e-9)


def test_outcome_missingness_only_matters_when_selected(data):
    a = data.index[data.s == 0][0]
    b = data.index[data.s == 1][0]
    # Selection covariates remain available when the outcome regressor is missing.
    data["outx"] = data.x
    data.loc[[a, b], "outx"] = np.nan
    r = estimate(data, "heckman y outx, select(s = x z)")
    assert r["N"] == len(data) - 1
    assert r["N_nonselected"] == int((data.s == 0).sum())


def test_cluster_count_includes_nonselected_observations(data):
    data.loc[data.s == 0, "group"] = 100
    r = estimate(data, "heckman y x, select(s = x z) vce(cluster group)")
    assert r["N_clust"] == data.group.nunique()
    assert r["n_clusters"] == [data.group.nunique()]
    assert r["cluster"] == ["group"]
    assert r["selection_test"]["type"] == "Wald"


@pytest.mark.parametrize("command,dep", [("heckman", "y"), ("heckprobit", "hi")])
def test_cluster_finite_sample_correction(data, command, dep):
    data["unique_group"] = np.arange(len(data))
    robust = estimate(data, f"{command} {dep} x, select(s = x z) vce(robust)")
    cluster = estimate(data, f"{command} {dep} x, select(s = x z) vce(cluster unique_group)")
    # With one observation per cluster, G/(G-1) equals robust ML's N/(N-1).
    np.testing.assert_allclose(cluster["vcov"], robust["vcov"], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("bad", [-1, 2, 0.5])
def test_nonbinary_selection_indicator_has_clear_error(data, bad):
    data.loc[0, "s"] = bad
    S = stata.Session()
    S.df = data
    with pytest.raises(stata.StataError, match="selection indicator.*0/1"):
        sel.dispatch(S, 1, "heckman", "y x, select(s = x z)", "heckman", None)
    assert not S.estimates


def test_option_abbreviations_and_stored_result(data):
    S = stata.Session()
    S.df = data
    S.run_text("eststo fitted: heckman y x, sel(s = x z) two")
    assert not S.errors, S.errors
    assert S.last["method"] == "twostep"
    assert S.stored["fitted"] is S.last


def test_unsupported_twostep_vce_reports_error(data):
    S = stata.Session()
    S.df = data
    with pytest.raises(stata.StataError, match="unsupported vce.*two-step"):
        sel.dispatch(S, 1, "heckman", "y x, sel(s = x z) two vce(robust)", "heckman", None)


@pytest.mark.parametrize("probit", [False, True])
def test_likelihood_scores_match_numerical_derivatives(data, probit):
    selected = data.s.to_numpy() == 1
    X = np.column_stack((data.loc[selected, "x"], np.ones(selected.sum())))
    Z = np.column_stack((data.x, data.z, np.ones(len(data))))
    if probit:
        evaluate = sel._heckprobit_evaluator(data.loc[selected, "hi"].to_numpy(), X, Z, selected)
        b = np.array([0.65, -0.2, 0.5, 0.8, 0.1, -0.4])
    else:
        evaluate = sel._heckman_evaluator(data.loc[selected, "y"].to_numpy(), X, Z, selected)
        b = np.array([0.65, 0.3, 0.5, 0.8, 0.1, 0.4, -0.1])
    numerical = approx_derivative(lambda p: evaluate(p)[0], b)
    np.testing.assert_allclose(evaluate(b)[1], numerical, rtol=3e-5, atol=2e-7)


@pytest.mark.parametrize("rho", [-0.85, 0, 0.85])
def test_bivariate_probabilities_against_conditional_integration(rho):
    a = np.array([-3.0, -0.5, 0.7, 2.0])
    b = np.array([-2.5, 1.0, -0.3, 1.8])
    expected = [integrate.quad(
        lambda u: np.exp(-u * u / 2) / np.sqrt(2 * np.pi)
        * special.ndtr((bb - rho * u) / np.sqrt(1 - rho ** 2)),
        -np.inf, aa, epsabs=1e-25, epsrel=1e-10)[0] for aa, bb in zip(a, b)]
    np.testing.assert_allclose(sel._bvn(a, b, rho), expected, rtol=2e-8, atol=1e-15)


@pytest.mark.parametrize("command,dep", [("heckman", "y"), ("heckprobit", "hi")])
def test_ml_runtime_and_result_contract(data, command, dep):
    started = time.perf_counter()
    r = estimate(data, f"{command} {dep} x, select(s = x z)")
    elapsed = time.perf_counter() - started
    assert elapsed < 5, f"{command}, N={len(data)} took {elapsed:.3f}s"
    assert r["N"] == len(data)
    assert r["converged"] and np.isfinite(r["ll"])
    assert r["vce"] == "oim"
    assert r["selection_test"]["type"] == "LR"
    assert r["names"] == list(r["coefs"])
    assert "/athrho" in r["names"]
    assert ("/lnsigma" in r["names"]) == (command == "heckman")
    assert np.linalg.eigvalsh(r["vcov"]).min() > 0


def test_time_series_operators_use_session_design(data):
    data["time"] = np.arange(1, len(data) + 1)
    S = stata.Session()
    S.df = data
    S.run_text("tsset time\nheckman y L.x, sel(s = x L2.z D.z) two")
    assert not S.errors, S.errors
    assert S.last["N"] == len(data) - 2
    assert "y:L.x" in S.last["coefs"]
    assert "s:L2.z" in S.last["coefs"]
    assert "s:D.z" in S.last["coefs"]
