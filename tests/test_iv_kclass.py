"""k-class identities, Stata VCE conventions, option handling and golden parity."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "fin-econometrics" / "scripts"))

from econkit import hdfe, stata  # noqa: E402
from parity import compare, load_golden, run_ek  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7183)
    n = 360
    z = rng.normal(size=(n, 3))
    w = rng.normal(size=n)
    g = np.repeat(np.arange(30), n // 30)
    u = rng.normal(size=n) * (1 + .5 * z[:, 0] ** 2) + rng.normal(size=30)[g]
    x1 = z @ np.array([.4, .2, -.1]) + .7 * u + rng.normal(size=n)
    x2 = z @ np.array([.1, -.3, .2]) - .4 * u + rng.normal(size=n)
    y = .8 + .6 * x1 - .2 * x2 + .3 * w + u
    return pd.DataFrame(dict(y=y, x1=x1, x2=x2, w=w, z1=z[:, 0], z2=z[:, 1], z3=z[:, 2],
                             g=g, obs=np.arange(n)))


def fit(data, **kwargs):
    return hdfe.estimate(data, "y", ["w"], endog=["x1", "x2"], instruments=["z1", "z2", "z3"],
                         convention=kwargs.pop("convention", "ivreg2"), **kwargs)


def session(data, command):
    s = stata.Session()
    s.df = data.copy()
    s.run_text(command)
    assert not s.errors, s.errors
    assert len(s.estimates) == 1
    return s


def matrices(data):
    x = np.column_stack([data[["x1", "x2", "w"]], np.ones(len(data))])
    z = np.column_stack([data[["z1", "z2", "z3", "w"]], np.ones(len(data))])
    return data.y.to_numpy(), x, z


def test_k_zero_is_ols(data):
    result = fit(data, kclass=0, small=True)
    ols = hdfe.estimate(data, "y", ["x1", "x2", "w"], convention="reg")
    np.testing.assert_allclose(result["_b"], ols["_b"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(result["vcov"], ols["vcov"], rtol=1e-11, atol=1e-12)
    assert result["kappa"] == 0


@pytest.mark.parametrize("vce", ["iid", "robust", "cluster"])
def test_k_one_is_2sls(data, vce):
    kwargs = dict(vce=vce, cluster=["g"] if vce == "cluster" else None)
    kclass, iv = fit(data, kclass=1, **kwargs), fit(data, **kwargs)
    np.testing.assert_allclose(kclass["_b"], iv["_b"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(kclass["vcov"], iv["vcov"], rtol=1e-11, atol=1e-12)


def test_liml_minimum_eigenvalue(data):
    y, x, z = matrices(data)
    yy = np.column_stack([y, x[:, :2]])
    # Explicit annihilator matrices give an independent check of the eigenproblem.
    mz = np.eye(len(data)) - z @ np.linalg.pinv(z)
    mx = np.eye(len(data)) - x[:, 2:] @ np.linalg.pinv(x[:, 2:])
    eigenvalues = linalg.eigvals(yy.T @ mx @ yy, yy.T @ mz @ yy).real
    result = fit(data, estimator="liml")
    assert result["liml_lambda"] == pytest.approx(eigenvalues.min(), rel=1e-11)
    assert result["kappa"] == result["liml_lambda"]


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("alpha", [0, 1, 4])
def test_fuller_k_formula(data, small, alpha):
    y, x, z = matrices(data)
    result = fit(data, fuller=alpha, small=small)
    expected = result["liml_lambda"] - alpha / (len(data) - np.linalg.matrix_rank(z))
    assert result["kappa"] == pytest.approx(expected, abs=1e-13)
    mz = np.eye(len(data)) - z @ np.linalg.pinv(z)
    a = np.eye(len(data)) - expected * mz
    b = np.linalg.solve(x.T @ a @ x, x.T @ a @ y)
    resid = y - x @ b
    sigma2 = resid @ resid / (len(data) - x.shape[1] if small else len(data))
    np.testing.assert_allclose(result["_b"], b, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result["vcov"], sigma2 * np.linalg.inv(x.T @ a @ x), rtol=1e-10)


@pytest.mark.parametrize("kwargs", [{"estimator": "liml"}, {"fuller": 1}, {"kclass": .5}])
@pytest.mark.parametrize("cluster", [False, True])
def test_kclass_sandwich_uses_iv_fitted_scores(data, kwargs, cluster):
    result = fit(data, vce="cluster" if cluster else "robust", cluster=["g"] if cluster else None, **kwargs)
    y, x, z = matrices(data)
    # Form the meat in instrument space, rather than using the implementation's scores.
    p = np.linalg.lstsq(z, x, rcond=None)[0]
    residual = y - x @ result["_b"]
    scores = pd.DataFrame(z * residual[:, None])
    if cluster:
        scores = scores.groupby(data.g.to_numpy()).sum()
    omega = scores.to_numpy().T @ scores.to_numpy()
    bread = np.linalg.inv((1 - result["kappa"]) * x.T @ x + result["kappa"] * p.T @ z.T @ x)
    expected = bread @ p.T @ omega @ p @ bread
    np.testing.assert_allclose(result["vcov"], expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("cmd", ["ivreg2", "ivregress liml", "ivreghdfe"])
@pytest.mark.parametrize("option", ["unknown_option(7)", "cue", "partial(w)", "coviv", "bw(3)",
                                   "kernel(bartlett)", "wmatrix(robust)", "center", "igmm", "level(90)",
                                   "first", "vce(hac bartlett 3)"])
def test_unimplemented_options_are_logged(data, cmd, option):
    s = session(data, f"{cmd} y w (x1 x2 = z1 z2 z3), {option}")
    key = option.split("(")[0]
    assert any(e["kind"] == "warning" and key in e["msg"] for e in s.events), s.events


@pytest.mark.parametrize("cmd", ["ivreg2", "ivregress liml", "ivreghdfe"])
@pytest.mark.parametrize("option,kwargs", [("fuller(1)", {"fuller": 1}), ("kclass(0)", {"kclass": 0}),
                                         ("kclass(0.5)", {"kclass": .5}), ("kclass(1)", {"kclass": 1})])
def test_parser_passes_kclass_options(data, cmd, option, kwargs):
    s = session(data, f"{cmd} y w (x1 x2 = z1 z2 z3), {option} robust")
    expected = fit(data, vce="robust", **kwargs)
    assert not s.warnings, s.warnings
    assert s.last["kappa"] == pytest.approx(expected["kappa"])
    np.testing.assert_allclose(s.last["vcov"], expected["vcov"], rtol=1e-11)


@pytest.mark.parametrize("convention", ["ivreg2", "ivregress"])
@pytest.mark.parametrize("small", [False, True])
def test_one_observation_per_cluster(data, convention, small):
    kwargs = dict(estimator="liml", convention=convention, small=small)
    robust = fit(data, vce="robust", **kwargs)
    clustered = fit(data, vce="cluster", cluster=["obs"], **kwargs)
    # Stata ivregress uses N instead of N-1 in its cluster small adjustment.
    ratio = len(data) / (len(data) - 1) if small and convention == "ivregress" else 1
    np.testing.assert_allclose(clustered["vcov"], np.asarray(robust["vcov"]) * ratio, rtol=1e-11)


@pytest.mark.parametrize("convention", ["ivreg2", "ivregress"])
@pytest.mark.parametrize("estimator", ["liml", "2sls"])
@pytest.mark.parametrize("vce", ["iid", "robust", "cluster"])
def test_small_sample_ratio_and_inference(data, convention, estimator, vce):
    kwargs = dict(estimator=estimator, convention=convention, vce=vce, cluster=["g"] if vce == "cluster" else None)
    large, small = fit(data, small=False, **kwargs), fit(data, small=True, **kwargs)
    n, k, g = len(data), len(large["names"]), data.g.nunique()
    ratio, df = n / (n - k), n - k
    if vce == "cluster":
        ratio = (n if convention == "ivregress" else n - 1) / (n - k) * g / (g - 1)
        df = g - 1
    np.testing.assert_allclose(small["vcov"], np.asarray(large["vcov"]) * ratio, rtol=1e-11)
    c = small["coefs"]["x1"]
    assert c["p"] == pytest.approx(2 * stats.t.sf(abs(c["t"]), df))
    c = large["coefs"]["x1"]
    assert c["p"] == pytest.approx(2 * stats.norm.sf(abs(c["t"])))


def test_absorbed_ivreghdfe_liml(data):
    s = session(data, "ivreghdfe y w (x1 x2 = z1 z2 z3), absorb(g) liml cluster(g)")
    assert not s.warnings, s.warnings
    assert s.last["N"] == len(data)
    assert s.last["fe"] == ["g"]
    assert np.isfinite(s.last["vcov"]).all()
    # Absorbing group intercepts must give the same slopes as including the dummies.
    dummies = pd.get_dummies(data.g, prefix="fe", dtype=float)
    expanded = pd.concat([data, dummies], axis=1)
    explicit = hdfe.estimate(expanded, "y", ["w"] + list(dummies), endog=["x1", "x2"],
                             instruments=["z1", "z2", "z3"], constant=False, estimator="liml",
                             convention="ivreg2")
    for name in ["x1", "x2", "w"]:
        assert s.last["coefs"][name]["coef"] == pytest.approx(explicit["coefs"][name]["coef"], rel=1e-9)
    assert s.last["kappa"] == pytest.approx(explicit["kappa"], rel=1e-10)


@pytest.mark.parametrize("options", ["fuller(-1)", "kclass(nan)", "kclass", "fuller(1) kclass(.5)",
                                     "fuller(1) gmm2s", "liml gmm2s"])
def test_invalid_estimator_options_fail_clearly(data, options):
    s = stata.Session()
    s.df = data.copy()
    s.run_text(f"ivreg2 y w (x1 x2 = z1 z2 z3), {options}")
    assert s.errors
    assert not s.estimates


def test_iv_liml_golden_full_precision():
    s = stata.Session(base_dirs=[str(Path(__file__).parent / "data" / "iv")])
    s.run_file(str(Path(__file__).parent / "cases" / "iv_liml.do"))
    assert not s.errors, s.errors
    assert not s.warnings, s.warnings
    findings, uncovered = compare("iv_liml", load_golden("iv_liml"), s.estimates)
    assert not uncovered
    assert findings and all(f.level == "ok" and not f.conclusion for f in findings), findings


def test_iv_liml_exported_standard_errors(tmp_path):
    findings, _ = compare("iv_liml", load_golden("iv_liml"), run_ek("iv_liml", tmp_path / "ek"))
    ses = [f for f in findings if f.item.startswith("se[")]
    assert len(ses) == 36
    assert all(f.level == "ok" and f.rel <= 1e-5 for f in ses), ses
