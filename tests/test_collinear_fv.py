"""Stata factor expansion, omitted columns and uncentered fit statistics.

Synthetic data only. References: [U] 11.4.3, [R] regress (treatment of
the constant), [M-5] invsym and ivreg2's CheckDupsCollin/s_rmcoll2.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/fin-econometrics/scripts"))
from econkit import hdfe, stata  # noqa: E402


@pytest.fixture
def panel():
    rng = np.random.default_rng(1907)
    n_id, n_year = 24, 8
    n = n_id * n_year
    ids = np.repeat(np.arange(n_id), n_year)
    year = np.tile(np.arange(2000, 2000 + n_year), n_id)
    x, w = rng.normal(size=(2, n))
    z = .8 * w + rng.normal(size=n)
    g = rng.integers(0, 2, n)
    y = 3 + .7 * x + .4 * z + g + .3 * g * x + .1 * (year - 2000) + rng.normal(size=n)
    return pd.DataFrame(dict(id=ids, year=year, x=x, w=w, z=z, g=g, y=y))


def fit(frame, command):
    s = stata.Session()
    s.df = frame.copy()
    s.run_text("xtset id year\n" + command)
    assert not s.errors, s.errors
    assert len(s.estimates) == 1
    sample = s.df["__esample"].astype(bool) if "__esample" in s.df else None
    return s.last, sample


@pytest.mark.parametrize("restriction", ["if", "outcome", "control", "weight", "cluster"])
def test_factor_base_uses_complete_estimation_sample(panel, restriction):
    early = panel.year < 2002
    command = "reg y x i.year"
    if restriction == "if":
        command += " if year >= 2002"
    elif restriction in ("outcome", "control"):
        panel.loc[early, "y" if restriction == "outcome" else "x"] = np.nan
    elif restriction == "weight":
        panel["wt"] = np.where(early, 0., 2.)
        command += " [aw=wt]"
    else:
        panel["cl"] = panel.id.astype(float)
        panel.loc[early, "cl"] = np.nan
        command += ", cluster(cl)"
    result, sample = fit(panel, command)
    assert result["N"] == int((~early).sum())
    np.testing.assert_array_equal(sample, ~early)
    assert {n for n in result["coefs"] if n.endswith(".year")} == {
        f"{yr}.year" for yr in range(2003, 2008)
    }


def test_explicit_base_survives_sample_restriction(panel):
    result, _ = fit(panel, "reg y x ib2004.year if year >= 2002")
    assert "2002.year" in result["coefs"]
    assert "2004.year" not in result["coefs"]
    assert "2007.year" in result["coefs"]


def test_regress_drops_rare_dummy_and_preserves_constant():
    # The rare dummy is deliberately first: dropping the last input column
    # would discard the medium group instead. invsym protects the intercept
    # and chooses the remaining sweep order for numerical stability.
    group = np.repeat([1, 2, 3], [30, 12, 4])
    frame = pd.DataFrame({f"d{k}": (group == k).astype(float) for k in [3, 1, 2]})
    frame["y"] = 2 * group + np.linspace(-.1, .1, len(group))
    result = hdfe.estimate(frame, "y", ["d3", "d1", "d2"], convention="reg")
    assert result["omitted_collinear"] == ["d3"]
    coefs = result["coefs"]
    means = frame.y.groupby(group).mean()
    assert coefs["_cons"]["coef"] == pytest.approx(means[3])
    for k in [1, 2]:
        assert coefs[f"d{k}"]["coef"] == pytest.approx(means[k] - means[3])


def test_ordered_drop_collinear_remains_unchanged_for_dpd():
    x = np.arange(1., 15.)
    matrix = np.column_stack([x, 5 * x, np.ones(len(x)), np.zeros(len(x))])
    kept, names, dropped = hdfe._drop_collinear(matrix, ["x", "scaled", "cons", "zero"])
    assert names == ["x", "cons"]
    assert dropped == ["scaled", "zero"]
    np.testing.assert_array_equal(kept, matrix[:, [0, 2]])


def test_regress_centers_before_selecting_between_two_dummy_groups():
    rng = np.random.default_rng(5801)
    n = 800
    frame = pd.DataFrame({"y": rng.normal(size=n), "x": 200 + rng.normal(size=n),
                          "z": 50 + rng.normal(size=n)})
    for prefix, probs in [("a", [.5, .3, .15, .05]), ("b", [.1, .15, .25, .5])]:
        group = rng.choice(4, n, p=probs)
        for k in range(4):
            frame[f"{prefix}{k}"] = (group == k).astype(float)
    exog = list(frame.columns[1:])
    result = hdfe.estimate(frame, "y", exog, convention="reg")
    centered = frame - frame.mean()
    reference = hdfe.estimate(centered, "y", exog, convention="reg", constant=False)
    assert result["omitted_collinear"] == reference["omitted_collinear"]
    for name in reference["coefs"]:
        assert result["coefs"][name]["coef"] == pytest.approx(reference["coefs"][name]["coef"], abs=1e-9)
    matrix = np.column_stack([frame[exog], np.ones(n)])
    for order in ["C", "F"]:
        _, _, dropped = hdfe._regress_collinear(np.array(matrix, order=order), exog + ["_cons"], constant=True)
        assert dropped == result["omitted_collinear"]


def test_wildcard_design_preserves_dataset_column_order():
    s = stata.Session()
    s.df = pd.DataFrame({name: [0., 1., 0.] for name in ["d2", "other", "d10", "d1"]})
    assert s.expand_varlist(["d*"]) == ["d2", "d10", "d1"]
    design = pd.DataFrame(index=s.df.index)
    assert s.design(["d*"], design) == ["d2", "d10", "d1"]
    assert list(design.columns) == ["d2", "d10", "d1"]


@pytest.mark.parametrize("vce", ["iid", "robust", "cluster"])
@pytest.mark.parametrize("implicit_constant", [False, True])
def test_noconstant_r2_and_adjusted_r2(panel, vce, implicit_constant):
    exog = ["x", "z"]
    if implicit_constant:
        for k in [0, 1]:
            panel[f"d{k}"] = (panel.g == k).astype(float)
        exog += ["d0", "d1"]
    result = hdfe.estimate(panel, "y", exog, constant=False, convention="reg", vce=vce,
                           cluster=["id"] if vce == "cluster" else None)
    x = panel[exog].to_numpy()
    y = panel.y.to_numpy()
    resid = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    rss, tss = resid @ resid, y @ y
    n, rank = len(y), np.linalg.matrix_rank(x)
    assert result["r2"] == pytest.approx(1 - rss / tss, abs=1e-12)
    assert result["adj_r2"] == pytest.approx(1 - (rss / (n - rank)) / (tss / n), abs=1e-12)
    assert "_cons" not in result["coefs"]


@pytest.mark.parametrize("command", [
    "reg y c.x##i.g z",
    "ivreg2 y c.x##i.g (z = w)",
    "reghdfe y c.x##i.g z",
    "reghdfe y c.x##i.g z, absorb(year)",
    "reghdfe y c.x##i.g z, absorb(year id)",
    "xtreg y c.x##i.g z, fe",
    "xtreg y c.x##i.g z, re",
])
def test_categorical_continuous_interaction_name_shared_by_estimators(panel, command):
    result, _ = fit(panel, command)
    assert "1.g#c.x" in result["coefs"]
    assert "c.x#1.g" not in result["coefs"]
    reverse, _ = fit(panel, command.replace("c.x##i.g", "i.g##c.x"))
    for name, coef in result["coefs"].items():
        assert reverse["coefs"][name]["coef"] == pytest.approx(coef["coef"], abs=1e-10)


@pytest.mark.parametrize("lag", [1, 3, 4])
def test_ivreg2_factor_base_accounts_for_lagged_instruments(panel, lag):
    # Determine the sample independently, then compare the coefficients and
    # their covariance with explicitly generated indicators and matrix 2SLS.
    instrument = panel.groupby("id").w.shift(lag)
    sample = instrument.notna()
    result, used = fit(panel, f"ivreg2 y x i.year (z = L{lag}.w)")
    np.testing.assert_array_equal(used, sample)
    d = panel.loc[sample]
    base = int(d.year.min())
    years = sorted(d.year.unique())[1:]
    names = ["z", "x"] + [f"{yr}.year" for yr in years] + ["_cons"]
    assert set(result["coefs"]) == set(names)
    assert f"{base}.year" not in result["coefs"]
    indicators = np.column_stack([(d.year == yr).astype(float) for yr in years])
    controls = np.column_stack([d.x, indicators, np.ones(len(d))])
    x = np.column_stack([d.z, controls])
    z = np.column_stack([instrument[sample], controls])
    px = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    bread = np.linalg.inv(x.T @ px)
    b = bread @ px.T @ d.y.to_numpy()
    resid = d.y.to_numpy() - x @ b
    se = np.sqrt(np.diag(bread) * (resid @ resid / len(d)))
    np.testing.assert_allclose([result["coefs"][n]["coef"] for n in names], b, atol=1e-10)
    np.testing.assert_allclose([result["coefs"][n]["se"] for n in names], se, atol=1e-10)


def test_empty_interaction_still_marks_out_continuous_source(panel):
    panel["g"] = 0
    panel.loc[:5, "x"] = np.nan
    result, sample = fit(panel, "reg y c.x#i.g")
    assert result["N"] == len(panel) - 6
    np.testing.assert_array_equal(sample, panel.x.notna())


def test_empty_sample_with_explicit_last_base_reports_no_observations(panel):
    s = stata.Session()
    s.df = panel
    s.run_text("reg y x ib(last).year if year < 1900")
    assert len(s.errors) == 1
    assert "no observations" in s.errors[0]
