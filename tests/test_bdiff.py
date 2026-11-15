"""bdiff algorithms checked independently of Stata's random number generator."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/fin-econometrics/scripts"))
from econkit.stata import Session, StataError
from econkit import stata_ext_bdiff as bdiff


@pytest.fixture(autouse=True)
def no_external_cap(monkeypatch):
    monkeypatch.delenv("EK_BDIFF_MAXREPS", raising=False)


def data(effect=0.3, n=240):
    rng = np.random.default_rng(20261115)
    g = np.repeat([0, 1], n // 2)
    x, z, e = rng.normal(size=(3, n))
    return pd.DataFrame({"g": g, "x": x, "z": z, "y": 1 + (2 + effect * g) * x - z + e,
                         "id": np.repeat(np.arange(n // 10), 10),
                         "year": np.tile(np.arange(10), n // 10),
                         "ind": np.repeat(np.arange(n // 10) % 3, 10)})


def session(df):
    S = Session()
    S.df = df.copy()
    return S


def fit(S, command):
    before = len(S.estimates)
    S.run_text(command)
    assert not S.errors, S.errors
    assert len(S.estimates) == before + 1, S.events
    return S.last


def run(df, model="reg y x z, vce(robust)", options="reps(19) seed(51)"):
    return fit(session(df), f"bdiff, group(g) model({model}) {options}")


@pytest.mark.parametrize("model", [
    "reg y x z, vce(robust)",
    "reghdfe y x z, absorb(id ind#year) vce(cluster id) keepsing",
    "reghdfe y x z, absorb(id ind#year) vce(cluster id)",
])
def test_groups_equal_direct_estimates(model):
    df = data()
    result = run(df, model, "reps(3) seed(7)")
    for g in (0, 1):
        direct = fit(session(df), bdiff._group_command(model, "g", g))
        for name, block in direct["coefs"].items():
            for key in ("coef", "se", "p", "t", "ci_low", "ci_high"):
                actual, expected = result["coefs"][f"b{g}:{name}"].get(key), block.get(key)
                if expected is None:
                    assert actual is None
                else:
                    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert result["N"] == len(df)
    assert result["dep"] == "y"
    assert result["coefs"]["diff:x"]["coef"] == (
        result["coefs"]["b0:x"]["coef"] - result["coefs"]["b1:x"]["coef"])


def test_wildcard_model_does_not_include_internal_marker():
    df = data().rename(columns={"x": "x_main", "z": "x_other"})
    result = run(df, "reg y x_*, vce(robust)", "reps(3) seed(7)")
    for g in (0, 1):
        direct = fit(session(df), f"reg y x_* if g=={g}, vce(robust)")
        for name, block in direct["coefs"].items():
            assert result["coefs"][f"b{g}:{name}"]["coef"] == block["coef"]
    assert all("bdiff_group" not in name for name in result["names"])


def test_weights_and_noconstant_are_preserved():
    df = data().assign(w=np.linspace(0.5, 2.0, 240))
    result = run(df, "reg y x z [aw=w], noconstant vce(robust)", "reps(3) seed(7)")
    assert not any("_cons" in name for name in result["names"])
    for g in (0, 1):
        direct = fit(session(df), f"reg y x z [aw=w] if g=={g}, noconstant vce(robust)")
        for name, block in direct["coefs"].items():
            assert result["coefs"][f"b{g}:{name}"] == block


@pytest.mark.parametrize("model", ["reg y c.x##c.z i.ind, vce(robust)",
                                  "reghdfe y x z, absorb(id ind#year) vce(cluster id)"])
def test_cached_design_matches_uncached_session(model, monkeypatch):
    cached = run(data(), model, "reps(9) seed(31) bs")
    original = bdiff._runner

    def uncached(S, command):
        worker = original(S, command)
        worker.cache_terms = False
        return worker

    monkeypatch.setattr(bdiff, "_runner", uncached)
    assert cached == run(data(), model, "reps(9) seed(31) bs")


@pytest.mark.parametrize("method", ["", "bsample", "bs"])
def test_large_true_difference(method):
    result = run(data(effect=12), options=f"reps(99) seed(7) first {method}")
    assert result["coefs"]["diff:x"]["coef"] < -10
    assert result["coefs"]["diff:x"]["p"] < 0.03
    assert result["method"] == ("bootstrap" if method else "permutation")
    assert result["coefs"]["diff:x"]["se"] is None


def test_equal_distributions_are_not_significant():
    half = data(n=120).iloc[:60].copy()
    df = pd.concat([half.assign(g=0), half.assign(g=1)], ignore_index=True)
    result = run(df, options="reps(199) seed(17) first")
    assert abs(result["coefs"]["diff:x"]["coef"]) < 1e-12
    assert 0.15 < result["coefs"]["diff:x"]["p"] <= 0.5


@pytest.mark.parametrize("method", ["", "bs"])
def test_seed_reproducibility_and_different_seeds(method):
    df = data(effect=0.15)
    a = run(df, options=f"reps(39) seed(15) {method}")
    b = run(df, options=f"reps(39) seed(15) {method}")
    c = run(df, options=f"reps(39) seed(16) {method}")
    assert a == b
    assert a["frequencies"] != c["frequencies"]


@pytest.mark.parametrize("groups", [[0], [0, 1, 2], [np.nan]])
def test_group_must_have_two_values(groups):
    df = data()
    df["g"] = np.resize(groups, len(df))
    with pytest.raises(StataError, match="exactly two"):
        bdiff.dispatch(session(df), 1, "bdiff", ", group(g) model(reg y x) reps(2)", "bdiff", None)


def test_model_if_and_in_qualifiers():
    df = data()
    model = "reg y x z if x>0 | z<0 in 5/220, vce(robust)"
    result = run(df, model, "reps(9) seed(9)")
    for g in (0, 1):
        direct = fit(session(df), f"reg y x z if (x>0 | z<0) & g=={g} in 5/220, vce(robust)")
        assert result["group_N"][g] == direct["N"]
        assert result["coefs"][f"b{g}:x"]["coef"] == direct["coefs"]["x"]["coef"]


def test_cap_is_reported_and_does_not_increase_reps(monkeypatch):
    monkeypatch.setenv("EK_BDIFF_MAXREPS", "7")
    capped = run(data(), options="reps(31) seed(9)")
    assert capped["reps_used"] == 7
    assert capped["reps_requested"] == 31
    assert "按 EK_BDIFF_MAXREPS 只做了 7 次，原文是 31 次" in capped["extra_lines"]
    assert run(data(), options="reps(3) seed(9)")["reps_used"] == 3


@pytest.mark.parametrize("prior", [False, True])
def test_no_session_side_effects(prior):
    S = session(data())
    S.df["__bdiff_group"] = np.arange(len(S.df))  # collision must be safe
    S.globals["controls"] = "x z"
    if prior:
        fit(S, "eststo baseline: reg y x z")
    before_df = S.df.copy(deep=True)
    before_estimates = list(S.estimates)
    before_stored = dict(S.stored)
    before_events = list(S.events)
    before_settings = (dict(S.globals), dict(S.locals), dict(S.scalars), S.panel)
    fit(S, "eststo difference: bdiff, group(g) model(reg y x z) reps(3) seed(8)")
    pd.testing.assert_frame_equal(S.df, before_df)
    assert S.estimates[:-1] == before_estimates
    assert S.stored["difference"] is S.last
    for name, value in before_stored.items():
        assert S.stored[name] is value
    assert set(S.stored) == set(before_stored) | {"difference"}
    assert S.events[:-1] == before_events
    assert (S.globals, S.locals, S.scalars, S.panel) == before_settings
    assert not S.warnings


def test_failure_restores_session():
    S = session(data())
    fit(S, "eststo baseline: reg y x")
    before = S.df.copy(deep=True)
    previous = S.last
    records = list(S.estimates)
    with pytest.raises(StataError, match="estimation failed"):
        bdiff.dispatch(S, 1, "bdiff", ", group(g) model(reg y nonexistent) reps(3)", "bdiff", None)
    pd.testing.assert_frame_equal(S.df, before)
    assert S.last is previous
    assert S.estimates == records
    assert not S.errors


def test_filter_allows_inner_regressions_and_vce_scan_does_not_leak():
    S = session(data())
    import re
    S.est_filter = re.compile("bdiff")
    S.vce_variants = ["robust"]
    result = fit(S, "bdiff, group(g) model(reg y x z) reps(3) seed(9)")
    assert result["cmd"] == "bdiff"
    assert S.est_filter.pattern == "bdiff"
    assert S.vce_variants == ["robust"]
    assert len(S.estimates) == 1


def test_first_detail_and_decimal_options():
    result = run(data(), options="reps(3) seed(1) first detail dec(4) gap nodots")
    assert result["names"] == ["b0:x", "b1:x", "diff:x"]
    assert any("Group 0: N=" in s for s in result["extra_lines"])
    row = next(s for s in result["extra_lines"] if s.startswith("| x |"))
    assert len(row.split("|")[4].strip().split(".")[1]) == 4


@pytest.mark.parametrize("levels", [[2, 5], ["low", "high"]])
def test_nonbinary_labels_and_missing_groups(levels):
    df = data()
    df["g"] = np.where(df.g == 0, levels[0], levels[1])
    df.loc[0, "g"] = None
    result = run(df, options="reps(3) seed(1)")
    assert result["group_values"] == sorted(levels)
    assert result["N"] == len(df) - 1


@pytest.mark.parametrize("bootstrap", [False, True])
def test_tail_definition_and_pooled_sampling_by_manual_replay(bootstrap):
    # An intercept-only regression is the mean. Replay the generator using
    # numpy means, independently of Session and the implementation's helpers.
    df = pd.DataFrame({"g": [0] * 4 + [1] * 4, "y": [0., 1, 2, 4, 3, 5, 6, 8]})
    reps, seed = 47, 123
    rng = np.random.default_rng(seed)
    delta = df.y[:4].mean() - df.y[4:].mean()
    differences = []
    for _ in range(reps):
        y = df.y.to_numpy()
        if bootstrap:
            y = y[rng.integers(len(y), size=len(y))]
        order = rng.permutation(len(y))
        first = np.zeros(len(y), dtype=bool)
        first[order[:4]] = True
        differences.append(y[first].mean() - y[~first].mean())
    count = sum(d >= delta for d in differences)
    result = run(df, "reg y", f"reps({reps}) seed({seed}) " + ("bs" if bootstrap else ""))
    assert result["frequencies"] == [count]
    assert result["coefs"]["diff:_cons"]["p"] == min(count / reps, 1 - count / reps)
    # Check the finite permutation population as another independent oracle.
    exact = [df.y.iloc[list(ix)].mean() - df.y.drop(index=list(ix)).mean()
             for ix in itertools.combinations(range(len(df)), 4)]
    exact_q = sum(d >= delta for d in exact) / len(exact)
    assert abs(result["coefs"]["diff:_cons"]["p"] - min(exact_q, 1 - exact_q)) < 0.2


def test_pool_keeps_model_missing_rows_and_second_group_uses_esample():
    df = pd.DataFrame({"g": [0] * 5 + [1] * 5,
                       "y": [0., 1, np.nan, 2, 4, 3, 5, 6, 8, 9]})
    rng = np.random.default_rng(20)
    delta = df.y[:5].mean() - df.y[5:].mean()
    count = 0
    for _ in range(29):
        first = np.zeros(len(df), dtype=bool)
        first[rng.permutation(len(df))[:4]] = True  # observed group 0 e(N)=4
        sample = first & df.y.notna().to_numpy()
        d = df.y[sample].mean() - df.y[~sample].mean()
        count += d >= delta
    result = run(df, "reg y", "reps(29) seed(20)")
    assert result["group_N"] == [4, 5]
    assert result["frequencies"] == [count]


def test_surtest_uses_disjoint_score_sandwich():
    df = data()
    result = run(df, "reg y x z", "surtest first")
    variances = []
    for g in (0, 1):
        d = df.loc[df.g == g]
        X = np.column_stack([d.x, d.z, np.ones(len(d))])
        b = np.linalg.lstsq(X, d.y, rcond=None)[0]
        u = d.y - X @ b
        bread = np.linalg.inv(X.T @ X)
        V = bread @ (X.T @ np.diag(u * u) @ X) @ bread * len(df) / (len(df) - 1)
        variances.append(V[0, 0])
    c = result["coefs"]["diff:x"]
    assert c["se"] == pytest.approx(np.sqrt(sum(variances)), rel=1e-12)
    assert c["p"] == pytest.approx(stats.chi2.sf(c["coef"] ** 2 / sum(variances), 1))
    assert result["reps_used"] == 0


@pytest.mark.parametrize("option", ["reps(0)", "reps(1.5)", "seed(-1)", "dec(19)", "odd", "bs surtest"])
def test_invalid_options_fail_clearly(option):
    with pytest.raises(StataError, match="bdiff"):
        bdiff.dispatch(session(data()), 1, "bdiff", f", group(g) model(reg y x) {option}", "bdiff", None)


@pytest.mark.parametrize("method", ["", "bs"])
def test_xtreg_panel_draws_preserve_original_state(method):
    S = session(data(effect=8))
    S.run_text("xtset id year")
    before = S.df.copy()
    result = fit(S, f"bdiff, group(g) model(xtreg y x z, fe) reps(3) seed(5) first {method}")
    assert result["coefs"]["diff:x"]["coef"] < -6
    pd.testing.assert_frame_equal(S.df, before)
    assert S.panel == ("id", "year")

