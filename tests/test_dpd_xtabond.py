"""Official dynamic-panel moment rules, using synthetic panels only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "fin-econometrics" / "scripts"))

from econkit import dpd, stata, stata_ext  # noqa: E402


def _panel(n=80, T=8):
    rng = np.random.default_rng(1397)
    effect = rng.normal(scale=.3, size=n)
    y = np.zeros((n, T + 40))
    x = rng.normal(size=y.shape)
    q = rng.normal(size=y.shape)
    for t in range(1, y.shape[1]):
        y[:, t] = .45 * y[:, t - 1] + .7 * x[:, t] + effect + rng.normal(size=n)
    return pd.DataFrame({"id": np.repeat(np.arange(n), T), "time": np.tile(np.arange(T), n),
                         "y": y[:, -T:].ravel(), "x": x[:, -T:].ravel(), "q": q[:, -T:].ravel()})


def _parse(command, data=None):
    s = stata.Session()
    s.df = _panel() if data is None else data.copy()
    s.run_text("xtset id time")
    cmd, rest = command.split(" ", 1)
    p = stata.split_command(rest)
    E = pd.DataFrame(index=s.df.index)
    R, mask = stata_ext._dpd_common(s, p, E)
    yn, names, specs, _ = stata_ext._abond_parse(s, p, E, stata_ext.parse_opts_multi(p["optstr"]), R,
                                               cmd == "xtdpdsys")
    y = R.arr(E[yn].values, mask)
    X = np.stack([R.arr(E[nm].values, mask) for nm in names], 2)
    return dpd.DPD(y, X, names, specs, system=cmd == "xtdpdsys", constant=False, h=2, official=True)


def _diff_columns(model, name):
    return [(s, info) for kind, s, j, info in (model.zcols[k] for k in model.zkeep)
            if kind == "gd" and s.names[j] == name]


def test_lagstruct_adds_regressors_and_counts_further_instrument_lags():
    m = _parse("xtabond y q, endogenous(x, lag(2,3))")
    assert m.names == ["L.y", "x", "L.x", "L2.x", "q"]
    cols = _diff_columns(m, "L2.x")
    assert len(cols) == 9  # times 4..7 have 1, 2, 3, 3 instruments
    assert {r + 1 - src + 2 for _, info in cols for r, src in info} == {4, 5, 6}
    Z = m.Z(np.arange(m.n))
    x = _panel().x.to_numpy().reshape(m.n, m.T)
    for k, descriptor in enumerate(m.zkeep):
        kind, s, _, info = m.zcols[descriptor]
        if kind == "gd" and s.names == ["L2.x"]:
            r, src = info[0]
            np.testing.assert_allclose(Z[:, r, k], x[:, src - 2])


def test_maxldep_is_a_count_starting_at_second_lag():
    limited = _parse("xtabond y q, maxldep(2)")
    unlimited = _parse("xtabond y q")
    cols = _diff_columns(limited, "L.y")
    assert len(cols) == 11
    assert {r + 2 - src for _, info in cols for r, src in info} == {2, 3}
    assert len(_diff_columns(unlimited, "L.y")) == 21


def test_lag_zero_dot_uses_all_available_endogenous_lags():
    m = _parse("xtabond y q, endogenous(x, lag(0,.))")
    cols = _diff_columns(m, "x")
    assert m.names == ["L.y", "x", "q"]
    assert len(cols) == 21
    assert {r + 1 - src for _, info in cols for r, src in info} == set(range(2, 8))


def test_lag_abbreviation_and_full_spelling_are_equivalent():
    a = _parse("xtabond y q, endogenous(x, lag(1,2))")
    b = _parse("xtabond y q, endogenous(x, lagstruct(1,2))")
    assert a.names == b.names
    np.testing.assert_array_equal(a.Z(np.arange(a.n)), b.Z(np.arange(b.n)))


def test_global_maxlags_overrides_group_specific_endogenous_limit():
    m = _parse("xtabond y q, maxlags(4) endogenous(x, lag(0,1))")
    cols = _diff_columns(m, "x")
    assert {r + 1 - src for _, info in cols for r, src in info} == {2, 3, 4}


def test_one_and_two_step_are_close_under_homoskedasticity():
    m = _parse("xtabond y x, maxldep(2)", _panel(n=2400))
    f = m.fit(twostep=True)
    np.testing.assert_allclose(f["b1"], [.45, .7], atol=.035, rtol=0)
    np.testing.assert_allclose(f["b2"], f["b1"], atol=.025, rtol=0)


def test_system_adds_lagged_difference_instruments_for_level_equations():
    diff = _parse("xtabond y q, maxldep(2) endogenous(x, lag(0,2))")
    system = _parse("xtdpdsys y q, maxldep(2) endogenous(x, lag(0,2))")
    assert system.L == diff.L + 12  # six time-specific level instruments each for y and x
    Z = system.Z(np.arange(system.n))
    assert np.any(Z[:, system.Rd:])
    for k, descriptor in enumerate(system.zkeep):
        kind, s, _, info = system.zcols[descriptor]
        if kind == "gl":
            t, src = info[0]
            assert t - src == (0 if s.names == ["L.y"] else 1)
            assert not np.any(Z[:, :system.Rd, k])
        elif kind == "iv":
            assert not np.any(Z[:, system.Rd:, k])  # exogenous q belongs to the difference equation


def test_system_one_step_weight_has_no_cross_equation_blocks():
    m = _parse("xtdpdsys y q, maxldep(2)")
    _, _, H = m.moments()
    diff = [k for k, label in enumerate(m.zlabels) if "(diff)" in label]
    level = [k for k, label in enumerate(m.zlabels) if "(level)" in label]
    np.testing.assert_array_equal(H[np.ix_(diff, level)], 0)


def test_xtdpdsys_command_uses_the_block_diagonal_one_step_weight():
    command = "xtdpdsys y q, maxldep(2) noconstant"
    m = _parse(command)
    expected = m.fit()
    s = stata.Session()
    s.df = _panel()
    s.run_text("xtset id time\n" + command)
    assert not s.errors, s.errors
    actual = s.last["coefs"]
    np.testing.assert_allclose([actual[nm]["coef"] for nm in m.names], expected["b1"], atol=1e-10)
    np.testing.assert_allclose([actual[nm]["se"] for nm in m.names], np.sqrt(np.diag(expected["V"])))


def test_symmetric_generalized_inverse_selects_original_moments():
    A = np.array([[1., 2., 0.], [2., 4., 0.], [0., 0., 3.]])
    inv = dpd._invsym(A)
    np.testing.assert_allclose(inv, np.diag([0, .25, 1 / 3]))
    np.testing.assert_allclose(A @ inv @ A, A)
    np.testing.assert_allclose(inv @ A @ inv, inv)
    assert not np.allclose(inv, np.linalg.pinv(A))


def test_nearly_collinear_moments_are_checked_in_the_weight_matrix():
    # This covariance has full mathematical rank but Stata omits its tiny
    # conditional pivot relative to the original diagonal.
    A = np.array([[1., 2.], [2., 4. + 1e-10]])
    inv = dpd._invsym(A)
    assert np.count_nonzero(np.diag(inv)) == 1
    assert inv[0, 0] == 0


def test_two_step_default_vce_and_explicit_windmeijer():
    m = _parse("xtabond y q, maxldep(2) endogenous(x, lag(0,2))", _panel(n=20))
    assert m.L > m.n  # exercise a singular two-step covariance
    conventional = m.fit(twostep=True)
    robust = m.fit(twostep=True, robust=True)
    np.testing.assert_array_equal(conventional["V"], conventional["M2"])
    np.testing.assert_array_equal(robust["V"], robust["Vc"])
    np.testing.assert_array_equal(conventional["b"], robust["b"])
    assert not np.allclose(conventional["V"], robust["V"])


def test_xtabond_constant_uses_levels_while_N_counts_differences():
    s = stata.Session()
    s.df = _panel()
    s.run_text("xtset id time\nxtabond y q, maxldep(2) endogenous(x, lag(0,2))")
    assert not s.errors, s.errors
    r = s.last
    assert r["N"] == 80 * 6
    # One-step _cons is the average structural level residual, including the
    # first observation lost only to differencing.
    f = s.df.copy()
    f["L.y"] = f.groupby("id").y.shift()
    f = f.dropna()
    resid = f.y - sum(f[nm] * v["coef"] for nm, v in r["coefs"].items() if nm != "_cons")
    assert r["coefs"]["_cons"]["coef"] == pytest.approx(resid.mean(), abs=1e-10)


def test_inst_variables_enter_undifferenced():
    m = _parse("xtabond y x, inst(q)")
    k = m.zlabels.index("iv q (diff)")
    q = _panel().q.to_numpy().reshape(m.n, m.T)
    np.testing.assert_allclose(m.Z(np.arange(m.n))[:, :m.Rd, k], np.where(m.vd, q[:, 1:], 0))
