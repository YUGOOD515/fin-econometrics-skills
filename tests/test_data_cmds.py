"""Small, independently calculated checks for Stata data transformations."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/fin-econometrics/scripts"))
from econkit.stata import Session, StataError
from econkit import stata_ext_data as data


def session(frame, setting=None):
    s = Session()
    s.df = pd.DataFrame(frame).copy()
    if setting:
        s.run_text(setting)
        assert not s.errors, s.errors
    return s


def run(s, command):
    s.run_text(command)
    assert not s.errors, s.errors
    assert s.df.index.equals(pd.RangeIndex(len(s.df)))
    return s.df


def test_collapse_mixed_statistics_wildcards_and_renaming():
    s = session({"g": [2, 1, 1, 2], "x_a": [8., 1., 3., 12.],
                 "z_a": [4., 2., 6., 8.], "v_shr": [1., 2., 3., 4.]})
    out = run(s, "collapse *_a (sum) total=v_shr (count) n=x_a "
                 "(sd) sd=x_a (semean) se=x_a (min) lo=x_a (max) hi=x_a, by(g)")
    assert list(out.columns) == ["g", "x_a", "z_a", "total", "n", "sd", "se", "lo", "hi"]
    np.testing.assert_allclose(out.iloc[0], [1, 2, 4, 5, 2, np.sqrt(2), 1, 1, 3])
    np.testing.assert_allclose(out.iloc[1], [2, 10, 6, 5, 2, np.sqrt(8), 2, 8, 12])
    assert out.n.dtype == np.dtype("int32")
    assert out.x_a.dtype == np.dtype("float64")


def test_collapse_percentiles_use_stata_inverse_edf():
    s = session({"x": [1., 2., 3., 4.]})
    out = run(s, "collapse (median) med=x (p1) low=x (p25) q1=x (p75) q3=x "
                 "(p99) high=x (iqr) spread=x")
    np.testing.assert_allclose(out.iloc[0], [2.5, 1, 1.5, 3.5, 4, 2])


def test_collapse_wildcard_share_variables_and_spaced_ranges():
    s = session({"x1": [1., 2.], "x2": [2., 4.], "a_shr": [3., 6.], "b_shr": [4., 8.]})
    out = run(s, "collapse (sum) x1 - x2 *_shr")
    np.testing.assert_allclose(out.iloc[0], [3, 6, 9, 12])


def test_collapse_rejects_string_sources_instead_of_coercing():
    s = session({"x": ["1", "2"]})
    with pytest.raises(StataError, match="numeric variable required"):
        data.dispatch(s, 1, "collapse", "x", "collapse x", None)


def test_collapse_first_last_missing_and_percent():
    s = session({"g": [1, 1, 1, 2], "x": [np.nan, 3., np.nan, 8.]})
    out = run(s, "collapse (first) a=x (last) b=x (firstnm) c=x (lastnm) d=x "
                 "(percent) pct=x, by(g)")
    assert np.isnan(out.a.iloc[0]) and np.isnan(out.b.iloc[0])
    np.testing.assert_allclose(out[["c", "d", "pct"]], [[3, 3, 50], [8, 8, 50]])


def test_collapse_no_by_clears_panel_internal_columns_and_float_flags():
    s = session({"id": [1, 1, 1], "t": [1, 2, 3], "x": [1., 2., 5.],
                 "__esample": [1, 0, 1]}, "xtset id t, delta(2)")
    s.df.attrs["ek_float"] = {"x"}
    out = run(s, "collapse x")
    assert list(out.columns) == ["x"] and len(out) == 1
    assert out.x.iloc[0] == 8 / 3  # double precision, no single-precision round trip
    assert s.panel is None and s.panel_delta == 1
    assert not out.attrs["ek_float"]


@pytest.mark.parametrize("cw, expected", [("", [2., 20.]), ("cw", [1., 10.])])
def test_collapse_casewise_vs_variablewise_missing(cw, expected):
    s = session({"x": [1., 3., np.nan], "y": [10., np.nan, 30.], "unused": [np.nan] * 3})
    np.testing.assert_allclose(run(s, f"collapse x y, {cw}").iloc[0], expected)


@pytest.mark.parametrize("kind, total, count, sd", [
    ("fw", 12., 4., 2.), ("aw", 6., 2., np.sqrt(6)),
    ("pw", 12., 4., None), ("iw", 12., 4., 2.)])
def test_collapse_weighted_mean_sum_rawsum_count_and_sd(kind, total, count, sd):
    s = session({"x": [2., 6., 100., np.nan], "w": [3., 1., 0., 8.]})
    sd_spec = "(sd) spread=x" if sd is not None else ""
    out = run(s, f"collapse (mean) avg=x (sum) total=x (rawsum) raw=x "
                 f"(count) n=x {sd_spec} [{kind}=w]")
    np.testing.assert_allclose(out.iloc[0, :4], [3., total, 8., count])
    if sd is not None:
        assert out.spread.iloc[0] == pytest.approx(sd)


def test_collapse_weight_normalization_is_per_variable_and_group():
    s = session({"g": [1, 1, 2, 2], "x": [2., np.nan, 3., 9.],
                 "y": [2., 4., 8., 12.], "w": [1., 3., 2., 2.]})
    out = run(s, "collapse (sum) x y [aw=w], by(g)")
    np.testing.assert_allclose(out[["x", "y"]], [[2, 7], [12, 20]])


def test_collapse_frequency_percentiles_without_materializing_copies():
    s = session({"x": [1., 10., 20.], "w": [2., 2., 4.]})
    out = run(s, "collapse (p25) q1=x (median) q2=x (p75) q3=x [fw=w]")
    np.testing.assert_allclose(out.iloc[0], [5.5, 15, 20])


@pytest.mark.parametrize("rest, message", [
    ("(sd) x [pw=w]", "not allowed"),
    ("(semean) x [iw=w]", "not allowed"),
    ("x [fw=w]", "integers"),
    ("x (sum) x", "more than once")])
def test_collapse_rejects_invalid_weight_or_duplicate_target(rest, message):
    s = session({"x": [1., 2.], "w": [1., 1.5]})
    before = s.df.copy(deep=True)
    with pytest.raises(StataError, match=message):
        data.dispatch(s, 1, "collapse", rest, "collapse " + rest, None)
    pd.testing.assert_frame_equal(s.df, before)


def test_collapse_if_in_missing_groups_and_sum_of_all_missing():
    s = session({"g": [0, 1, 1, np.nan, np.nan], "x": [99., 2., 4., np.nan, np.nan]})
    out = run(s, "collapse (mean) avg=x (sum) total=x (count) n=x if g>0 in 2/5, by(g)")
    np.testing.assert_allclose(out.iloc[0], [1, 3, 6, 2])
    assert np.isnan(out.g.iloc[1]) and np.isnan(out.avg.iloc[1])
    np.testing.assert_allclose(out.iloc[1][["total", "n"]], [0, 0])


def test_expand_nonpositive_missing_and_fractional_expressions():
    s = session({"id": range(6), "w": [0., -3., np.nan, 2.9, 1.9, 3.]})
    out = run(s, "expand = w, generate(copy)")
    assert out.id.tolist() == [0, 1, 2, 3, 4, 5, 3, 3, 4, 5, 5]
    assert out["copy"].tolist() == [0.] * 6 + [1.] * 5
    assert "copy" in out.attrs["ek_float"]


def test_expand_if_in_and_internal_columns_follow_the_original_row():
    s = session({"id": [1, 2, 3], "__esample": [1., 0., 1.]})
    out = run(s, "expand 2.7 if id>1 in 1/2, gen(dup)")
    assert out.id.tolist() == [1, 2, 3, 2, 2]
    assert out.__esample.tolist() == [1, 0, 1, 0, 0]
    assert out.dup.tolist() == [0, 0, 0, 1, 1]


def test_expand_generate_rejects_existing_variable():
    s = session({"x": [1.]})
    with pytest.raises(StataError, match="already defined"):
        data.dispatch(s, 1, "expand", "2, gen(x)", "expand", None)
    assert len(s.df) == 1


def test_ipolate_ties_average_observed_y_and_do_not_extrapolate():
    s = session({"x": [0., 1., 1., 1., 2., 3., 4., np.nan],
                 "y": [np.nan, 2., 4., np.nan, np.nan, 9., np.nan, 5.]})
    out = run(s, "ipolate y x, gen(interp)")
    np.testing.assert_allclose(out.interp, [np.nan, 3, 3, 3, 6, 9, np.nan, np.nan], equal_nan=True)
    assert "interp" in out.attrs["ek_float"]


def test_ipolate_epolate_if_in_and_float_storage():
    s = session({"x": [-1., 0., 1., 3., 4., 5.], "y": [np.nan, 0., np.nan, 1., np.nan, 99.]})
    out = run(s, "ipolate y x if x<5 in 1/5, gen(z) epolate")
    expected = np.array([-1 / 3, 0., 1 / 3, 1., 4 / 3, np.nan]).astype(np.float32).astype(float)
    np.testing.assert_equal(out.z.to_numpy(), expected)


@pytest.mark.parametrize("prefix", ["by", "bysort"])
def test_ipolate_by_groups_and_bysort_order(prefix):
    s = session({"g": [2, 2, 2, 1, 1, 1], "x": [1., 2., 3.] * 2,
                 "y": [10., np.nan, 30., 1., np.nan, 5.]})
    out = run(s, f"{prefix} g: ipolate y x, gen(z)")
    expected = [1, 3, 5, 10, 20, 30] if prefix == "bysort" else [10, 20, 30, 1, 3, 5]
    np.testing.assert_allclose(out.z, expected)
    assert out.g.tolist() == ([1, 1, 1, 2, 2, 2] if prefix == "bysort" else [2, 2, 2, 1, 1, 1])


def test_ipolate_single_known_point_and_no_known_points():
    s = session({"g": [1, 1, 1, 2], "x": [0., 1., 1., 1.], "y": [np.nan, 4., np.nan, np.nan]})
    out = run(s, "by g: ipolate y x, gen(z) epolate")
    np.testing.assert_allclose(out.z, [np.nan, 4., 4., np.nan], equal_nan=True)


def test_fillin_combinations_duplicates_strings_missing_and_sort():
    s = session({"a": [2., 1., 1.], "b": ["b", "a", "a"], "label": ["x", "y", "z"],
                 "v": [3., 4., 5.], "__esample": [1., 1., 0.]})
    out = run(s, "fillin a b")
    assert out[["a", "b"]].values.tolist() == [[1, "a"], [1, "a"], [1, "b"], [2, "a"], [2, "b"]]
    assert out._fillin.tolist() == [0, 0, 1, 1, 0]
    assert out.loc[out._fillin.eq(1), "label"].tolist() == ["", ""]
    assert out.loc[out._fillin.eq(1), "v"].isna().all()
    assert out.loc[out._fillin.eq(1), "__esample"].eq(0).all()


def test_fillin_existing_indicator_errors_without_mutation():
    s = session({"a": [1], "b": [2], "_fillin": [0.]})
    before = s.df.copy(deep=True)
    with pytest.raises(StataError, match="_fillin already defined"):
        data.dispatch(s, 1, "fillin", "a b", "fillin a b", None)
    pd.testing.assert_frame_equal(s.df, before)


@pytest.mark.parametrize("full, pairs", [
    ("", [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 4)]),
    (", full", [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 3), (2, 4)])])
def test_tsfill_unbalanced_panel_full_and_within_panel_ranges(full, pairs):
    s = session({"id": [1, 1, 2, 2], "t": [1, 3, 2, 4], "y": [1., 3., 2., 4.]}, "xtset id t")
    out = run(s, "tsfill" + full)
    assert list(out[["id", "t"]].itertuples(index=False, name=None)) == pairs
    assert out.y.notna().sum() == 4
    assert s.panel == ("id", "t")


def test_tsfill_delta_and_time_series_without_panel():
    s = session({"t": [0., 1., 1.5], "y": [1., 2., 3.]}, "tsset t, delta(.5)")
    out = run(s, "tsfill")
    np.testing.assert_allclose(out.t, [0, .5, 1, 1.5])
    assert np.isnan(out.y.iloc[1])


def test_tsfill_panel_delta_full_balancing():
    s = session({"id": [1, 1, 2, 2], "t": [1., 5., 3., 7.], "y": [10., 50., 30., 70.]},
                "xtset id t, delta(2)")
    out = run(s, "tsfill, full")
    np.testing.assert_allclose(out.t, [1, 3, 5, 7] * 2)
    assert out.y.notna().sum() == 4


def test_tsfill_requires_time_setting_and_rejects_duplicates():
    s = session({"id": [1, 1], "t": [1, 1]})
    with pytest.raises(StataError, match="tsset or xtset"):
        data.dispatch(s, 1, "tsfill", "", "tsfill", None)
    s.panel = ("id", "t")
    with pytest.raises(StataError, match="repeated time"):
        data.dispatch(s, 1, "tsfill", "", "tsfill", None)


def balance_rows(s):
    rows = {}
    for event in s.events:
        m = re.match(r"pstest (\S+) ([UM]): (.*)", event.get("msg", ""))
        if m:
            rows[(m[1], m[2])] = {key: float(value) if value != "." else np.nan
                                    for key, value in re.findall(r"(\S+)=([\S]+)", m[3])}
    return rows


def test_pstest_bias_reduction_and_t_pvalues_match_hand_calculation():
    # Raw means: 6 vs 3; raw sample variances: 8 vs 8. Matched control
    # mean is (1 + 3*5)/4 = 4, so bias falls by one third. Treated weights
    # must be reset to 1, as in the original pstest ado.
    s = session({"x": [4., 8., 1., 5.], "_treated": [1, 1, 0, 0], "_weight": [9., 1., 1., 3.]})
    before = s.df.copy(deep=True)
    old_estimate = {"sentinel": True}
    s.last = old_estimate
    run(s, "pstest x, both graph")
    pd.testing.assert_frame_equal(s.df, before)
    assert s.last is old_estimate and not s.estimates
    rows = balance_rows(s)
    assert rows[("x", "U")]["%bias"] == pytest.approx(300 / np.sqrt(8))
    assert rows[("x", "M")]["%bias"] == pytest.approx(200 / np.sqrt(8))
    assert rows[("x", "M")]["%reduct"] == pytest.approx(100 / 3)
    assert rows[("x", "U")]["p"] == pytest.approx(2 * stats.t.sf(3 / np.sqrt(8), 2))
    # Weighted residual SS = 8 + 12 = 20; df = 6 - 2 = 4.
    assert rows[("x", "M")]["p"] == pytest.approx(2 * stats.t.sf(2 / np.sqrt(5 * .75), 4))
    assert any("options ignored" in ev.get("msg", "") for ev in s.events)
    assert all(ev["kind"] == "info" for ev in s.events)


def test_pstest_treated_mweight_support_and_if_overrides():
    s = session({"x": [4., 8., 1., 5., 100.], "treat": [1, 1, 0, 0, 0],
                 "w": [5., 5., 1., 3., 100.], "ok": [1, 0, 1, 1, 1]})
    run(s, "pstest x if x<100, treated(treat) mweight(w) support(ok) both")
    row = balance_rows(s)[("x", "M")]
    assert row["treated_mean"] == 4 and row["control_mean"] == 4 and row["%bias"] == 0


def test_pstest_raw_needs_no_matching_weights_and_ignores_support():
    s = session({"x": [4., 8., 1., 5.], "t": [1, 1, 0, 0], "_support": [0, 0, 0, 0]})
    run(s, "pstest x, treated(t) raw")
    rows = balance_rows(s)
    assert list(rows) == [("x", "U")]
    assert rows[("x", "U")]["treated_mean"] == 6
    assert rows[("x", "U")]["control_mean"] == 3


def test_data_commands_log_without_storing_or_changing_last_estimate():
    s = session({"x": [1., 2.], "y": [3., 5.]})
    sentinel = {"coefs": {"x": {"coef": 2}}}
    s.last = sentinel
    for command in ["ipolate y x, gen(z)", "expand 2", "collapse x y z"]:
        run(s, command)
    assert s.last is sentinel and not s.estimates
    assert [ev["kind"] for ev in s.events] == ["data", "data", "data"]
