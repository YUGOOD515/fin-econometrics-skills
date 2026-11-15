"""Data transformations ([D] collapse/expand/ipolate/fillin, [TS] tsfill).

pstest follows psmatch2's balance table: its matched standardized differences
use the *unmatched* sample variances, and its tests are iweighted regressions.
These commands never replace the session's last estimation result.
"""

import re

import numpy as np
import pandas as pd
from scipy import stats

from .stata_ext import ExtError, _get, parse_opts_multi

COMMANDS = {"collapse", "expand", "ipolate", "fillin", "tsfill", "pstest"}
POST = set()


def dispatch(S, ln, c, rest, line, eststo_name):
    try:
        message = {"collapse": c_collapse, "expand": c_expand,
                   "ipolate": c_ipolate, "fillin": c_fillin,
                   "tsfill": c_tsfill, "pstest": c_pstest}[c](S, rest)
    except ExtError as ex:
        from .stata import StataError
        raise StataError(str(ex)) from ex
    if c == "pstest":
        for message_line in message:
            S.log(ln, line, "info", message_line)
    else:
        S.log(ln, line, "data", message)


def _parse(rest, allowed, qualifiers=True, weights=False):
    from .stata import split_command

    p = split_command(rest)
    opts = parse_opts_multi(p["optstr"])
    for key, _ in opts:
        if not any(full.startswith(key) and len(key) >= length for full, length in allowed.items()):
            raise ExtError(f"option {key} not allowed")
    if p["weight"] and not weights:
        raise ExtError("weights not allowed")
    if not qualifiers and (p["cond"] or p["inrange"]):
        raise ExtError("if/in not allowed")
    return p, opts


def _newvar(S, opts):
    name = _get(opts, "generate", 3)
    if name is None:
        return None
    if name is True or not re.fullmatch(r"[^\W\d]\w{0,31}", name):
        raise ExtError("generate() requires a valid new variable name")
    if name in S.need_df().columns:
        raise ExtError(f"variable {name} already defined")
    return name


def _numeric(series, name):
    if not pd.api.types.is_numeric_dtype(series):
        raise ExtError(f"numeric variable required: {name}")
    return series.astype(float)


def _generated(S, name, values):
    from .stata import _to_float32

    values = pd.Series(values, index=S.df.index, dtype=float)
    if S.default_type == "float":
        values = _to_float32(values)
        S.df.attrs["ek_float"] = set(S.df.attrs.get("ek_float", set())) | {name}
    S.df[name] = values


def _replace_df(S, df, floats=None):
    # Row-changing operations preserve storage metadata, but never share a
    # mutable float-variable set with a preserved/saved copy of the old frame.
    attrs = dict(S.df.attrs)
    attrs["ek_float"] = set(S.df.attrs.get("ek_float", set()) if floats is None else floats) & set(df.columns)
    df = df.reset_index(drop=True)
    df.attrs = attrs
    S.df = df


def _append_missing(df, keys):
    """Append key-only rows; Stata string missing is an empty string."""
    if keys.empty:
        return df.copy()
    extra = keys.copy()
    for col in df.columns:
        if col not in extra:
            extra[col] = (0.0 if col == "__esample" else
                          np.nan if pd.api.types.is_numeric_dtype(df[col]) else "")
    return pd.concat([df, extra[df.columns]], ignore_index=True)


def _percentile(x, w, percentile):
    """Stata's default inverse EDF, averaging adjacent values at exact cuts."""
    if not len(x):
        return np.nan
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    cumulative = np.cumsum(w)
    cut = cumulative[-1] * percentile / 100
    j = min(int(np.searchsorted(cumulative, cut, side="left")), len(x) - 1)
    if j < len(x) - 1 and abs(cumulative[j] - cut) <= 1e-12 * cumulative[-1]:
        return (x[j] + x[j + 1]) / 2
    return x[j]


def _collapse_specs(S, body):
    stat, specs = "mean", []
    # S.tokens also joins a spaced variable range (x1 - x5).
    tokens = S.tokens(re.sub(r"\s*=\s*", "=", body))
    for token in tokens:
        if token.startswith("("):
            stat = token[1:-1].strip().lower()
            if stat not in {"mean", "median", "sum", "rawsum", "count", "sd", "semean",
                            "min", "max", "iqr", "first", "last", "firstnm", "lastnm", "percent"}:
                if not re.fullmatch(r"p(?:[1-9]|[1-9][0-9])", stat):
                    raise ExtError(f"unsupported collapse statistic: {stat}")
            continue
        if "=" in token:
            target, source = token.split("=", 1)
            if not re.fullmatch(r"[^\W\d]\w{0,31}", target):
                raise ExtError(f"invalid target variable: {target}")
            specs.append((stat, target, source))
        else:
            # Use the interpreter's wildcard/range/abbreviation expansion.
            sources = [token] if re.match(r"^[LDFSldfs][0-9LDFSldfs]*\.", token) else S.expand_varlist([token])
            specs.extend((stat, source, source) for source in sources)
    if not specs:
        raise ExtError("collapse requires a variable list")
    targets = [target for _, target, _ in specs]
    if len(set(targets)) != len(targets):
        raise ExtError("collapse target variable specified more than once")
    return specs


def _collapse_stat(x, w, stat, weight_type):
    if stat == "first":
        return x[0] if len(x) else np.nan
    if stat == "last":
        return x[-1] if len(x) else np.nan
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    n, mass = len(x), w.sum()
    count = n if weight_type in (None, "aw") else mass
    if stat in ("count", "percent"):
        return count
    if stat in ("sum", "rawsum"):
        total = np.dot(w, x) if stat == "sum" else x.sum()
        return total * n / mass if stat == "sum" and weight_type == "aw" and mass else total
    if not n:
        return np.nan
    if stat in ("firstnm", "lastnm"):
        return x[0] if stat == "firstnm" else x[-1]
    if stat in ("min", "max"):
        return x.min() if stat == "min" else x.max()
    if stat == "median" or stat.startswith("p") or stat == "iqr":
        if stat == "iqr":
            return _percentile(x, w, 75) - _percentile(x, w, 25)
        return _percentile(x, w, 50 if stat == "median" else int(stat[1:]))
    mean = np.dot(w, x) / mass
    if stat == "mean":
        return mean
    if count <= 1:
        return np.nan
    ss = np.dot(w, (x - mean) ** 2)
    variance = ss * n / mass / (n - 1) if weight_type == "aw" else ss / (count - 1)
    sd = np.sqrt(max(variance, 0))
    return sd / np.sqrt(count) if stat == "semean" else sd


def c_collapse(S, rest):
    p, opts = _parse(rest, {"by": 2, "cw": 2, "fast": 4}, weights=True)
    df = S.need_df()
    specs = _collapse_specs(S, p["body"])
    by = _get(opts, "by")
    byvars = S.expand_varlist(str(by).split()) if by is not None and by is not True else []
    if by is True:
        raise ExtError("by() requires a variable list")
    if set(byvars) & {target for _, target, _ in specs}:
        raise ExtError("by() variables may not be collapse targets")
    E = pd.DataFrame(index=df.index)
    for _, _, source in specs:
        if source not in E:
            # term_columns coerces strings for regression design matrices;
            # collapse instead rejects string sources, as Stata does.
            _numeric(S.series(source), source)
            names = S.term_columns(source, E)
            if len(names) != 1:
                raise ExtError(f"one numeric source variable required: {source}")
            E[source] = _numeric(E[names[0]], source)
    mask = S.mask(p["cond"], p["inrange"])
    w, weight_type = pd.Series(1.0, index=df.index), None
    if p["weight"]:
        kind, expression = p["weight"]
        weight_type = "aw" if kind == "weight" else kind[:2]
        w = _numeric(S.eval(expression), expression)
        if (w[mask].dropna() < 0).any():
            raise ExtError("weights must be nonnegative")
        if weight_type == "fw" and (w[mask].dropna() % 1 != 0).any():
            raise ExtError("frequency weights must be integers")
        mask &= w.notna() & np.isfinite(w) & (w > 0)
        for stat, _, _ in specs:
            if (weight_type == "pw" and stat in ("sd", "semean")) or (weight_type == "iw" and stat == "semean"):
                raise ExtError(f"{kind} not allowed with statistic {stat}")
    if _get(opts, "cw") is not None:
        mask &= E.notna().all(axis=1)
    selected = df.loc[mask]
    if selected.empty:
        raise ExtError("no observations")
    grouped = (selected.groupby(byvars[0] if len(byvars) == 1 else byvars, sort=True, dropna=False, observed=True)
               if byvars else [((), selected)])
    rows = []
    for key, group in grouped:
        key = (key,) if len(byvars) == 1 else key
        row = dict(zip(byvars, key))
        for stat, target, source in specs:
            row[target] = _collapse_stat(E.loc[group.index, source].to_numpy(float),
                                         w.loc[group.index].to_numpy(float), stat, weight_type)
        rows.append(row)
    out = pd.DataFrame(rows, columns=byvars + [t for _, t, _ in specs])
    for stat, target, _ in specs:
        if stat == "percent":
            total = out[target].sum()
            out[target] = 100 * out[target] / total if total else np.nan
        # Statistical results use double; physical/frequency counts use long
        # when possible. Fractional i/pweight counts must retain their decimals.
        if stat == "count" and weight_type in (None, "aw", "fw") and out[target].max() <= 2147483620:
            out[target] = out[target].astype(np.int32)
        else:
            out[target] = out[target].astype(float)
    _replace_df(S, out, set(df.attrs.get("ek_float", set())) & set(byvars))
    S.panel, S.panel_delta = None, 1
    return f"collapse: {len(df)} -> {len(out)} observations; {len(specs)} statistics"


def c_expand(S, rest):
    p, opts = _parse(rest, {"generate": 3})
    groups = S.by_groups(getattr(S, "by_prefix", None))
    df = S.need_df()
    name = _newvar(S, opts)
    expression = p["body"].lstrip("=").strip()
    if not expression:
        raise ExtError("expand requires an expression")
    values = _numeric(S.eval(expression, groups=groups[0] if groups else None), expression)
    mask = S.mask(p["cond"], p["inrange"])
    # Stata rounds a noninteger count to the nearest integer, halves up (checked in StataNow 19: 1.6->2, 2.5->3).
    copies = np.ones(len(df), dtype=np.int64)
    selected = (mask & np.isfinite(values) & (values >= 1)).to_numpy()
    if (values.iloc[np.flatnonzero(selected)] >= np.iinfo(np.intp).max).any():
        raise ExtError("expand expression exceeds the maximum observation count")
    copies[selected] = np.floor(values.to_numpy()[selected] + 0.5).astype(np.int64)
    positions = np.repeat(np.arange(len(df)), copies - 1)
    out = pd.concat([df, df.iloc[positions]], ignore_index=True)
    _replace_df(S, out)
    if name:
        _generated(S, name, np.r_[np.zeros(len(df)), np.ones(len(positions))])
    return f"expand: {len(df)} -> {len(out)} observations ({len(positions)} copies added)"


def c_ipolate(S, rest):
    p, opts = _parse(rest, {"generate": 3, "epolate": 1})
    groups = S.by_groups(getattr(S, "by_prefix", None))
    df = S.need_df()
    name = _newvar(S, opts)
    if name is None:
        raise ExtError("ipolate requires generate(newvar)")
    names = S.expand_varlist(S.tokens(p["body"]))
    if len(names) != 2:
        raise ExtError("ipolate requires yvar xvar")
    y, x = (_numeric(df[v], v) for v in names)
    mask = S.mask(p["cond"], p["inrange"]) & np.isfinite(x)
    data = pd.DataFrame({"x": x, "y": y, "group": groups[0] if groups else 0}, index=df.index)
    result = pd.Series(np.nan, index=df.index)
    for _, group in data.loc[mask].groupby("group", sort=False, dropna=False):
        points = group.loc[np.isfinite(group.y)].groupby("x", sort=True).y.mean()
        if points.empty:
            continue
        xp, yp, targets = points.index.to_numpy(float), points.to_numpy(float), group.x.to_numpy(float)
        out = np.interp(targets, xp, yp, left=np.nan, right=np.nan)
        if _get(opts, "epolate", 1) is not None and len(xp) >= 2:
            left, right = targets < xp[0], targets > xp[-1]
            out[left] = yp[0] + (targets[left] - xp[0]) * (yp[1] - yp[0]) / (xp[1] - xp[0])
            out[right] = yp[-1] + (targets[right] - xp[-1]) * (yp[-1] - yp[-2]) / (xp[-1] - xp[-2])
        result.loc[group.index] = out
    _generated(S, name, result)
    return f"ipolate: generated {name}; {int(result.isna().sum())} missing values"


def c_fillin(S, rest):
    p, _ = _parse(rest, {}, qualifiers=False)
    df = S.need_df()
    if "_fillin" in df:
        raise ExtError("variable _fillin already defined")
    names = S.expand_varlist(S.tokens(p["body"]))
    if len(names) < 2:
        raise ExtError("fillin requires at least two variables")
    grid = pd.MultiIndex.from_product([pd.unique(df[v]) for v in names], names=names).to_frame(index=False)
    missing = grid.merge(df[names].drop_duplicates(), how="left", on=names, indicator=True)
    missing = missing.loc[missing["_merge"] == "left_only", names]
    out = _append_missing(df, missing)
    out["_fillin"] = np.r_[np.zeros(len(df)), np.ones(len(missing))]
    out = out.sort_values(names, kind="mergesort", na_position="last")
    _replace_df(S, out)
    _generated(S, "_fillin", S.df["_fillin"])
    return f"fillin: {len(missing)} observations added; generated _fillin"


def c_tsfill(S, rest):
    p, opts = _parse(rest, {"full": 4}, qualifiers=False)
    if p["body"]:
        raise ExtError("tsfill does not accept a variable list")
    df = S.need_df()
    if not S.panel or not S.panel[1]:
        raise ExtError("time variable not set: run tsset or xtset first")
    pid, time = S.panel
    names = [v for v in (pid, time) if v]
    full = _get(opts, "full") is not None
    if full and not pid:
        raise ExtError("full requires panel data")
    if df[names].isna().any().any():
        raise ExtError("panel/time variables may not contain missing values")
    if df.duplicated(names).any():
        raise ExtError("repeated time values within panel")
    delta = float(getattr(S, "panel_delta", 1))
    if not np.isfinite(delta) or delta <= 0:
        raise ExtError("delta must be positive")
    if df.empty:
        return "tsfill: 0 observations added"
    t = _numeric(df[time], time)
    lo, hi = t.min(), t.max()
    grids = []
    grouped = df.groupby(pid, sort=True, observed=True) if pid else [(None, df)]
    for key, group in grouped:
        start, end = (lo, hi) if full else (group[time].min(), group[time].max())
        steps = (end - start) / delta
        offsets = (group[time].to_numpy(float) - start) / delta
        if not np.allclose(offsets, np.rint(offsets), rtol=0, atol=1e-7):
            raise ExtError("time values are inconsistent with delta")
        slots = np.arange(int(round(steps)) + 1, dtype=np.int64)
        slots = slots[~np.isin(slots, np.rint(offsets).astype(np.int64))]
        grid = pd.DataFrame({time: start + delta * slots})
        if pid:
            grid[pid] = key
        grids.append(grid)
    missing = pd.concat(grids, ignore_index=True)
    out = _append_missing(df, missing).sort_values(names, kind="mergesort")
    _replace_df(S, out)
    return f"tsfill: {len(missing)} observations added (delta={delta:g}, full={full})"


def _balance_sample(y, treated, weights):
    ok = np.isfinite(y) & np.isfinite(weights) & (weights > 0) & treated.isin([0, 1])
    y, treated, weights = (s[ok].to_numpy(float) for s in (y, treated, weights))
    moments = []
    for value in (1, 0):
        yy, ww = y[treated == value], weights[treated == value]
        moments.append(float(np.dot(ww, yy) / ww.sum()) if len(yy) else np.nan)
    if not np.isfinite(moments).all():
        return *moments, np.nan
    mass1, mass0 = (weights[treated == value].sum() for value in (1, 0))
    df_r = weights.sum() - 2  # Stata regress [iw=]: N and df use sum(weights).
    if df_r <= 0:
        return *moments, np.nan
    fitted = np.where(treated == 1, moments[0], moments[1])
    variance = np.dot(weights, (y - fitted) ** 2) / df_r
    se = np.sqrt(variance * (1 / mass1 + 1 / mass0))
    difference = moments[0] - moments[1]
    p = (float(2 * stats.t.sf(abs(difference / se), df_r)) if se > 0 else
         0.0 if difference else np.nan)
    return *moments, p


def c_pstest(S, rest):
    from .stata import split_command

    p = split_command(rest)
    if p["weight"]:
        raise ExtError("use mweight() to specify matching weights")
    opts = parse_opts_multi(p["optstr"])
    raw, both = _get(opts, "raw") is not None, _get(opts, "both") is not None
    if raw and both:
        raise ExtError("choose between both and raw")
    df = S.need_df()
    tr = _get(opts, "treated", 1, "_treated")
    treated = _numeric(df[S.resolve_name(tr)], tr)
    mask = S.mask(p["cond"], p["inrange"])
    mw = _get(opts, "mweight", 2)
    if mw is None and not raw:
        mw = "_weight"
    weights = (_numeric(df[S.resolve_name(mw)], mw).copy() if mw else pd.Series(1.0, index=df.index))
    support_name = _get(opts, "support", 3)
    if support_name is None and not raw and "_support" in df:
        support_name = "_support"
    support = df[S.resolve_name(support_name)] if support_name else pd.Series(1.0, index=df.index)
    # psmatch2 replaces treated weights by common-support indicators (ATU
    # reverses the target group), even when mweight() is supplied.
    target = 0 if _get(opts, "atu") is not None else 1
    weights.loc[treated == target] = support[treated == target]
    if (weights[mask & support.eq(1)].dropna() < 0).any():
        raise ExtError("matching weights must be nonnegative")
    body = p["body"]
    if not body:
        last = S.last or {}
        if last.get("cmd") == "psmatch2":
            body = split_command(last["command"].split(None, 1)[1])["body"].split(None, 1)[-1]
        if not body:
            raise ExtError("pstest requires covariates")
    E = pd.DataFrame(index=df.index)
    names = S.design(S.tokens(body), E)
    messages = ["pstest: variable sample treated_mean control_mean %bias %reduct p"]
    for name in names:
        y = _numeric(E[name], name).where(mask)
        m1, m0, p0 = _balance_sample(y, treated, pd.Series(1.0, index=df.index))
        v1, v0 = (y[treated == value].var(ddof=1) for value in (1, 0))
        scale = np.sqrt((v1 + v0) / 2)
        bias0 = 100 * (m1 - m0) / scale if scale > 0 else np.nan
        if raw or both:
            messages.append(f"pstest {name} U: treated_mean={m1:.10g} control_mean={m0:.10g} "
                            f"%bias={bias0:.10g} %reduct=. p={p0:.10g}")
        if not raw:
            a1, a0, p1 = _balance_sample(y, treated, weights.where(support.eq(1)))
            bias1 = 100 * (a1 - a0) / scale if scale > 0 else np.nan
            reduction = 100 * (1 - abs(bias1 / bias0)) if bias0 and np.isfinite(bias0) else np.nan
            messages.append(f"pstest {name} M: treated_mean={a1:.10g} control_mean={a0:.10g} "
                            f"%bias={bias1:.10g} %reduct={reduction:.10g} p={p1:.10g}")
    graphical = {"graph", "hist", "scatter", "density", "box"}
    if any(any(full.startswith(key) and len(key) >= 2 for full in graphical) for key, _ in opts):
        messages.append("pstest: graph/plot options ignored; numerical balance diagnostics reported above")
    return messages
