"""Panel FGLS, Beck--Katz PCSEs, and Prais--Winsten regression.

The algorithms follow [XT] xtgls, [XT] xtpcse, and [TS] prais:
https://www.stata.com/manuals/xtxtgls.pdf
https://www.stata.com/manuals/xtxtpcse.pdf
https://www.stata.com/manuals/tsprais.pdf

In particular, panel AR coefficients come from the initial pooled OLS residuals;
common rho is a panel-size-weighted average, not a pooled residual regression.
xtgls holds rho fixed during IGLS. prais instead reestimates rho at each step.
All covariance calculations use panel/time blocks rather than an N by N matrix.
"""

import numpy as np
import pandas as pd

from .stata_ext import ExtError, _coef_block, _store, parse_opts_multi

COMMANDS = {"xtgls", "xtpcse", "prais"}
POST = set()


def dispatch(S, ln, c, rest, line, eststo_name):
    try:
        res = _estimate(S, c, rest)
    except ExtError as ex:
        from .stata import StataError
        raise StataError(str(ex)) from ex
    except np.linalg.LinAlgError as ex:
        from .stata import StataError
        raise StataError(f"{c}: singular design or disturbance covariance matrix") from ex
    _store(S, res, ln, c, line, eststo_name)


def _choice(value, choices, option):
    value = str(value).strip().lower()
    matches = [s for s in choices if s.startswith(value)]
    if len(matches) != 1 or not value:
        raise ExtError(f"invalid {option}({value}); choose from {', '.join(choices)}")
    return matches[0]


def _options(c, text):
    # Minimum abbreviations for the options used by these commands. corr() is
    # also a prefix of correlation(), as in xtpcse's full option name.
    schema = {"noconstant": 5, "rhotype": 3, "level": 1, "nolog": 3,
              "log": 3, "iterate": 4, "tolerance": 3}
    if c == "xtgls":
        schema.update(panels=1, correlation=1, igls=1, force=1, nmk=3)
    elif c == "xtpcse":
        schema.update(correlation=1, hetonly=3, independent=3, pairwise=4,
                      casewise=4, nmk=3, np1=3)
    else:
        schema.update(corc=4, twostep=3, vce=3)
    opts = {}
    valued = {"panels", "correlation", "rhotype", "level", "iterate", "tolerance", "vce"}
    for key, value in parse_opts_multi(text):
        matches = [s for s, minimum in schema.items() if len(key) >= minimum and s.startswith(key)]
        if len(matches) != 1:
            raise ExtError(f"{c}: option {key} not allowed or ambiguous")
        name = matches[0]
        if (name in valued) == (value is True):
            raise ExtError(f"{c}: option {name}" + (" requires an argument" if name in valued else " takes no argument"))
        opts[name] = value
    if opts.get("hetonly") and opts.get("independent"):
        raise ExtError("hetonly and independent may not be combined")
    if opts.get("pairwise") and opts.get("casewise"):
        raise ExtError("pairwise and casewise may not be combined")
    return opts


def _number(opts, name, default, integer=False):
    try:
        value = float(opts.get(name, default))
    except (ValueError, TypeError) as ex:
        raise ExtError(f"{name}() requires a positive number") from ex
    if not np.isfinite(value) or value <= 0 or (integer and value != int(value)):
        raise ExtError(f"{name}() requires a positive {'integer' if integer else 'number'}")
    return int(value) if integer else value


class _Sample:
    def __init__(self, S, c, parsed, opts):
        if c == "prais":
            if not S.panel or not S.panel[1]:
                raise ExtError("prais requires tsset timevar first")
        elif not S.panel or not S.panel[0]:
            raise ExtError(f"{c} requires xtset panelvar first")
        if c == "xtpcse" and not S.panel[1]:
            raise ExtError("xtpcse requires xtset panelvar timevar first")
        if parsed["weight"]:
            raise ExtError(f"{c}: weights are not supported")
        df = S.need_df()
        E = pd.DataFrame(index=df.index)
        terms = S.tokens(parsed["body"])
        if not terms:
            raise ExtError(f"{c}: dependent variable required")
        depnames = S.term_columns(terms[0], E)
        if len(depnames) != 1:
            raise ExtError(f"{c}: specify exactly one dependent variable")
        self.dep = depnames[0]
        self.names = S.design(terms[1:], E)
        self.constant = "noconstant" not in opts
        if self.constant:
            E["_cons"] = 1.0
            self.names.append("_cons")
        if not self.names:
            raise ExtError(f"{c}: no regressors")
        pid, tv = S.panel
        if c == "xtgls" and not tv and (
                opts.get("panels", "iid").startswith("c") or
                not str(opts.get("correlation", "independent")).startswith("i")):
            raise ExtError("xtgls: this covariance structure requires xtset panelvar timevar")
        mask = S.mask(parsed["cond"], parsed["inrange"]).to_numpy(dtype=bool, copy=True)
        values = E[[self.dep] + self.names].to_numpy(dtype=float)
        mask &= np.isfinite(values).all(axis=1)
        if pid:
            mask &= df[pid].notna().to_numpy()
        time = pd.to_numeric(df[tv], errors="coerce").to_numpy(dtype=float) if tv else np.arange(len(df), dtype=float)
        mask &= np.isfinite(time)
        rows = np.flatnonzero(mask)
        if len(rows) <= len(self.names):
            raise ExtError(f"{c}: insufficient observations")
        ids = pd.factorize(df[pid].iloc[rows], sort=True)[0] if pid else np.zeros(len(rows), dtype=int)
        order = np.lexsort((time[rows], ids))
        rows, ids = rows[order], ids[order]
        self.y, self.X = values[rows, 0], values[rows, 1:]
        self.time = time[rows]
        self.delta = float(getattr(S, "panel_delta", 1) or 1)
        self.groups = [np.flatnonzero(ids == i) for i in range(int(ids.max()) + 1)]
        if c == "prais" and len(self.groups) != 1:
            raise ExtError("prais: estimation sample may not include multiple panels")
        if tv and any(np.any(np.diff(self.time[g]) == 0) for g in self.groups):
            raise ExtError(f"{c}: repeated time values within panel")
        self.ids = ids
        self.tindex = np.unique(self.time, return_inverse=True)[1]
        self.nt = int(self.tindex.max()) + 1
        self.n, self.k = self.X.shape
        self.ng = len(self.groups)
        self.link = np.zeros(self.n, dtype=bool)
        for g in self.groups:
            self.link[g[1:]] = np.isclose(np.diff(self.time[g]), self.delta, rtol=1e-9, atol=1e-10)
        # force treats consecutive rows as equally spaced, exactly as xtgls does.
        if opts.get("force"):
            for g in self.groups:
                self.link[g[1:]] = True

    def grid(self, values, fill=0.0):
        values = np.asarray(values)
        out = np.full((self.ng, self.nt) + values.shape[1:], fill)
        out[self.ids, self.tindex] = values
        return out


def _ols(X, y):
    b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        raise ExtError("regressors are collinear in the estimation sample")
    return b


def _rho_one(e, link, method, k):
    curr = np.flatnonzero(link)
    if not len(curr):
        raise ExtError("AR(1) requires at least two consecutive observations in each panel")
    lag = curr - 1
    cross, ss = float(e[curr] @ e[lag]), float(e @ e)
    if ss <= np.finfo(float).tiny:
        return 0.0
    if method == "regress":
        denom = float(e[lag] @ e[lag])
        value = cross / denom if denom > 0 else 0.0
    elif method == "freg":
        denom = float(e[curr] @ e[curr])
        value = cross / denom if denom > 0 else 0.0
    elif method in ("tscorr", "theil"):
        value = cross / ss
        if method == "theil":
            value *= (len(e) - k) / len(e)
    else:
        dw = float(np.sum((e[curr] - e[lag]) ** 2) / ss)
        value = 1 - dw / 2
        if method == "nagar":
            if len(e) <= k:
                raise ExtError("rhotype(nagar) requires more observations per panel than regressors")
            value = (value * len(e) ** 2 + k ** 2) / (len(e) ** 2 - k ** 2)
    # Stay inside the stationary region so that the first-observation transform
    # is defined even when a short-panel residual regression produces |rho|>=1.
    limit = np.nextafter(1.0, 0.0)
    return float(np.clip(value, -limit, limit))


def _panel_rho(s, e, corr, method, np1=False):
    if corr == "independent":
        return np.zeros(s.ng)
    rho = np.array([_rho_one(e[g], s.link[g], method, s.k) for g in s.groups])
    if corr == "ar1":
        weights = np.array([len(g) if np1 else len(g) - 1 for g in s.groups])
        rho[:] = np.average(rho, weights=weights)
    return rho


def _transform(s, rho, corc=False):
    X, y = s.X.copy(), s.y.copy()
    for i, g in enumerate(s.groups):
        curr = g[s.link[g]]
        first = g[~s.link[g]]
        X[curr] -= rho[i] * s.X[curr - 1]
        y[curr] -= rho[i] * s.y[curr - 1]
        scale = np.sqrt(1 - rho[i] ** 2)
        X[first] *= scale
        y[first] *= scale
    keep = s.link if corc else np.ones(s.n, dtype=bool)
    return X[keep], y[keep], keep


def _sigma(s, e, panels, pairwise=False):
    if panels == "iid":
        return np.eye(s.ng) * float(e @ e / s.n)
    if panels == "heteroskedastic":
        return np.diag([float(e[g] @ e[g] / len(g)) for g in s.groups])
    E = s.grid(e, fill=np.nan)
    present = np.isfinite(E)
    if pairwise:
        counts = present.astype(float) @ present.T.astype(float)
        if np.any(counts == 0):
            raise ExtError("no common time periods for some pairs of panels")
        E = np.nan_to_num(E)
        return (E @ E.T) / counts
    common = present.all(axis=0)
    if not common.any():
        raise ExtError("no time periods common to all panels; consider pairwise")
    E = E[:, common]
    return E @ E.T / E.shape[1]


def _gls_step(s, X, y, sigma, panels):
    if panels != "correlated":
        variance = np.diag(sigma)[s.ids]
        if np.any(variance <= 0):
            raise ExtError("nonpositive estimated disturbance variance")
        precision = 1 / variance
        information = X.T @ (precision[:, None] * X)
        score = X.T @ (precision * y)
    else:
        precision = np.linalg.inv(sigma)
        grid = s.grid(X)
        information = np.einsum("itk,ij,jtl->kl", grid, precision, grid, optimize=True)
        score = np.einsum("itk,ij,jt->k", grid, precision, s.grid(y), optimize=True)
    V = np.linalg.inv(information)
    return np.linalg.solve(information, score), V


def _rho_result(rho, corr):
    if corr == "psar1":
        return {"rho": rho.tolist()}, f"rho (panel-specific): min={rho.min():.8g}, max={rho.max():.8g}"
    return {"rho": float(rho[0])}, f"rho = {rho[0]:.8g}"


def _fit_stats(y, e, k, constant):
    n = len(y)
    rss = float(e @ e)
    total = float((y - y.mean()) @ (y - y.mean())) if constant else float(y @ y)
    result = {"rmse": float(np.sqrt(rss / (n - k)))}
    if total > 0:
        result["r2"] = 1 - rss / total
        result["adj_r2"] = 1 - (rss / (n - k)) / (total / (n - int(constant)))
    return result


def _dw(e, link):
    curr = np.flatnonzero(link)
    ss = float(e @ e)
    return float(np.sum((e[curr] - e[curr - 1]) ** 2) / ss) if ss > 0 else 0.0


def _prais(s, opts, method):
    corc, twostep = bool(opts.get("corc")), bool(opts.get("twostep"))
    vce = _choice(opts.get("vce", "ols"), ("ols", "robust"), "vce")
    tolerance = _number(opts, "tolerance", 1e-6)
    maximum = 1 if twostep else _number(opts, "iterate", 100, integer=True)
    b = _ols(s.X, s.y)
    original = s.y - s.X @ b
    previous, converged = 0.0, False
    for iteration in range(1, maximum + 1):
        rho = _rho_one(s.y - s.X @ b, s.link, method, s.k)
        X, y, keep = _transform(s, [rho], corc=corc)
        if len(y) <= s.k:
            raise ExtError("prais: insufficient observations after Cochrane--Orcutt transformation")
        b = _ols(X, y)
        converged = abs(rho - previous) < tolerance
        if converged:
            break
        previous = rho
    e = y - X @ b
    df_r, n = len(y) - s.k, len(y)
    bread = np.linalg.inv(X.T @ X)
    rss = float(e @ e)
    V = bread * (rss / df_r)
    if vce == "robust":
        scores = X * e[:, None]
        V = (n / df_r) * bread @ (scores.T @ scores) @ bread
    link = np.zeros(n, dtype=bool)
    link[1:] = np.isclose(np.diff(s.time[keep]), s.delta, rtol=1e-9, atol=1e-10)
    dw0, dw1 = _dw(original, s.link), _dw(e, link)
    out = {"b": b, "V": V, "N": n, "vce": vce, "df_r": df_r,
           "rho": rho, "iterations": iteration, "converged": converged or twostep,
           "dw_original": dw0, "dw_transformed": dw1,
           "ll": float(-n / 2 * (np.log(2 * np.pi) + 1 + np.log(rss / n))) if rss > 0 else None,
           "extra_lines": [f"{'Cochrane--Orcutt' if corc else 'Prais--Winsten'}; "
                           f"{'two-step' if twostep else 'iterated'}; rho = {rho:.8g}; iterations={iteration}",
                           f"Durbin--Watson: original={dw0:.8g}, transformed={dw1:.8g}"]}
    out.update(_fit_stats(y, e, s.k, s.constant))
    return out


def _panel_fit(s, c, opts, method):
    corr = _choice(opts.get("correlation", "independent"), ("independent", "ar1", "psar1"), "corr")
    panels = _choice(opts.get("panels", "iid"), ("iid", "heteroskedastic", "correlated"), "panels") if c == "xtgls" else (
        "heteroskedastic" if opts.get("hetonly") else "iid" if opts.get("independent") else "correlated")
    if c == "xtgls" and panels == "correlated":
        if s.nt < s.ng:
            raise ExtError(f"panels(correlated) requires T >= number of panels (T={s.nt}, panels={s.ng})")
        if any(len(g) != s.nt for g in s.groups):
            raise ExtError("xtgls panels(correlated) requires strongly balanced panels")
    if c == "xtgls" and corr != "independent" and not opts.get("force"):
        if any(not s.link[g[1:]].all() for g in s.groups):
            raise ExtError("xtgls AR(1) requires equally spaced observations; specify force to use row-order lags")
    initial = _ols(s.X, s.y)
    rho = _panel_rho(s, s.y - s.X @ initial, corr, method, np1=bool(opts.get("np1")))
    X, y, _ = _transform(s, rho)
    b = _ols(X, y)
    correction = s.n / (s.n - s.k) if opts.get("nmk") else 1.0
    if c == "xtpcse":
        e = y - X @ b
        sigma = correction * _sigma(s, e, panels, pairwise=bool(opts.get("pairwise")))
        grid = s.grid(X)
        meat = np.einsum("itk,ij,jtl->kl", grid, sigma, grid, optimize=True)
        bread = np.linalg.inv(X.T @ X)
        V = bread @ meat @ bread
        out = {"vce": "panel-corrected", "iterations": 1, "converged": True}
        out.update(_fit_stats(y, e, s.k, s.constant))
        # xtpcse reports R-squared, but no adjusted R-squared.
        out.pop("adj_r2", None)
    else:
        maximum = _number(opts, "iterate", 100, integer=True) if opts.get("igls") else 1
        tolerance = _number(opts, "tolerance", 1e-7)
        converged = False
        for iteration in range(1, maximum + 1):
            sigma = correction * _sigma(s, y - X @ b, panels)
            updated, V = _gls_step(s, X, y, sigma, panels)
            change = np.max(np.abs(updated - b) / np.maximum(np.abs(b), 1e-12))
            b = updated
            converged = change <= tolerance
            if converged:
                break
        out = {"vce": "GLS", "iterations": iteration, "converged": converged or not opts.get("igls")}
        if corr == "independent" and (panels == "iid" or opts.get("igls")):
            e = y - X @ b
            if panels == "correlated":
                quad = np.einsum("it,ij,jt->", s.grid(e), np.linalg.inv(sigma), s.grid(e), optimize=True)
                logdet = s.nt * np.linalg.slogdet(sigma)[1]
            else:
                variance = np.diag(sigma)[s.ids]
                quad, logdet = np.sum(e ** 2 / variance), np.log(variance).sum()
            out["ll"] = float(-0.5 * (s.n * np.log(2 * np.pi) + logdet + quad))
    rhofields, rholine = _rho_result(rho, corr)
    out.update(rhofields)
    out.update(b=b, V=V, N=s.n, n_groups=s.ng,
               extra_lines=[f"{c}: panels({panels}), corr({corr}); groups={s.ng}; iterations={out['iterations']}",
                            rholine])
    return out


def _estimate(S, c, rest):
    from .stata import split_command
    parsed = split_command(rest)
    opts = _options(c, parsed["optstr"])
    method = _choice(opts.get("rhotype", "regress"), ("regress", "freg", "tscorr", "dw", "theil", "nagar"), "rhotype")
    level = _number(opts, "level", 95)
    if level >= 100:
        raise ExtError("level() must be between 0 and 100")
    s = _Sample(S, c, parsed, opts)
    out = _prais(s, opts, method) if c == "prais" else _panel_fit(s, c, opts, method)
    b, V = out.pop("b"), out.pop("V")
    out.update(dep=s.dep, names=s.names, vcov=V.tolist(), rhotype=method,
               coefs=_coef_block(s.names, b, V, df=out.get("df_r")))
    if level != 95:
        from scipy import stats
        critical = stats.t.ppf((1 + level / 100) / 2, out["df_r"]) if "df_r" in out else stats.norm.ppf((1 + level / 100) / 2)
        for coef in out["coefs"].values():
            coef["ci_low"] = coef["coef"] - critical * coef["se"]
            coef["ci_high"] = coef["coef"] + critical * coef["se"]
    if not out["converged"]:
        out["extra_lines"].append("Iteration limit reached before convergence")
    return out
