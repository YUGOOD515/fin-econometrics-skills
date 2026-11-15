"""Stata-compatible ARIMA, VAR, and Gaussian ARCH/GARCH estimators.

References: [TS] arima, Methods and formulas / Missing data; [TS] arch,
Priming and Methods and formulas / Priming values / Missing data; [TS] var,
Methods and formulas. Missing periods are calendar periods, never compressed
away. ARCH's default arch0(xb) is recomputed at every likelihood evaluation.
"""

import re
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, signal

from .stata_ext import ExtError, _coef_block, _store, parse_opts_multi

COMMANDS = {"arima", "var", "arch"}
POST = set()


def dispatch(S, ln, c, rest, line, eststo_name):
    try:
        res = {"arima": c_arima, "var": c_var, "arch": c_arch}[c](S, rest)
    except ExtError as ex:
        from .stata import StataError
        raise StataError(str(ex)) from ex
    _store(S, res, ln, c, line, eststo_name)


def _parse(S, rest, allowed):
    from .stata import split_command

    if not S.panel or not S.panel[1]:
        raise ExtError("time variable not set: run `tsset timevar` first")
    p = split_command(rest)
    if p["weight"]:
        raise ExtError("weights are not supported by these time-series estimators")
    opts = dict(parse_opts_multi(p["optstr"]))
    unknown = set(opts) - set(allowed) - {"noconstant", "nocons"}
    if unknown:
        raise ExtError("unsupported option(s): " + ", ".join(sorted(unknown)))
    toks = S.tokens(p["body"])
    if not toks:
        raise ExtError("dependent variable required")
    return p, opts, toks


def _numlist(value, label, default=()):
    if value is None:
        return list(default)
    if value is True or not str(value).strip():
        raise ExtError(f"{label}() requires positive integer lags")
    out = []
    for token in re.split(r"[\s,]+", str(value).strip()):
        if not re.fullmatch(r"\d+(?:/\d+)?", token):
            raise ExtError(f"invalid {label}() numlist: {value}")
        ends = [int(v) for v in token.split("/")]
        if min(ends) < 1:
            raise ExtError(f"{label}() lags must be positive integers")
        if len(ends) == 1:
            out.append(ends[0])
        else:
            a, b = ends
            out.extend(range(a, b + (1 if b >= a else -1), 1 if b >= a else -1))
    return sorted(set(out))


def _vce(opts, allowed):
    vce = str(opts.get("vce", "opg")).lower().strip()
    if vce not in allowed:
        raise ExtError("vce() must be one of: " + ", ".join(allowed))
    return vce


def _equation(name):
    # Stata drops the time-series operator in the equation stripe: D.y -> y.
    return name.rsplit(".", 1)[-1]


def _mean_data(S, toks, opts, differences=0):
    E = pd.DataFrame(index=S.need_df().index)
    depnames = S.term_columns(toks[0], E)
    if len(depnames) != 1:
        raise ExtError("specify exactly one dependent variable")
    dep = depnames[0]
    xnames = S.design(toks[1:], E)
    y = E[dep].astype(float)
    X = E[xnames].astype(float).copy()
    # Difference before applying if/in, so lags outside the requested sample
    # remain available, just as with an explicit D. operator in Stata.
    for _ in range(differences):
        y = y - S.shift(y, 1, S.need_df())
        for name in xnames:
            X[name] = X[name] - S.shift(X[name], 1, S.need_df())
    if differences:
        dep = ("D." if differences == 1 else f"D{differences}.") + dep
    if "noconstant" not in opts and "nocons" not in opts:
        X["_cons"] = 1.0
    return dep, y.to_numpy(), X.to_numpy(), list(X.columns)


def _time_sample(S, p):
    df = S.need_df()
    mask = np.array(S.mask(p["cond"], p["inrange"]), dtype=bool, copy=True)
    if not mask.any():
        raise ExtError("no observations in the requested time-series sample")
    pid, tv = S.panel
    if pid and (df.loc[mask, pid].isna().any() or df.loc[mask, pid].nunique() != 1):
        raise ExtError("sample must contain one time series, not multiple panels")
    time = pd.to_numeric(df[tv], errors="coerce").to_numpy(dtype=float)
    delta = float(getattr(S, "panel_delta", 1) or 1)
    if not np.isfinite(delta) or delta <= 0:
        raise ExtError("tsset delta must be a positive number")
    if not np.isfinite(time[mask]).all():
        raise ExtError("missing or invalid values in the tsset time variable")
    selected = time[mask]
    if len(np.unique(selected)) != len(selected):
        raise ExtError("repeated time values in the estimation sample")
    ticks = (selected - selected.min()) / delta
    if not np.allclose(ticks, np.rint(ticks), rtol=0, atol=1e-7):
        raise ExtError("time values do not conform to the tsset delta")
    return mask, time, delta


def _grid(S, p, y, X):
    mask, time, delta = _time_sample(S, p)
    mask &= np.isfinite(y) & np.isfinite(X).all(axis=1)
    if not mask.any():
        raise ExtError("no complete observations in the requested sample")
    first, last = float(time[mask].min()), float(time[mask].max())
    ticks = (time[mask] - first) / delta
    if not np.allclose(ticks, np.rint(ticks), rtol=0, atol=1e-7):
        raise ExtError("time values do not conform to the tsset delta")
    pos = np.rint(ticks).astype(int)
    size = int(pos.max()) + 1
    yg = np.full(size, np.nan)
    xg = np.zeros((size, X.shape[1]))
    yg[pos], xg[pos] = y[mask], X[mask]
    observed = np.isfinite(yg)
    _check_design(yg[observed], xg[observed])
    meta = {"N": int(mask.sum()), "timevar": S.panel[1], "sample_start": first,
            "sample_end": last, "missing_periods": int((~observed).sum())}
    return yg, xg, observed, meta


def _check_design(y, X):
    if len(y) <= X.shape[1]:
        raise ExtError("insufficient observations for the model")
    if X.shape[1] and np.linalg.matrix_rank(X) < X.shape[1]:
        raise ExtError("mean equation has collinear regressors")


def _sample_line(meta):
    return (f"- Sample: {meta['timevar']} = {meta['sample_start']:g} to "
            f"{meta['sample_end']:g}; N={meta['N']}; "
            f"missing periods={meta['missing_periods']}")


def _result(dep, names, b, V, vce, ll, meta, lines):
    if not np.isfinite(b).all() or not np.isfinite(V).all() or not np.isfinite(ll):
        raise ExtError("estimation produced nonfinite coefficients, covariance, or likelihood")
    if np.any(np.diag(V) < 0):
        raise ExtError("estimated information matrix is not positive definite")
    return {"dep": dep, "names": names, "coefs": _coef_block(names, b, V, dist="z"),
            "vcov": V.tolist(), "vce": vce, "ll": float(ll), **meta,
            "extra_lines": [lines[0], _sample_line(meta), f"- Log likelihood = {ll:.10g}", *lines[1:]]}


def _arima_bhhh_start(model, ar, ma, k):
    """Stata's initial five BHHH steps, in its natural sigma parameterization.

    [TS] arima defaults to bhhh 5 bfgs 10. [R] Maximize requires the observed
    Hessian's scaled gradient < 1e-5 plus relative ll change < 1e-7 (or relative
    parameter change < 1e-6); arima additionally checks abs(score * b) <= .05.
    Applying those criteria matters even when a tighter optimizer attains an
    almost indistinguishable likelihood. Later iterations use BFGS below.
    """
    theta = np.asarray(model.start_params).copy()
    theta[-1] = np.sqrt(theta[-1])

    def variance_params(b):
        out = b.copy()
        out[-1] = b[-1] ** 2
        return out

    def admissible(b):
        if not np.isfinite(b).all() or b[-1] <= 0:
            return False
        for lags, values, sign in ((ar, b[k:k + len(ar)], -1),
                                   (ma, b[k + len(ar):-1], 1)):
            if lags:
                poly = np.zeros(max(lags) + 1)
                poly[0] = 1
                poly[np.asarray(lags)] = sign * values
                if np.any(np.abs(np.roots(poly)) >= 1):
                    return False
        return True

    def evaluate(b):
        params = variance_params(b)
        ll = float(model.loglike(params))
        scores = model.score_obs(params)
        scores[:, -1] *= 2 * b[-1]
        return ll, scores

    if not admissible(theta):
        return None, False
    ll, scores = evaluate(theta)
    for _ in range(5):
        g = scores.sum(axis=0)
        try:
            direction = np.linalg.solve(scores.T @ scores, g)
        except np.linalg.LinAlgError:
            break
        step = 1.0
        for _ in range(40):
            candidate = theta + step * direction
            if admissible(candidate):
                new_ll = float(model.loglike(variance_params(candidate)))
                if np.isfinite(new_ll) and new_ll >= ll:
                    break
            step /= 2
        else:
            break
        new_ll, new_scores = evaluate(candidate)
        ll_small = abs(new_ll - ll) <= 1e-7 * (abs(ll) + 1)
        b_small = np.max(np.abs(candidate - theta) / (np.abs(theta) + 1)) <= 1e-6
        theta, ll, scores = candidate, new_ll, new_scores
        g = scores.sum(axis=0)
        if (ll_small or b_small) and np.max(np.abs(g * theta)) <= 0.05:
            params = variance_params(theta)
            H = -model.hessian(params, method="approx") * model.nobs
            jac = np.ones(len(theta))
            jac[-1] = 2 * theta[-1]
            H *= np.outer(jac, jac)
            H[-1, -1] -= g[-1] / theta[-1]
            H = (H + H.T) / 2
            try:
                np.linalg.cholesky(H)
                if g @ np.linalg.solve(H, g) < 1e-5:
                    return params, True
            except np.linalg.LinAlgError:
                pass
    return variance_params(theta), False


def c_arima(S, rest):
    p, opts, toks = _parse(S, rest, {"ar", "ma", "arima", "vce"})
    ar = _numlist(opts.get("ar"), "ar")
    ma = _numlist(opts.get("ma"), "ma")
    d = 0
    if "arima" in opts:
        if ar or ma:
            raise ExtError("arima() cannot be combined with ar() or ma()")
        parts = re.split(r"[\s,]+", str(opts["arima"]).strip())
        if len(parts) != 3 or not all(re.fullmatch(r"\d+", v) for v in parts):
            raise ExtError("arima() requires three nonnegative integers: p,d,q")
        ap, d, mq = map(int, parts)
        ar, ma = list(range(1, ap + 1)), list(range(1, mq + 1))
    vce = _vce(opts, ("opg", "robust", "oim"))
    dep, y, X, xnames = _mean_data(S, toks, opts, differences=d)
    y, X, observed, meta = _grid(S, p, y, X)
    nparams = X.shape[1] + len(ar) + len(ma) + 1
    if meta["N"] <= nparams:
        raise ExtError("insufficient observations for the ARIMA model")
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    # Exogenous constant = unconditional mean, rather than SARIMAX's trend
    # intercept. Differencing is already done, including the initial row loss.
    model = SARIMAX(y, exog=X if X.shape[1] else None, order=(ar or 0, 0, ma or 0),
                    trend="n", initialization="stationary", enforce_stationarity=True,
                    enforce_invertibility=True)
    # Stata's OIM is the observed Hessian. statsmodels' cov_type='oim' uses
    # Harvey's information approximation; 'approx' differentiates the full ll.
    cov_type = {"opg": "opg", "oim": "approx", "robust": "robust_approx"}[vce]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            start, converged = _arima_bhhh_start(model, ar, ma, X.shape[1])
            if converged:
                fit = model.filter(start, cov_type=cov_type)
            else:
                fit = model.fit(start_params=start, method="bfgs", disp=False,
                                maxiter=300, gtol=1e-7, cov_type=cov_type)
                converged = fit.mle_retvals.get("converged", False)
                if not converged:
                    fit = model.fit(start_params=fit.params, method="lbfgs", disp=False,
                                    maxiter=200, pgtol=1e-9, factr=1e3,
                                    optim_score="approx", cov_type=cov_type)
                    converged = fit.mle_retvals.get("converged", False)
        if not converged:
            raise ExtError("ARIMA maximum likelihood did not converge")
        b = np.asarray(fit.params).copy()
        V = np.asarray(fit.cov_params()).copy()
    except (ValueError, np.linalg.LinAlgError) as ex:
        raise ExtError(f"ARIMA maximum likelihood failed: {ex}") from ex
    # Stata reports sigma, while statsmodels estimates sigma squared.
    if b[-1] <= 0:
        raise ExtError("ARIMA innovation variance is not positive")
    sigma = np.sqrt(b[-1])
    jac = np.ones(len(b))
    jac[-1] = 1 / (2 * sigma)
    b[-1] = sigma
    V *= np.outer(jac, jac)
    if vce == "robust":
        V *= meta["N"] / (meta["N"] - 1)  # [P] _robust, ML finite-sample multiplier
    eq = _equation(dep)
    names = [f"{eq}:{n}" for n in xnames]
    names += [f"ARMA:{_lagname(k)}.ar" for k in ar]
    names += [f"ARMA:{_lagname(k)}.ma" for k in ma]
    names += ["sigma:_cons"]
    setting = f"ARIMA: {dep}; ar({_lagtext(ar)}) ma({_lagtext(ma)}); exact Kalman-filter ML"
    return _result(dep, names, b, V, vce, fit.llf, meta, [setting])


def _lagname(k):
    return "L" if k == 1 else f"L{k}"


def _lagtext(lags):
    return " ".join(map(str, lags)) or "none"


def c_var(S, rest):
    p, opts, toks = _parse(S, rest, {"lags", "exog"})
    lags = _numlist(opts.get("lags"), "lags", (1, 2))
    E = pd.DataFrame(index=S.need_df().index)
    deps = S.design(toks, E)
    if not deps:
        raise ExtError("dependent variables required")
    xnames = []
    for dep in deps:
        for k in lags:
            name = f"{_lagname(k)}.{dep}"
            E[name] = S.shift(E[dep], k, S.need_df())
            xnames.append(name)
    if "exog" in opts:
        if opts["exog"] is True or not str(opts["exog"]).strip():
            raise ExtError("exog() requires a variable list")
        xnames += S.design(S.tokens(opts["exog"]), E)
    if "noconstant" not in opts and "nocons" not in opts:
        E["_cons"] = 1.0
        xnames.append("_cons")
    Y, X = E[deps].to_numpy(dtype=float), E[xnames].to_numpy(dtype=float)
    mask, time, delta = _time_sample(S, p)
    mask &= np.isfinite(Y).all(axis=1) & np.isfinite(X).all(axis=1)
    Y, X = Y[mask], X[mask]
    _check_design(Y, X)
    N, neq = len(Y), Y.shape[1]
    if X.shape[1] == 0:
        B = np.empty((0, neq))
        invxx = np.empty((0, 0))
    else:
        B = np.linalg.lstsq(X, Y, rcond=None)[0]
        invxx = np.linalg.inv(X.T @ X)
    errors = Y - X @ B
    sigma = errors.T @ errors / N
    sign, logdet = np.linalg.slogdet(sigma)
    if sign <= 0:
        raise ExtError("VAR residual covariance is singular")
    b, V = B.T.ravel(), np.kron(sigma, invxx)
    names = [f"{_equation(dep)}:{name}" for dep in deps for name in xnames]
    ll = -N / 2 * (neq * (np.log(2 * np.pi) + 1) + logdet)
    first, last = float(time[mask].min()), float(time[mask].max())
    meta = {"N": N, "timevar": S.panel[1], "sample_start": first, "sample_end": last,
            "missing_periods": int(round((last - first) / delta)) + 1 - N}
    setting = f"VAR: {', '.join(deps)}; lags({_lagtext(lags)}); OLS, residual covariance E'E/N"
    res = _result(" ".join(deps), names, b, V, "unadjusted", ll, meta, [setting])
    res["sigma"] = sigma.tolist()
    return res


def _arch_llobs(theta, y, X, observed, arch, garch):
    """Per-period Gaussian ll in natural parameters, also supporting complex step.

    Parameter order is mean coefficients, ARCH lags, GARCH lags, omega.
    Filtering uses a compiled linear recursion; at missing periods its state
    is corrected to make h_t equal to the current arch0(xb) priming value.
    """
    k, T = X.shape[1], len(y)
    eps = np.where(observed, y, 0.0) - X @ theta[:k]
    prime = np.mean(eps[observed] ** 2)
    eps2 = np.where(observed, eps ** 2, prime)
    v = np.full(T, theta[-1], dtype=np.result_type(theta, float))
    for a, lag in zip(theta[k:k + len(arch)], arch):
        v[:min(lag, T)] += a * prime
        if lag < T:
            v[lag:] += a * eps2[:-lag]
    if garch:
        beta = np.zeros(max(garch), dtype=v.dtype)
        beta[np.asarray(garch) - 1] = theta[k + len(arch):-1]
        for lag in garch:
            v[:min(lag, T)] += beta[lag - 1] * prime
        den = np.r_[1.0, -beta]
        if observed.all():
            h = signal.lfilter([1.0], den, v)
        else:
            h = np.empty_like(v)
            state, start = np.zeros(len(beta), dtype=v.dtype), 0
            for missing in np.flatnonzero(~observed):
                block, state = signal.lfilter([1.0], den, v[start:missing + 1], zi=state)
                h[start:missing + 1] = block
                state += beta * (prime - block[-1])
                h[missing] = prime
                start = missing + 1
            if start < T:
                h[start:] = signal.lfilter([1.0], den, v[start:], zi=state)[0]
    else:
        h = v
        h[~observed] = prime
    ll = np.zeros(T, dtype=v.dtype)
    if not np.isfinite(h).all() or np.any(h[observed].real <= 0):
        ll[:] = -np.inf
    else:
        ll[observed] = -0.5 * (np.log(2 * np.pi) + np.log(h[observed])
                               + eps2[observed] / h[observed])
    return ll


def _arch_scores(theta, *args):
    # Complex step includes derivatives of arch0(xb), unlike a fixed OLS
    # backcast, without subtractive cancellation in the per-observation scores.
    scores = np.empty((len(args[0]), len(theta)))
    for j in range(len(theta)):
        shifted = np.asarray(theta, complex).copy()
        shifted[j] += 1e-20j
        scores[:, j] = _arch_llobs(shifted, *args).imag / 1e-20
    return scores


def _arch_information(theta, args):
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(theta), 0.1)
    H = np.empty((len(theta), len(theta)))
    for j, step in enumerate(steps):
        plus, minus = theta.copy(), theta.copy()
        plus[j] += step
        minus[j] -= step
        H[:, j] = -(_arch_scores(plus, *args).sum(axis=0)
                    - _arch_scores(minus, *args).sum(axis=0)) / (2 * step)
    return (H + H.T) / 2


def c_arch(S, rest):
    p, opts, toks = _parse(S, rest, {"arch", "garch", "vce"})
    arch = _numlist(opts.get("arch"), "arch")
    garch = _numlist(opts.get("garch"), "garch")
    if not arch and not garch:
        raise ExtError("specify arch() and/or garch() lags")
    vce = _vce(opts, ("opg", "robust", "oim"))
    dep, y, X, xnames = _mean_data(S, toks, opts)
    y, X, observed, meta = _grid(S, p, y, X)
    k = X.shape[1]
    if meta["N"] <= k + len(arch) + len(garch) + 1:
        raise ExtError("insufficient observations for the ARCH model")
    # Scaling is only a numerical reparameterization. In particular, omega
    # remains a variance intercept, and alpha+beta is not constrained below 1.
    yscale = float(np.std(y[observed]))
    if not np.isfinite(yscale) or yscale <= np.finfo(float).tiny:
        raise ExtError("dependent variable has no variation")
    xscale = np.sqrt(np.mean(X[observed] ** 2, axis=0))
    xscale[xscale == 0] = 1.0
    ys, xs = y / yscale, X / xscale
    mean = np.linalg.lstsq(xs[observed], ys[observed], rcond=None)[0]
    variance = float(np.mean((ys[observed] - xs[observed] @ mean) ** 2))
    if variance <= np.finfo(float).eps:
        raise ExtError("mean equation has no residual variation")
    args = (ys, xs, observed, arch, garch)

    def objective(theta):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ll = _arch_llobs(theta, *args)
            if not np.isfinite(ll).all():
                return 1e100, np.zeros(len(theta))
            scores = _arch_scores(theta, *args)
        return -float(ll.sum()) / meta["N"], -scores.sum(axis=0) / meta["N"]

    best = None
    # Unrestricted variance coefficients, as in Stata; reject candidate paths
    # with nonpositive conditional variances. A second start is used only if
    # the first optimization fails to meet the gradient convergence criterion.
    for atotal, btotal in ((0.15, 0.75), (0.3, 0.4)):
        a = np.full(len(arch), atotal / len(arch)) if arch else np.empty(0)
        g = np.full(len(garch), btotal / len(garch)) if garch else np.empty(0)
        start = np.r_[mean, a, g, variance * (1 - a.sum() - g.sum())]
        fit = optimize.minimize(objective, start, jac=True, method="BFGS",
                                options={"gtol": 1e-9, "maxiter": 300})
        if np.isfinite(fit.fun) and fit.fun < 1e99 and (best is None or fit.fun < best.fun):
            best = fit
        if best is not None and np.max(np.abs(best.jac)) < 1e-6:
            break
    if best is None or np.max(np.abs(best.jac)) >= 1e-5:
        raise ExtError("ARCH maximum likelihood did not converge to a finite optimum")
    theta = best.x
    scores = _arch_scores(theta, *args)[observed]
    meat = scores.T @ scores
    try:
        if vce == "opg":
            V = np.linalg.inv(meat)
        else:
            bread = np.linalg.inv(_arch_information(theta, args))
            V = bread if vce == "oim" else bread @ meat @ bread * meta["N"] / (meta["N"] - 1)
    except np.linalg.LinAlgError as ex:
        raise ExtError("ARCH information matrix is singular") from ex
    jac = np.r_[yscale / xscale, np.ones(len(arch) + len(garch)), yscale ** 2]
    b, V = theta * jac, V * np.outer(jac, jac)
    V = (V + V.T) / 2
    ll = float(_arch_llobs(theta, *args).sum() - meta["N"] * np.log(yscale))
    eq = _equation(dep)
    names = [f"{eq}:{n}" for n in xnames]
    names += [f"ARCH:{_lagname(lag)}.arch" for lag in arch]
    names += [f"ARCH:{_lagname(lag)}.garch" for lag in garch]
    names += ["ARCH:_cons"]
    persistence = float(b[k:-1].sum())
    lines = [f"ARCH/GARCH: {dep}; arch({_lagtext(arch)}) garch({_lagtext(garch)}); "
             "Gaussian ML, arch0(xb)", f"- Sum of alpha and beta = {persistence:.10g}"]
    if persistence >= 1:
        lines.append("- 方差过程非平稳 (sum of alpha and beta >= 1)")
    res = _result(dep, names, b, V, vce, ll, meta, lines)
    res["persistence"] = persistence
    res["arch_priming"] = float(np.mean((y[observed] - X[observed] @ b[:k]) ** 2))
    return res
