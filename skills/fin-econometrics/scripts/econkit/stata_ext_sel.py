"""Heckman ML/two-step and probit with sample selection.

Likelihoods and the Heckman (1979) two-step VCE follow Methods and formulas in
https://www.stata.com/manuals/rheckman.pdf and
https://www.stata.com/manuals/rheckprobit.pdf. All inference uses normal z tests.
"""

import numpy as np
import pandas as pd
from scipy import integrate, optimize, special, stats

from .stata_ext import ExtError, _coef_block, _get, _store, parse_opts_multi

COMMANDS: set[str] = {"heckman", "heckprobit"}
POST: set[str] = set()

_LOG2PI = np.log(2 * np.pi)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)


def _mills(t):
    return np.exp(-0.5 * t * t - 0.5 * _LOG2PI - special.log_ndtr(t))


def _bvn(a, b, r):
    """Deterministic bivariate normal CDF using Plackett's angle integral.

    Conditional-normal quadrature avoids cancellation in very small negative-
    correlation tail probabilities. Randomized scipy CDF integration would
    introduce noise into both optimization and the observed information.
    """
    a, b, r = np.broadcast_arrays(a, b, r)
    angle = np.arcsin(r)
    theta = angle[:, None] * ((_NODES + 1) / 2)
    sine, cosine = np.sin(theta), np.cos(theta)
    exponent = -(a[:, None] ** 2 - 2 * (a * b)[:, None] * sine
                 + b[:, None] ** 2) / (2 * cosine ** 2)
    base = special.ndtr(a) * special.ndtr(b)
    p = base + angle / (4 * np.pi) * (np.exp(exponent) @ _WEIGHTS)
    for i in np.flatnonzero((p < 1e-10 * base) | (p <= 0)):
        # Integrate over the more restrictive margin; epsabs must not swallow
        # small probabilities, since their logarithms enter the likelihood.
        aa, bb = sorted((a[i], b[i]))
        rr, dd = r[i], np.sqrt(1 - r[i] ** 2)
        p[i] = integrate.quad(
            lambda v: np.exp(-0.5 * v * v - 0.5 * _LOG2PI)
            * special.ndtr((bb - rr * v) / dd),
            -np.inf, aa, epsabs=1e-300, epsrel=1e-9, limit=150)[0]
    return np.maximum(p, np.finfo(float).tiny)


def _information(evaluate, b):
    """Observed negative Hessian, from central differences of analytic scores."""
    h = 1e-5 * np.maximum(1, np.abs(b))
    H = np.empty((len(b), len(b)))
    for j in range(len(b)):
        step = np.zeros(len(b))
        step[j] = h[j]
        H[:, j] = -(evaluate(b + step)[1].sum(axis=0)
                    - evaluate(b - step)[1].sum(axis=0)) / (2 * h[j])
    return (H + H.T) / 2


def _maximize(evaluate, start):
    n = len(evaluate(start)[0])

    def objective(b):
        ll, score = evaluate(b)
        return -ll.sum() / n, -score.sum(axis=0) / n

    fit = optimize.minimize(objective, start, jac=True, method="BFGS",
                            options={"gtol": 1e-8, "maxiter": 250})
    b = fit.x
    # BFGS can stop on precision loss just before its gradient tolerance.
    # Newton polishing uses the same observed information as the reported VCE.
    H = _information(evaluate, b)
    for _ in range(3):
        ll, score = evaluate(b)
        g = score.sum(axis=0)
        if np.max(np.abs(g)) / n < 1e-10:
            break
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError as ex:
            raise ExtError("selection model has singular observed information") from ex
        candidate = b + step
        if evaluate(candidate)[0].sum() < ll.sum() - 1e-9:
            break
        b = candidate
        H = _information(evaluate, b)
    ll, score = evaluate(b)
    if (not np.isfinite(ll).all() or not np.isfinite(H).all()
            or np.max(np.abs(score.sum(axis=0))) / n > 1e-6):
        raise ExtError(f"selection model did not converge: {fit.message}")
    if np.linalg.eigvalsh(H).min() <= 0:
        raise ExtError("selection model is not identified (nonpositive observed information)")
    return b, np.linalg.inv(H), ll, score


def _probit(y, X):
    sign = 2 * y - 1

    def evaluate(b):
        t = sign * (X @ b)
        return special.log_ndtr(t), (sign * _mills(t))[:, None] * X

    return _maximize(evaluate, np.zeros(X.shape[1]))


def _standardize(X, constant=True):
    """Return a conditioned design and T with original coefficients = T @ b."""
    T = np.eye(X.shape[1])
    k = X.shape[1] - int(constant)
    if k:
        scale = X[:, :k].std(axis=0)
        if np.any(scale < 1e-12):
            raise ExtError("constant or collinear regressor in selection model")
        T[np.arange(k), np.arange(k)] = 1 / scale
        if constant:
            T[-1, :k] = -X[:, :k].mean(axis=0) / scale
    return X @ T, T


def _two_step(y, X, Z, selected, gamma, Vp):
    index = Z[selected] @ gamma
    mills = _mills(index)
    delta = mills * (mills + index)
    W = np.column_stack((X, mills))
    if np.linalg.matrix_rank(W) < W.shape[1]:
        raise ExtError("outcome equation with inverse Mills ratio is collinear")
    theta = np.linalg.lstsq(W, y, rcond=None)[0]
    resid = y - W @ theta
    lam = theta[-1]
    sigma = np.sqrt((resid @ resid + lam ** 2 * delta.sum()) / len(y))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ExtError("outcome equation has zero residual variance")
    rho = lam / sigma
    # Stata's default rhosigma truncation preserves lambda = rho * sigma.
    if abs(rho) > 1:
        rho, sigma = np.sign(rho), abs(lam)
    inv = np.linalg.inv(W.T @ W)
    WDZ = W.T @ (delta[:, None] * Z[selected])
    Q = rho ** 2 * WDZ @ Vp @ WDZ.T
    V = sigma ** 2 * inv @ (W.T @ ((1 - rho ** 2 * delta)[:, None] * W) + Q) @ inv
    cross = lam * inv @ WDZ @ Vp
    return theta, V, cross, float(rho), float(sigma)


def _heckman_evaluator(y, X, Z, selected):
    k, m = X.shape[1], Z.shape[1]

    def evaluate(b):
        rho, sigma = np.tanh(b[-2]), np.exp(b[-1])
        d = 1 / np.cosh(b[-2])
        index = Z @ b[k:k + m]
        residual = (y - X @ b[:k]) / sigma
        t = (index[selected] + rho * residual) / d
        hazard = _mills(t)
        ll = special.log_ndtr(-index)
        ll[selected] = special.log_ndtr(t) - 0.5 * residual ** 2 - b[-1] - 0.5 * _LOG2PI
        score = np.zeros((len(Z), len(b)))
        score[selected, :k] = ((residual - rho * hazard / d) / sigma)[:, None] * X
        score[:, k:k + m] = -_mills(-index)[:, None] * Z
        score[selected, k:k + m] = (hazard / d)[:, None] * Z[selected]
        score[selected, -2] = hazard * (residual + rho * index[selected]) / d
        score[selected, -1] = residual ** 2 - 1 - hazard * rho * residual / d
        return ll, score

    return evaluate


def _heckprobit_evaluator(y, X, Z, selected):
    k, m = X.shape[1], Z.shape[1]
    sign = 2 * (y != 0).astype(float) - 1

    def evaluate(b):
        rho = np.tanh(b[-1])
        d = 1 / np.cosh(b[-1])
        index = Z @ b[k:k + m]
        a, v, r = sign * (X @ b[:k]), index[selected], sign * rho
        probability = _bvn(a, v, r)
        logp = np.log(probability)
        da = np.exp(-0.5 * a ** 2 - 0.5 * _LOG2PI
                    + special.log_ndtr((v - r * a) / d) - logp)
        dv = np.exp(-0.5 * v ** 2 - 0.5 * _LOG2PI
                    + special.log_ndtr((a - r * v) / d) - logp)
        dr = np.exp(-(a ** 2 - 2 * r * a * v + v ** 2) / (2 * d ** 2)
                    - _LOG2PI - np.log(d) - logp)
        ll = special.log_ndtr(-index)
        ll[selected] = logp
        score = np.zeros((len(Z), len(b)))
        score[selected, :k] = (sign * da)[:, None] * X
        score[:, k:k + m] = -_mills(-index)[:, None] * Z
        score[selected, k:k + m] = dv[:, None] * Z[selected]
        score[selected, -1] = sign * d ** 2 * dr
        return ll, score

    return evaluate


def _sample(S, p, select, cluster, outcome_constant, selection_constant):
    E = pd.DataFrame(index=S.need_df().index)
    tokens = S.tokens(p["body"])
    if not tokens:
        raise ExtError("outcome dependent variable is required")
    ynames = S.term_columns(tokens[0], E)
    if len(ynames) != 1:
        raise ExtError("specify one outcome dependent variable")
    dep = ynames[0]
    xn = S.design(tokens[1:], E)
    if "=" in select:
        svar, zvars = select.split("=", 1)
        sn = S.term_columns(svar.strip(), E)
        if len(sn) != 1:
            raise ExtError("specify one selection indicator")
        seq = sn[0]
        indicator = E[seq].to_numpy(dtype=float)
    else:
        seq, zvars = "select", select
        indicator = E[dep].notna().to_numpy(dtype=float)
    zn = S.design(S.tokens(zvars), E)
    y = E[dep].to_numpy(dtype=float)
    X = E[xn].to_numpy(dtype=float)
    Z = E[zn].to_numpy(dtype=float)
    # This mask is refined in place below. Pandas Copy-on-Write exposes a
    # read-only NumPy view unless we explicitly request our own writable copy.
    mask = S.mask(p["cond"], p["inrange"]).to_numpy(dtype=bool, copy=True)
    if np.any(mask & ~np.isnan(indicator) & ~np.isin(indicator, [0, 1])):
        raise ExtError("selection indicator must be coded 0/1 (0 = not selected, 1 = selected)")
    selected = indicator == 1
    mask &= np.isfinite(indicator) & np.isfinite(Z).all(axis=1)
    # Stata also drops known-selected rows with missing outcome data from the
    # selection fit: stata.com/support/faqs/statistics/sample-and-heckman-model/.
    mask &= ~selected | (np.isfinite(y) & np.isfinite(X).all(axis=1))
    groups = None
    if cluster:
        frame = S.need_df()
        if cluster not in frame:
            raise ExtError(f"cluster variable not found: {cluster}")
        mask &= frame[cluster].notna().to_numpy() & frame[cluster].ne("").to_numpy()
        groups = frame.loc[mask, cluster].to_numpy()
    selected = selected[mask]
    X, Z, y = X[mask][selected], Z[mask], y[mask][selected]
    if outcome_constant:
        X = np.column_stack((X, np.ones(len(X))))
        xn = xn + ["_cons"]
    if selection_constant:
        Z = np.column_stack((Z, np.ones(len(Z))))
        zn = zn + ["_cons"]
    if len(y) <= X.shape[1] + 1 or len(y) == len(Z):
        raise ExtError("insufficient observations: selected and nonselected observations are required")
    if (np.linalg.matrix_rank(X) < X.shape[1]
            or np.linalg.matrix_rank(Z) < Z.shape[1]):
        raise ExtError("collinear regressors in selection model")
    return dep, seq, xn, zn, y, X, Z, selected, groups


def _estimate(S, c, rest):
    from .stata import split_command, top_split

    p = split_command(rest)
    opts = parse_opts_multi(p["optstr"])
    allowed = [("select", 3), ("twostep", 3), ("vce", 3), ("noconstant", 6), ("mle", 2), ("nolog", 3)]
    for key, _ in opts:
        if not any(full.startswith(key) and len(key) >= minimum for full, minimum in allowed):
            raise ExtError(f"unsupported {c} option: {key}")
    select = _get(opts, "select", 3)
    if not isinstance(select, str):
        raise ExtError("select(selection_indicator = varlist) is required")
    parts = top_split(select, ",")
    subopts = parse_opts_multi(",".join(parts[1:]))
    for key, _ in subopts:
        if not ("noconstant".startswith(key) and len(key) >= 6):
            raise ExtError(f"unsupported select() option: {key}")
    constant = _get(opts, "noconstant", 6) is None
    sconstant = _get(subopts, "noconstant", 6) is None
    twostep = _get(opts, "twostep", 3) is not None
    if twostep and c == "heckprobit":
        raise ExtError("heckprobit does not support twostep")
    if twostep and _get(opts, "mle", 2) is not None:
        raise ExtError("mle and twostep may not be combined")
    if p["weight"]:
        raise ExtError(f"weights are not implemented for {c}")
    vce_arg = _get(opts, "vce", default="conventional" if twostep else "oim")
    vce_tokens = str(vce_arg).lower().split()
    choices = ["conventional"] if twostep else ["oim", "robust", "cluster"]
    vces = [v for v in choices if v.startswith(vce_tokens[0])] if vce_tokens else []
    if len(vces) != 1:
        raise ExtError(f"unsupported vce({vce_arg}) for {'two-step' if twostep else c}")
    vce = vces[0]
    if len(vce_tokens) != (2 if vce == "cluster" else 1):
        raise ExtError("vce(cluster clustvar) requires one cluster variable" if vce == "cluster"
                       else f"invalid vce({vce_arg})")
    # Preserve case in variable names.
    cluster = str(vce_arg).split()[1] if vce == "cluster" else None
    dep, seq, xn, zn, y, X, Z, selected, groups = _sample(
        S, p, parts[0], cluster, constant, sconstant)
    X, Tx = _standardize(X, constant)
    Z, Tz = _standardize(Z, sconstant)
    k, m, n = X.shape[1], Z.shape[1], len(Z)
    gamma, Vp, llp, _ = _probit(selected.astype(float), Z)
    names = [f"{dep}:{v}" for v in xn] + [f"{seq}:{v}" for v in zn]
    transform = np.zeros((k + m + (1 if twostep or c == "heckprobit" else 2),) * 2)
    transform[:k, :k], transform[k:k + m, k:k + m] = Tx, Tz
    transform[k + m:, k + m:] = np.eye(len(transform) - k - m)
    lines = [f"{c} ({'two-step' if twostep else 'maximum likelihood'}): "
             f"selected={int(selected.sum())}; nonselected={int((~selected).sum())}.",
             "选择方程应至少包含一个不进入结果方程的排除性约束变量。"]
    if not (set(zn) - set(xn) - {"_cons"}):
        lines.append("警告：选择方程没有排除性约束变量，识别只依赖函数形式。")
    result = {"N": n, "N_selected": int(selected.sum()), "N_nonselected": int((~selected).sum()),
              "dep": dep, "selection_dep": seq, "vce": vce, "extra_lines": lines}
    if twostep or c == "heckman":
        theta, V2, cross, rho, sigma = _two_step(y, X, Z, selected, gamma, Vp)
    if twostep:
        b = np.r_[theta[:k], gamma, theta[-1]]
        V = np.zeros((len(b), len(b)))
        ix = list(range(k)) + [len(b) - 1]
        V[np.ix_(ix, ix)] = V2
        V[k:k + m, k:k + m] = Vp
        V[np.ix_(ix, range(k, k + m))] = cross
        V[np.ix_(range(k, k + m), ix)] = cross.T
        names.append("/mills:lambda")
        z = theta[-1] / np.sqrt(V2[-1, -1])
        test = {"type": "z", "null": "lambda = 0", "z": float(z),
                "p": float(2 * stats.norm.sf(abs(z)))}
        lines.append(f"rho={rho:.8g}; sigma={sigma:.8g}; lambda=rho*sigma={theta[-1]:.8g}; "
                     f"lambda = 0: z={z:.4f}, p={test['p']:.6g}.")
    else:
        if c == "heckman":
            start = np.r_[theta[:k], gamma, np.arctanh(np.clip(rho, -0.95, 0.95)), np.log(sigma)]
            evaluate = _heckman_evaluator(y, X, Z, selected)
            names += ["/athrho", "/lnsigma"]
        else:
            beta, _, llout, _ = _probit((y != 0).astype(float), X)
            start = np.r_[beta, gamma, 0.0]
            evaluate = _heckprobit_evaluator(y, X, Z, selected)
            names.append("/athrho")
        b, bread, ll, score = _maximize(evaluate, start)
        V = bread
        if vce == "robust":
            # [U] 20: ML robust uses N/(N-1), clustered ML uses G/(G-1).
            V = (n / (n - 1)) * bread @ (score.T @ score) @ bread
        elif vce == "cluster":
            codes, labels = pd.factorize(groups)
            G = len(labels)
            if G < 2:
                raise ExtError("cluster VCE requires at least two clusters")
            sums = np.zeros((G, len(b)))
            np.add.at(sums, codes, score)
            V = (G / (G - 1)) * bread @ (sums.T @ sums) @ bread
            result.update({"N_clust": G, "n_clusters": [G], "cluster": [cluster]})
        ri = k + m
        rho = float(np.tanh(b[ri]))
        if c == "heckman":
            sigma = float(np.exp(b[-1]))
        if vce == "oim":
            if c == "heckman":
                residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
                null_sigma = np.sqrt(residual @ residual / len(y))
                null_ll = llp.sum() + (-np.log(null_sigma) - 0.5 * _LOG2PI
                                      - 0.5 * (residual / null_sigma) ** 2).sum()
            else:
                null_ll = llp.sum() + llout.sum()
            statistic = max(0.0, float(2 * (ll.sum() - null_ll)))
            kind = "LR"
        else:
            statistic = float(b[ri] ** 2 / V[ri, ri])
            kind = "Wald"
        test = {"type": kind, "null": "rho = 0", "chi2": statistic, "df": 1,
                "p": float(stats.chi2.sf(statistic, 1))}
        lines.append(f"rho={rho:.8g}; {kind} test (rho = 0): chi2(1)={statistic:.4f}, p={test['p']:.6g}.")
        result.update({"ll": float(ll.sum()), "converged": True})
        if c == "heckman":
            lines.append(f"sigma={sigma:.8g}; lambda=rho*sigma={rho * sigma:.8g}.")
    b, V = transform @ b, transform @ V @ transform.T
    V = (V + V.T) / 2
    result.update({"names": names, "coefs": _coef_block(names, b, V), "vcov": V.tolist(),
                   "rho": rho, "selection_test": test, "method": "twostep" if twostep else "ml"})
    if c == "heckman":
        result.update({"sigma": sigma, "lambda": rho * sigma})
    return result


def dispatch(S, ln, c, rest, line, eststo_name):
    try:
        result = _estimate(S, c, rest)
    except ExtError as ex:
        from .stata import StataError
        raise StataError(str(ex)) from ex
    _store(S, result, ln, c, line, eststo_name)
