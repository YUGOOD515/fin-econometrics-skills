"""Extra Stata estimators for the do-file engine: newey, qreg, tobit, ologit/oprobit, mlogit,
clogit/xtlogit-fe, and psmatch2 (approximate). Inputs are clean numpy arrays; outputs follow the
stata_estimates.json schema (coefs dict of {coef, se, t, p, ci_low, ci_high})."""
import numpy as np
import pandas as pd
from scipy import stats, optimize, special, linalg
from scipy import sparse


def _rows(names, b, se, df_r=None):
    b, se = np.asarray(b, float), np.asarray(se, float)
    t = b / se
    if df_r:
        p = 2 * stats.t.sf(np.abs(t), df_r); c = stats.t.ppf(.975, df_r)
    else:
        p = 2 * stats.norm.sf(np.abs(t)); c = 1.959963984540054
    return {n: {"coef": b[i], "se": se[i], "t": t[i], "p": p[i], "ci_low": b[i] - c * se[i], "ci_high": b[i] + c * se[i]}
            for i, n in enumerate(names)}


def _sandwich(Hinv, S, vce, cl=None):
    N = S.shape[0]
    if vce == "robust":
        return Hinv @ (S.T @ S) @ Hinv * N / (N - 1)
    if vce == "cluster":
        codes = pd.factorize(cl)[0]; G = codes.max() + 1
        Sg = np.zeros((G, S.shape[1])); np.add.at(Sg, codes, S)
        return Hinv @ (Sg.T @ Sg) @ Hinv * G / (G - 1)
    return Hinv


def num_hess(f, x, eps=1e-5):
    k = len(x); H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k); ei[i] = eps; ej[j] = eps
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * eps * eps)
    return H


def num_score_obs(fobs, x, eps=1e-6):
    cols = []
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = eps
        cols.append((fobs(x + e) - fobs(x - e)) / (2 * eps))
    return np.column_stack(cols)


def newey(y, X, names, order, lags, groups=None):
    """Stata newey: OLS + Bartlett HAC, scaled N/(N-K); t with N-K df. Lags within panels if groups given."""
    g = np.zeros(len(y)) if groups is None else pd.factorize(groups)[0]
    o = np.lexsort((order, g)); y, X, g, tt = y[o], X[o], g[o], np.asarray(order, float)[o]
    N, K = X.shape
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    U = X * e[:, None]; S = U.T @ U
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        ok = (g[l:] == g[:-l]) & (np.abs(tt[l:] - tt[:-l] - l) < 1e-9 if groups is not None else True)
        G = (U[l:] * np.asarray(ok, float).reshape(-1, 1)).T @ U[:-l]; S += w * (G + G.T)
    V = XtXi @ S @ XtXi * N / (N - K)
    return {"estimator": "newey", "N": N, "coefs": _rows(names, b, np.sqrt(np.diag(V)), N - K), "names": names,
            "vce": f"newey(lag {lags})", "df_r": N - K, "vcov": V.tolist(), "_b": b}


def _qreg_lp(y, X, q):
    """Exact quantile-regression solution (linear program: min q*u+ + (1-q)*u-  s.t.  Xb + u+ - u- = y)."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack, identity
    N, K = X.shape
    c = np.r_[np.zeros(K), np.full(N, q), np.full(N, 1 - q)]
    A = hstack([csr_matrix(X), identity(N, format="csr"), -identity(N, format="csr")], format="csr")
    r = linprog(c, A_eq=A, b_eq=y, bounds=[(None, None)] * K + [(0, None)] * (2 * N), method="highs")
    if r.status != 0:
        raise RuntimeError(f"qreg linear program failed: {r.message}")
    return r.x[:K]


def qreg(y, X, names, q=0.5, vce="iid"):
    """Stata qreg. Coefficients: exact LP optimum. Default vce(iid): Stata's 'fitted' sparsity estimate,
    s = xbar'(b(q+h) - b(q-h)) / 2h with the Hall-Sheather bandwidth, V = q(1-q) s^2 (X'X)^-1
    (verified on grilic.csv at q = .25 and .5). vce(robust) uses statsmodels' kernel sandwich."""
    from scipy import stats as st
    y, X = np.asarray(y, float), np.asarray(X, float)
    N, K = X.shape
    b = _qreg_lp(y, X, q)
    note = ("median/quantile regression can have several optimal solutions; when it does, Stata may report a "
            "different vertex with the same objective value")
    if vce == "robust":
        import statsmodels.api as sm
        r = sm.QuantReg(y, X).fit(q=q, vcov="robust", max_iter=5000)
        V = np.asarray(r.cov_params())
        note += "; vce(robust) SEs use statsmodels' kernel sandwich and may differ from Stata in the 3rd digit"
    else:
        z = st.norm.ppf(0.975); x = st.norm.ppf(q)
        h = N ** (-1 / 3) * z ** (2 / 3) * ((1.5 * st.norm.pdf(x) ** 2) / (2 * x ** 2 + 1)) ** (1 / 3)
        bh, bl = _qreg_lp(y, X, min(q + h, 1 - 1e-6)), _qreg_lp(y, X, max(q - h, 1e-6))
        s = float(X.mean(0) @ (bh - bl)) / (2 * h)
        V = q * (1 - q) * s ** 2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return {"estimator": "qreg", "quantile": q, "N": N, "coefs": _rows(names, b, se, N - K), "names": names,
            "vce": vce, "df_r": N - K, "vcov": V.tolist(), "_b": b, "note": note}


def _normal_tail(a):
    """log Phi(a), its inverse Mills ratio, and -d Mills(a)/da."""
    lp = special.log_ndtr(a)
    lam = np.exp(-.5 * a * a - .5 * np.log(2 * np.pi) - lp)
    # erfcx avoids subtracting two large log probabilities in the far tail.
    neg = a < -8
    lam[neg] = np.sqrt(2 / np.pi) / special.erfcx(-a[neg] / np.sqrt(2))
    return lp, lam, lam * (lam + a)


class _TobitLikelihood:
    """Analytic derivatives in (beta, log sigma), also used for robust VCE."""

    def __init__(self, y, X, ll=None, ul=None):
        self.y, self.X = np.asarray(y, float), np.asarray(X, float)
        # Indicator-heavy designs have only a few nonzeros per observation.
        # Keep matrix products sparse; constructing all dummy cross-products as
        # dense N x K arrays needlessly dominates the analytic Hessian.
        self.product_X = (sparse.csr_matrix(self.X) if np.count_nonzero(self.X) < .2 * self.X.size
                          else self.X)
        if ll is not None and ul is not None and ll >= ul:
            raise ValueError("tobit: ll must be smaller than ul")
        self.left = self.y <= ll if ll is not None else np.zeros(len(y), bool)
        self.right = self.y >= ul if ul is not None else np.zeros(len(y), bool)
        self.mid = ~(self.left | self.right)
        self.side = np.where(self.left, 1., -1.)
        self.bound = self.y.copy()
        self.bound[self.left] = ll
        self.bound[self.right] = ul

    def factors(self, th):
        s = np.exp(th[-1]); xb = self.X @ th[:-1]
        z = (self.y - xb) / s
        logp = -.5 * z * z - .5 * np.log(2 * np.pi) - th[-1]
        gb, gs = z / s, z * z - 1
        hbb = np.full(len(z), -1 / s ** 2)
        hbs, hss = -2 * z / s, -2 * z * z
        cens = ~self.mid
        a = self.side[cens] * (self.bound[cens] - xb[cens]) / s
        lp, lam, w = _normal_tail(a)
        logp[cens] = lp
        gb[cens] = -self.side[cens] * lam / s
        gs[cens] = -a * lam
        hbb[cens] = -w / s ** 2
        hbs[cens] = self.side[cens] * (lam - a * w) / s
        hss[cens] = a * lam - a * a * w
        return logp, gb, gs, hbb, hbs, hss

    def loglike(self, th):
        return self.factors(th)[0].sum()

    def score_obs(self, th):
        _, gb, gs, *_ = self.factors(th)
        return np.column_stack([self.X * gb[:, None], gs])

    def score(self, th):
        _, gb, gs, *_ = self.factors(th)
        return np.r_[self.X.T @ gb, gs.sum()]

    def hessian(self, th):
        _, _, _, hbb, hbs, hss = self.factors(th)
        return _block_hessian(self.product_X, hbb, hbs, hss.sum())

    def precision_eval(self, th, deriv=True):
        """Concave parameterization (beta/sigma, 1/sigma), sigma > 0."""
        tau = th[-1]
        if tau <= 0 or not np.isfinite(tau):
            return (-np.inf, None, None)
        z = self.y * tau - self.product_X @ th[:-1]
        lp = -.5 * z * z - .5 * np.log(2 * np.pi) + np.log(tau)
        gb = z.copy(); w = np.ones(len(z)); cens = ~self.mid
        a = self.side[cens] * (self.bound[cens] * tau - (self.y * tau - z)[cens])
        lp[cens], lam, w[cens] = _normal_tail(a)
        if not deriv:
            return lp.sum(), None, None
        gb[cens] = -self.side[cens] * lam
        g = np.r_[self.product_X.T @ gb, self.mid.sum() / tau - self.bound @ gb]
        H = _block_hessian(self.product_X, -w, w * self.bound,
                           -w @ (self.bound ** 2) - self.mid.sum() / tau ** 2)
        return lp.sum(), g, H


def _block_hessian(X, weights, cross, last):
    K = X.shape[1]
    H = np.empty((K + 1, K + 1))
    if sparse.issparse(X):
        H[:K, :K] = (X.T @ X.multiply(weights[:, None])).toarray()
    else:
        H[:K, :K] = X.T @ (X * weights[:, None])
    H[:K, K] = X.T @ cross
    H[K, :K] = H[:K, K]
    H[K, K] = last
    return H


def tobit(y, X, names, ll=None, ul=None, vce="iid", cl=None):
    """Censored-normal MLE with analytic Newton steps and observed-information VCE."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    N, K = X.shape
    m = _TobitLikelihood(y, X, ll, ul)
    if not m.mid.any():
        raise ValueError("tobit: no uncensored observations")
    # Scaling improves conditioning with continuous controls and hundreds of dummies.
    scale = np.sqrt(np.mean(X * X, axis=0)); scale[scale == 0] = 1
    Z = X / scale
    fit = _TobitLikelihood(y, Z, ll, ul)
    gram = fit.product_X.T @ fit.product_X
    if sparse.issparse(gram):
        gram = gram.toarray()
    b0 = linalg.solve(gram, fit.product_X.T @ y, assume_a="pos")
    sig = max(float(np.std(y - Z @ b0)), 1e-8)
    th = np.r_[b0 / sig, 1 / sig]
    for _ in range(100):
        f0, g, H = fit.precision_eval(th)
        step = linalg.solve(-H, g, assume_a="pos")
        # Newton decrement is invariant to variable units and detects roundoff stalls.
        if g @ step < 1e-12:
            break
        t = min(1., -.99 * th[-1] / step[-1]) if step[-1] < 0 else 1.
        while t > 1e-10:
            f1 = fit.precision_eval(th + t * step, deriv=False)[0]
            if np.isfinite(f1) and f1 >= f0 + min(1e-4 * t * (g @ step), 1e-8):
                break
            t /= 2
        if t <= 1e-10:
            raise RuntimeError("tobit: likelihood line search did not converge")
        th += t * step
    else:
        raise RuntimeError("tobit: maximum iterations reached")
    sig = 1 / th[-1]
    b = th[:K] * sig / scale
    th = np.r_[b * scale, np.log(sig)]
    f0 = fit.loglike(th)
    # Covariance for (beta, sigma): delta method from (beta, log sigma).
    Jm = np.diag(np.r_[1 / scale, sig])
    Hinv = linalg.inv(-fit.hessian(th))
    V0 = Hinv if vce == "iid" else _sandwich(Hinv, fit.score_obs(th), vce, cl)
    V = Jm @ V0 @ Jm.T
    nm = names + ["sigma"]
    return {"estimator": "tobit", "N": N, "N_lc": int(m.left.sum()), "N_rc": int(m.right.sum()),
            "coefs": _rows(nm, np.r_[b, sig], np.sqrt(np.diag(V)), N - K), "names": nm, "vce": vce, "df_r": N - K,
            "ll": float(f0), "vcov": V.tolist(), "_b": b}


class _OrderedLikelihood:
    """Ordered logit/probit derivatives, including transformed cutpoints."""

    def __init__(self, y, X, distr):
        self.y = np.unique(y, return_inverse=True)[1]
        self.X = np.asarray(X, float)
        self.K, self.J = X.shape[1], len(np.unique(y)) - 1
        self.distr = distr

    def evaluate(self, th, hessian=True):
        K, J, X, y = self.K, self.J, self.X, self.y
        inc = np.r_[th[K], np.exp(th[K + 1:])]
        cuts = np.r_[-np.inf, np.cumsum(inc), np.inf]
        xb = X @ th[:K]; lo, hi = cuts[y] - xb, cuts[y + 1] - xb
        if self.distr == "logit":
            lcdf = lambda z: -np.logaddexp(0, -z)
            logpdf = lambda z: -np.logaddexp(0, -z) - np.logaddexp(0, z)
            slope = lambda z: 1 - 2 * special.expit(z)
        else:
            lcdf = special.log_ndtr
            logpdf = lambda z: -.5 * z * z - .5 * np.log(2 * np.pi)
            slope = lambda z: -np.where(np.isfinite(z), z, 0.)
        # Subtract survival probabilities in the positive tail to avoid cancellation.
        a, b = np.where(lo > 0, -hi, lo), np.where(lo > 0, -lo, hi)
        lb = lcdf(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = lb + np.log(-np.expm1(lcdf(a) - lb))
        fl, fu = np.exp(logpdf(lo) - logp), np.exp(logpdf(hi) - logp)
        dl, du = fl * slope(lo), fu * slope(hi)
        gx = fl - fu
        gc = np.zeros((len(y), J)); hc = np.zeros((J, J)); cross = np.zeros_like(gc)
        rows = np.arange(len(y)); low, high = y > 0, y < J
        gc[rows[low], y[low] - 1] = -fl[low]
        gc[rows[high], y[high]] = fu[high]
        Jac = np.tril(np.ones((J, J))) * np.r_[1., inc[1:]]
        S = np.column_stack([X * gx[:, None], gc @ Jac])
        if not hessian:
            return logp.sum(), S, None
        cross[rows[low], y[low] - 1] = (dl + gx * fl)[low]
        cross[rows[high], y[high]] = (-du - gx * fu)[high]
        np.add.at(hc, (y[low] - 1, y[low] - 1), (-dl - fl * fl)[low])
        np.add.at(hc, (y[high], y[high]), (du - fu * fu)[high])
        both = low & high
        np.add.at(hc, (y[both] - 1, y[both]), (fl * fu)[both])
        np.add.at(hc, (y[both], y[both] - 1), (fl * fu)[both])
        H = np.empty((K + J, K + J))
        H[:K, :K] = X.T @ (X * (du - dl - gx * gx)[:, None])
        H[:K, K:] = X.T @ cross @ Jac
        H[K:, :K] = H[:K, K:].T
        H[K:, K:] = Jac.T @ hc @ Jac
        # Second derivative of each exponential cutpoint increment.
        H[K:, K:] += np.diag(np.r_[0., inc[1:] * np.cumsum(gc.sum(0)[::-1])[::-1][1:]])
        return logp.sum(), S, H


def ordered(y, X, names, distr="logit", vce="iid", cl=None):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    m = OrderedModel(y, X, distr=distr)
    analytic = _OrderedLikelihood(y, X, distr)
    # OrderedModel otherwise differences its likelihood once per parameter for
    # scores and O(K^2) times for the covariance matrix.
    cache = {}
    def evaluate(p):
        if "params" not in cache or not np.array_equal(cache["params"], p):
            cache["params"] = np.array(p, copy=True)
            cache["value"] = analytic.evaluate(p, hessian=False)
        return cache["value"]
    m.loglike = lambda p: evaluate(p)[0]
    m.score_obs = lambda p: evaluate(p)[1]
    m.score = lambda p: evaluate(p)[1].sum(0)
    m.hessian = lambda p: analytic.evaluate(p)[2]
    r = m.fit(method="bfgs", disp=0, maxiter=2000, gtol=1e-9)
    r = m.fit(start_params=r.params, method="newton", disp=0, maxiter=200) if not r.mle_retvals.get("converged", True) else r
    p = np.asarray(r.params); K = X.shape[1]; J = len(p) - K
    cut = np.r_[p[K], p[K] + np.cumsum(np.exp(p[K + 1:]))]
    Jac = np.zeros((K + J, K + J)); Jac[:K, :K] = np.eye(K)
    for j in range(J):
        Jac[K + j, K] = 1
        for i in range(1, j + 1):
            Jac[K + j, K + i] = np.exp(p[K + i])
    Hinv = np.linalg.inv(-m.hessian(p))
    V0 = Hinv if vce == "iid" else _sandwich(Hinv, m.score_obs(p), vce, cl)
    V = Jac @ V0 @ Jac.T
    nm = names + [f"cut{j + 1}" for j in range(J)]
    return {"estimator": "o" + distr, "N": len(y), "coefs": _rows(nm, np.r_[p[:K], cut], np.sqrt(np.diag(V))),
            "names": nm, "vce": vce, "pseudo_r2": float(r.prsquared), "ll": float(r.llf), "vcov": V.tolist(), "_b": p[:K]}


def mlogit(y, X, names, base=None, vce="iid", cl=None):
    import statsmodels.api as sm
    vals, cnt = np.unique(y, return_counts=True)
    base = vals[np.argmax(cnt)] if base is None else base  # Stata default: most frequent outcome
    order = [base] + [v for v in vals if v != base]
    yy = np.array([order.index(v) for v in y])
    m = sm.MNLogit(yy, X); r = m.fit(disp=0, method="newton", maxiter=200)
    P = np.asarray(r.params)  # K x (J-1)
    flat = P.T.ravel()
    Hinv = np.linalg.inv(-m.hessian(flat))
    S = m.score_obs(flat)
    V = Hinv if vce == "iid" else _sandwich(Hinv, S, vce, cl)
    se = np.sqrt(np.diag(V))
    nm = [f"{_lab(order[j + 1])}:{n}" for j in range(P.shape[1]) for n in names]
    return {"estimator": "mlogit", "base_outcome": _lab(base), "N": len(y), "coefs": _rows(nm, flat, se), "names": nm,
            "vce": vce, "pseudo_r2": float(r.prsquared), "ll": float(r.llf), "vcov": V.tolist()}


def _lab(v):
    f = float(v)
    return str(int(f)) if f.is_integer() else str(v)


def clogit(y, X, names, groups, vce="iid"):
    from statsmodels.discrete.conditional_models import ConditionalLogit
    g = pd.Series(groups); yy = pd.Series(y)
    var = yy.groupby(g.values).transform(lambda s: s.nunique() > 1).values.astype(bool)
    y, X, groups = y[var], X[var], np.asarray(groups)[var]
    keep = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0 and not np.allclose(pd.Series(X[:, j]).groupby(groups).transform("std").fillna(0), 0)]
    X = X[:, keep]; names = [names[j] for j in keep]
    m = ConditionalLogit(y, X, groups=groups)
    data = [(np.asarray(yy), xx) for yy, xx in zip(m._endog_grp, m._exog_grp)]
    def objective(p):
        ll, scores, _ = _conditional_eval(data, p)
        return -ll, -scores.sum(0)
    r = optimize.minimize(objective, np.zeros(X.shape[1]), jac=True, method="BFGS",
                          options={"maxiter": 1000, "gtol": 1e-8})
    ll, scores, H = _conditional_eval(data, r.x, hessian=True)
    if not r.success and np.max(np.abs(scores.sum(0))) > 1e-5:
        raise RuntimeError(f"clogit: {r.message}")
    Hinv = linalg.inv(-H)
    # The independent likelihood units are strata; both robust and cluster
    # (on the strata) use their aggregate scores, without fitting a second time.
    V = _sandwich(Hinv, scores, "robust") if vce in ("robust", "cluster") else Hinv
    return {"estimator": "clogit", "N": int(len(y)), "N_g": int(len(np.unique(groups))), "coefs": _rows(names, r.x, np.sqrt(np.diag(V))),
            "names": names, "vce": vce, "ll": float(ll), "vcov": V.tolist(), "_b": r.x,
            "note": "groups with no outcome variation dropped (as Stata)"}


def _conditional_eval(data, params, hessian=False):
    """Exact conditional-logit likelihood via log-space subset moments.

    The Hessian is minus the covariance of the selected covariate sum. The
    recursion propagates that covariance directly, instead of differencing K
    expensive group scores. Complementing large subsets reduces the work.
    """
    K = len(params); scores = []; ll = 0.; H = np.zeros((K, K))
    for y, X in data:
        count = int(np.sum(y))
        if count > len(y) // 2:
            y, X, count = 1 - y, -X, len(y) - count
        logs = np.full(count + 1, -np.inf); logs[0] = 0
        means = np.zeros((count + 1, K))
        cov = np.zeros((count + 1, K, K)) if hessian else None
        for i, (x, eta) in enumerate(zip(X, X @ params)):
            n = min(i + 1, count)
            total = np.logaddexp(logs[1:n + 1], eta + logs[:n])
            prob = np.exp(eta + logs[:n] - total)
            delta = means[:n] + x - means[1:n + 1]
            if hessian:
                cov[1:n + 1] = ((1 - prob[:, None, None]) * cov[1:n + 1]
                                + prob[:, None, None] * cov[:n]
                                + np.einsum("i,ij,ik->ijk", prob * (1 - prob), delta, delta))
            means[1:n + 1] += prob[:, None] * delta
            logs[1:n + 1] = total
        observed = y @ X
        ll += observed @ params - logs[count]
        scores.append(observed - means[count])
        if hessian:
            H -= cov[count]
    return ll, np.asarray(scores), H


def _logit_sample(y, X, constant=True):
    """Drop observations perfectly predicted by an indicator, as Stata logit does."""
    keep = np.ones(len(y), bool)
    binary = np.flatnonzero(np.all((X == 0) | (X == 1), axis=0))
    while True:
        drop = np.zeros(len(y), bool)
        for j in binary:
            for value in ((0, 1) if constant else (1,)):
                subset = keep & (X[:, j] == value)
                if subset.any() and np.all(y[subset] == y[subset][0]):
                    drop |= subset
        if not drop.any():
            return keep
        keep &= ~drop
        if not keep.any() or np.unique(y[keep]).size < 2:
            raise ValueError("logit: outcome is completely determined by the predictors")


def _logit_margins(params, X, V, names):
    """Average dydx and delta-method SE without an N x K x K difference tensor."""
    prob = special.expit(X @ params)
    density = prob * (1 - prob)
    mean = density.mean()
    gradient = X.T @ (density * (1 - 2 * prob)) / len(X)
    jac = mean * np.eye(len(params)) + np.outer(params, gradient)
    se = np.sqrt(np.maximum(np.einsum("ij,ij->i", jac @ V, jac), 0))
    return {name: {"dydx": float(params[j] * mean), "se": float(se[j])}
            for j, name in enumerate(names) if name != "_cons"}


def _nearest_indices(distance, k, ties):
    """Select neighbours in stable input order without sorting every control."""
    k = min(k, len(distance))
    if k == 1 and not ties:
        return np.array([np.argmin(distance)])
    cutoff = np.partition(distance, k - 1)[k - 1]
    if ties:
        return np.flatnonzero(distance <= cutoff + 1e-15)
    candidates = np.flatnonzero(distance <= cutoff)
    return candidates[np.argsort(distance[candidates], kind="stable")[:k]]


def psmatch2(treat, X, names, outcome=None, model="probit", k=1, caliper=None, common=False, replace=True, ties=False):
    """Nearest-neighbour propensity-score matching (psmatch2-like). Returns (estimate, generated columns)."""
    import statsmodels.api as sm
    Xc = np.column_stack([X, np.ones(len(X))])
    m = (sm.Probit if model == "probit" else sm.Logit)(treat, Xc).fit(disp=0, method="newton", maxiter=200)
    ps = m.predict(Xc)
    N = len(treat); T = treat == 1; C = ~T
    support = np.ones(N, bool)
    if common:
        lo, hi = ps[C].min(), ps[C].max()
        support[T] = (ps[T] >= lo) & (ps[T] <= hi)
    weight = np.full(N, np.nan); n1 = np.full(N, np.nan); pdif = np.full(N, np.nan)
    cidx = np.where(C)[0]; cps = ps[cidx]; used = np.zeros(len(cidx), bool)
    for i in np.where(T & support)[0]:
        d = np.abs(cps - ps[i])
        if not replace:
            d = np.where(used, np.inf, d)
        if not np.isfinite(d).any():
            continue
        sel = _nearest_indices(d, k, ties)
        if caliper is not None:
            sel = sel[d[sel] <= caliper]
        if len(sel) == 0:
            continue
        weight[i] = 1.0; n1[i] = cidx[sel[0]]; pdif[i] = d[sel[0]]
        for s in sel:
            weight[cidx[s]] = (0 if np.isnan(weight[cidx[s]]) else weight[cidx[s]]) + 1.0 / len(sel)
            used[s] = True
    out = {"estimator": "psmatch2", "N": int(np.sum(~np.isnan(weight))), "N_treated_matched": int(np.sum(T & ~np.isnan(weight))),
           "N_controls_used": int(np.sum(C & ~np.isnan(weight))), "pscore_model": model,
           "coefs": _rows(names + ["_cons"], m.params, m.bse), "names": names + ["_cons"], "vce": "iid",
           "pseudo_r2": float(m.prsquared),
           "note": "psmatch2 reimplementation: matches depend on sort order/ties; Stata breaks ties by the current (often random) sort order, so matched-sample N can differ slightly"}
    if outcome is not None:
        yt = outcome[T & ~np.isnan(weight)]
        wc = weight[C & ~np.isnan(weight)]; yc = outcome[C & ~np.isnan(weight)]
        att = yt.mean() - (wc * yc).sum() / wc.sum()
        out["ATT"] = float(att); out["unmatched_diff"] = float(outcome[T].mean() - outcome[C].mean())
    cols = {"_pscore": ps, "_treated": T.astype(float), "_support": support.astype(float), "_weight": weight,
            "_n1": n1, "_pdif": pdif}
    return out, cols
