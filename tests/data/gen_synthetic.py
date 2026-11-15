"""Deterministic synthetic datasets for the batch-3 regression cases (time series, sample selection, panel GLS).

Run once: `python tests/data/gen_synthetic.py`. Writes tests/data/{ts,sel,gls}/*.csv. The goldens in tests/golden/
were produced by Stata from exactly these files, so do not regenerate them without regenerating the goldens.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def ts(rng):
    T = 400
    t = np.arange(1, T + 1)
    x = rng.normal(size=T).cumsum() * 0.1 + rng.normal(size=T)
    e = rng.normal(size=T)
    y = np.zeros(T)                      # ARMA(1,1) with exogenous x
    for i in range(1, T):
        y[i] = 0.5 + 0.6 * y[i - 1] + 0.8 * x[i] + e[i] + 0.3 * e[i - 1]
    lvl = (0.05 + rng.normal(size=T)).cumsum()   # I(1) series for arima(1,1,0)
    y1, y2 = np.zeros(T), np.zeros(T)    # VAR(2)
    u = rng.multivariate_normal([0, 0], [[1, .4], [.4, 1]], size=T)
    for i in range(2, T):
        y1[i] = 0.2 + 0.5 * y1[i - 1] + 0.1 * y2[i - 1] - 0.2 * y1[i - 2] + u[i, 0]
        y2[i] = -0.1 + 0.3 * y1[i - 1] + 0.4 * y2[i - 1] + 0.1 * y2[i - 2] + u[i, 1]
    r, h = np.zeros(T), np.ones(T)       # GARCH(1,1) returns with mean on x
    z = rng.normal(size=T)
    for i in range(1, T):
        h[i] = 0.1 + 0.15 * (r[i - 1] - 0.2 * x[i - 1]) ** 2 + 0.75 * h[i - 1]
        r[i] = 0.2 * x[i] + np.sqrt(h[i]) * z[i]
    v = np.zeros(T)                      # AR(1) errors for prais
    w = rng.normal(size=T)
    for i in range(1, T):
        v[i] = 0.7 * v[i - 1] + w[i]
    yp = 1.0 + 0.5 * x + v
    return pd.DataFrame({"t": t, "y": y, "x": x, "lvl": lvl, "y1": y1, "y2": y2, "r": r, "yp": yp})


def sel(rng):
    n = 2000
    educ = rng.integers(8, 19, n).astype(float)
    age = rng.integers(20, 61, n).astype(float)
    married = rng.integers(0, 2, n).astype(float)
    z = rng.normal(size=n)
    cluster = rng.integers(1, 51, n)
    err = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], size=n)
    s_star = -2.0 + 0.1 * educ + 0.02 * age + 0.8 * z + 0.4 * married + err[:, 0]
    s = (s_star > 0).astype(int)
    w = 1.0 + 0.08 * educ + 0.01 * age + 0.6 * err[:, 1]
    w = np.where(s == 1, w, np.nan)
    return pd.DataFrame({"w": w, "s": s, "educ": educ, "age": age, "married": married, "z": z, "cid": cluster})


def gls(rng):
    N, T = 10, 25                        # T > N so panels(correlated) is estimable
    rows = []
    sig = rng.uniform(0.5, 2.0, N)
    rho = rng.uniform(0.2, 0.7, N)
    common = rng.normal(size=T)
    for i in range(N):
        e = np.zeros(T)
        eta = rng.normal(size=T) * sig[i] + 0.5 * common
        for t in range(T):
            e[t] = (rho[i] * e[t - 1] if t else 0) + eta[t]
        x1 = rng.normal(size=T) + i * 0.1
        x2 = rng.normal(size=T)
        y = 2.0 + 1.0 * x1 - 0.5 * x2 + e
        rows += [{"id": i + 1, "year": 2000 + t, "y": y[t], "x1": x1[t], "x2": x2[t]} for t in range(T)]
    return pd.DataFrame(rows)


def iv(rng):
    n, G = 3000, 120
    g = rng.integers(1, G + 1, n)
    cg = rng.normal(size=G + 1)[g]          # cluster shock
    z1, z2, z3 = rng.normal(size=(3, n))
    w = rng.normal(size=n)
    u = rng.normal(size=n) + 0.8 * cg
    v1 = 0.6 * u + rng.normal(size=n)
    v2 = 0.4 * u + rng.normal(size=n)
    x1 = 0.25 * z1 + 0.15 * z2 + 0.3 * w + v1        # deliberately weak-ish first stage
    x2 = 0.20 * z2 + 0.20 * z3 - 0.2 * w + v2
    y = 1.0 + 0.5 * x1 - 0.7 * x2 + 0.4 * w + u * (1 + 0.5 * np.abs(z1))
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "w": w, "z1": z1, "z2": z2, "z3": z3, "g": g})


def main():
    rng = np.random.default_rng(20261115)
    for name, fn in (("ts", ts), ("sel", sel), ("gls", gls), ("iv", iv)):
        d = HERE / name
        d.mkdir(exist_ok=True)
        fn(rng).to_csv(d / f"{name}.csv", index=False, float_format="%.10g")
        print("wrote", d / f"{name}.csv")
    (HERE / "gls" / "ts.csv").write_bytes((HERE / "ts" / "ts.csv").read_bytes())   # prais lines in gls_models.do


if __name__ == "__main__":
    main()
