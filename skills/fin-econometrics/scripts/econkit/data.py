import os, re
import numpy as np
import pandas as pd
from .common import fail

LAG_RE = re.compile(r"^(L|D|F)(\d*)\.(.+)$")


def load(path, sheet=None):
    if not os.path.exists(path):
        fail(f"file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".tsv", ".txt"):
        df = pd.read_csv(path, sep="\t")
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=sheet or 0)
    elif ext == ".dta":
        df = pd.read_stata(path, convert_categoricals=False)
        try:
            with pd.io.stata.StataReader(path) as rd:
                df.attrs["labels"] = {k: v for k, v in rd.variable_labels().items() if v}
        except Exception:
            pass
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext == ".json":
        df = pd.read_json(path)
    else:
        fail(f"unsupported file type: {ext}")
    labs = df.attrs.get("labels", {})
    df.columns = [str(c).strip() for c in df.columns]
    df.attrs["labels"] = labs
    return df


def save(df, path):
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if ext == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def _sorted(df, time=None, entity=None):
    keys = [k for k in (entity, time) if k]
    return df.sort_values(keys).reset_index(drop=True) if keys else df


COMBO_RE = re.compile(r"^((?:[LDF]\d*)+)\.(.+)$")


def _op_series(df, n, time, entity):
    """Series for a column or an operator expression: L.x, L2.x, D.x, F.x and combinations
    (Stata LD.x = L.D.x, D.L.x, L2D.x ...). Operators are applied right to left within each entity."""
    if n in df.columns:
        return df[n]
    m = COMBO_RE.match(n)
    if not m:
        fail(f"unknown variable: {n}", available=list(df.columns))
    ops = re.findall(r"([LDF])(\d*)", m.group(1))
    rest = m.group(2)
    if len(ops) > 1:  # LD.x -> L.(D.x)
        op, k = ops[0]
        inner = "".join(o + kk for o, kk in ops[1:]) + "." + rest
        s = _op_series(df, inner, time, entity)
    else:
        op, k = ops[0]
        s = _op_series(df, rest, time, entity)  # also handles D.L.x
    if not time:
        fail(f"operator {n} requires --time")
    k = int(k or 1)
    g = s.groupby(df[entity]) if entity else s
    if op == "L":
        return g.shift(k)
    if op == "F":
        return g.shift(-k)
    return s - g.shift(k)


def resolve(df, names, time=None, entity=None):
    """Return DataFrame with requested columns. Supports Stata-like operators
    L.x / L2.x (lag), D.x (first difference), F.x (lead) and combinations (LD.x, D.L.x). Requires --time."""
    out = {}
    for n in names:
        if n not in df.columns and not COMBO_RE.match(n):
            fail(f"unknown variable: {n}", available=list(df.columns))
        out[n] = _op_series(df, n, time, entity)
    return pd.DataFrame(out, index=df.index)


def prepare(df, y, x, extra=(), time=None, entity=None, query=None):
    """Sort, filter, resolve and listwise-delete. Returns (frame, info)."""
    if query:
        df = df.query(query)
    df = _sorted(df, time, entity)
    cols = list(dict.fromkeys([c for c in [y, *x, *extra] if c]))
    data = resolve(df, cols, time, entity)
    for k in (time, entity):
        if k and k not in data:
            data[k] = df[k]
    n0 = len(data)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return data, {"n_input": n0, "n_used": len(data), "n_dropped_missing": n0 - len(data)}


def profile(df, max_cols=60):
    cols = []
    if len(df.columns) > max_cols:
        pass
    for c in list(df.columns)[:max_cols]:
        s = df[c]
        info = {"name": c, "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                "unique": int(s.nunique(dropna=True))}
        if df.attrs.get("labels", {}).get(c) and df.attrs["labels"][c] != c:
            info["label"] = df.attrs["labels"][c]
        if pd.api.types.is_numeric_dtype(s):
            d = s.describe()
            info.update({k: float(d[k]) for k in ("mean", "std", "min", "50%", "max") if k in d})
            info["binary"] = bool(set(s.dropna().unique()) <= {0, 1})
            nz = s.dropna()
            n0 = int((nz == 0).sum())
            if 0 < n0 <= max(3, 0.02 * len(nz)) and not info["binary"] and info["unique"] > 10 \
                    and nz[nz != 0].min() > 0 and nz[nz != 0].quantile(0.01) > 0.2 * nz[nz != 0].median():
                info["suspicious_zeros"] = n0
                info["hint"] = f"{n0} zero(s) far below the other values: possibly a missing-value code; check and run a robustness check without them"
            for code in (-9, -99, -999, 99, 999, 9999):
                if info["unique"] > 10 and int((nz == code).sum()) >= 3 and (nz == code).mean() < 0.2 and \
                        (code < 0 and nz[nz != code].min() >= 0 or code > 0 and nz[nz != code].max() < code / 2):
                    info["hint"] = f"value {code} occurs {int((nz == code).sum())} times: possibly a missing-value code"
            if s.dropna().gt(0).all() and info["unique"] > 10:
                sk = float(s.skew())
                info["skew"] = sk
                if sk > 2:
                    info["hint"] = "strong right skew; consider log()"
        else:
            info["top"] = s.astype(str).value_counts().head(5).to_dict()
        cols.append(info)
    # structure guess
    lc = {c.lower(): c for c in df.columns}
    time_c = [lc[k] for k in ("year", "date", "time", "t", "month", "quarter", "period") if k in lc]
    id_c = [c for c in df.columns if c.lower() in ("id", "code", "firm", "country", "state", "province", "city", "stkcd", "entity", "region")]
    structure = "cross_section"
    if time_c and id_c:
        structure = "panel"
    elif time_c:
        structure = "time_series"
    extra = {"columns_not_shown": list(df.columns)[max_cols:]} if len(df.columns) > max_cols else {}
    return {"shape": list(df.shape), "columns": cols, **extra, "structure_guess": structure,
            "time_candidates": time_c, "entity_candidates": id_c}


SAFE = {"np": np, "log": np.log, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
        # sample statistics (NaN-aware), e.g. "lnq_c = lnq - median(lnq)", "z = (x - mean(x)) / std(x)"
        "mean": lambda s: float(np.nanmean(s)), "median": lambda s: float(np.nanmedian(s)),
        "std": lambda s: float(np.nanstd(s, ddof=1)), "min": lambda s: float(np.nanmin(s)),
        "max": lambda s: float(np.nanmax(s)), "quantile": lambda s, q: float(np.nanquantile(s, q))}


def transform(df, gens):
    """gens: list of 'new = expression' using column names, log/exp/sqrt/abs/np and mean/median/std/min/max/quantile."""
    created = []
    for g in gens:
        if "=" not in g:
            fail(f"--gen needs 'name = expr': {g}")
        name, expr = [p.strip() for p in g.split("=", 1)]
        env = dict(SAFE)
        env.update({c: df[c] for c in df.columns if c.isidentifier()})
        try:
            df[name] = eval(expr, {"__builtins__": {}}, env)
        except Exception as e:
            fail(f"cannot evaluate '{g}': {e}")
        created.append(name)
    return df, created
