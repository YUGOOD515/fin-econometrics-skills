"""Lian Yujun's bdiff 1.04 (24Nov2020): pooled resampling, smaller-tail p.

Source/help (fixed mirror revision):
https://github.com/momostudy/stata-learning/blob/552a7f7874c0a822bbd7b97834c16fc8cd19d325/stata_packages/bdiff.ado
The ado counts d* >= d, divides by B, and reports min(q, 1-q), without
doubling or adding one. bsample resamples the pooled data BEFORE regrouping.
Observed estimates always execute model() through Session's public interface.
"""
from copy import copy
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from .stata_ext import ExtError, _store, parse_opts_multi

COMMANDS = {"bdiff"}
POST = set()


def _options(rest):
    from .stata import split_command

    p = split_command(rest)
    if p["body"] or p["cond"] or p["inrange"] or p["weight"]:
        raise ExtError("bdiff syntax: bdiff, group(varname) model(command) [options]")
    specs = {"group": 1, "model": 1, "reps": 1, "seed": 4, "bsample": 2,
             "surtest": 3, "first": 1, "gap": 3, "nodots": 2, "dec": 1,
             "bdec": 2, "pdec": 2, "detail": 3}
    opts = {}
    for key, value in parse_opts_multi(p["optstr"]):
        matches = [n for n, minimum in specs.items() if len(key) >= minimum and n.startswith(key)]
        if len(matches) != 1:
            raise ExtError(f"bdiff: option {key} is not supported by bdiff 1.04")
        name = matches[0]
        if name in opts:
            raise ExtError(f"bdiff: option {name} specified twice")
        opts[name] = value
    for name in ("group", "model"):
        if opts.get(name) in (None, True, ""):
            raise ExtError(f"bdiff: {name}() is required")
    for name in ("bsample", "surtest", "first", "gap", "nodots", "detail"):
        if name in opts and opts[name] is not True:
            raise ExtError(f"bdiff: {name} does not take an argument")
    if "bsample" in opts and "surtest" in opts:
        raise ExtError("bdiff: may not specify both bsample and surtest")
    return opts


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not re.fullmatch(r"[+]?\d+", str(value).strip()):
        raise ExtError(f"bdiff: {name} must be an integer >= {minimum}")
    number = int(value)
    if number < minimum or (maximum is not None and number > maximum):
        raise ExtError(f"bdiff: {name} must be between {minimum} and {maximum or 'infinity'}")
    return number


def _group_command(model, marker, group):
    """Insert the qualifier before the original, unchanged option string."""
    from .stata import split_command, top_split

    parts = top_split(model, ",")
    p = split_command(parts[0])
    main = p["body"]
    if p["weight"]:
        main += f" [{p['weight'][0]}={p['weight'][1]}]"
    cond = f"({p['cond']}) & " if p["cond"] else ""
    main += f" if {cond}{marker}=={group}"
    if p["inrange"]:
        main += " in " + p["inrange"]
    return main + ("," + ",".join(parts[1:]) if len(parts) > 1 else "")


def _runner(S, model):
    """Isolate model writes, estimates, logs and e(sample) in a private session.

    Cache reg/reghdfe design expansion. FE absorption, singleton pruning and
    VCE are still recomputed by the original estimator on every draw.
    Time-series terms are evaluated by Session instead of cached.
    """
    from .stata import Session

    class ModelSession(Session):
        def term_columns(self, term, E):
            if not self.cache_terms:
                return super().term_columns(term, E)
            if term not in self.term_cache:
                names = super().term_columns(term, E)
                self.term_cache[term] = (names, {n: E[n].to_numpy(copy=True) for n in names})
                return names
            names, columns = self.term_cache[term]
            for name in names:
                E[name] = columns[name][self.positions]
            return list(names)

    worker = ModelSession()
    worker.__dict__.update({k: copy(v) for k, v in vars(S).items()})
    worker.df = S.need_df().copy(deep=True)
    worker.est_filter = None
    worker.vce_variants = []
    worker.stop = False
    worker.term_cache = {}
    worker.positions = np.arange(len(worker.df))
    worker.cache_terms = bool(re.match(r"^(?:reg|regress|reghdfe)\s", model, re.I))
    worker.cache_terms &= not bool(re.search(r"\b[LDFSlfds](?:\d*|\([^)]*\))\.", model))
    return worker


def _fit(worker, frame, positions, command):
    # Also isolate model options that write residual columns.
    worker.df = frame.copy(deep=True)
    worker.positions = positions
    worker.last = None
    worker.estimates = []
    worker.events = []
    worker.errors = []
    worker.warnings = []
    worker.run_text(command)
    if worker.errors or worker.last is None or len(worker.estimates) != 1:
        why = "; ".join(worker.errors) or "model() did not produce exactly one estimate"
        raise ExtError(f"bdiff model estimation failed: {why}")
    result = worker.last
    if not result.get("coefs"):
        raise ExtError("bdiff: model() returned no coefficients")
    sample = worker.df.get("__esample")
    if sample is None:
        raise ExtError("bdiff: model() must provide e(sample)")
    return result, sample.to_numpy(dtype=bool, copy=True)


def _coefficients(result, names):
    missing = [n for n in names if n not in result["coefs"]]
    if missing:
        raise ExtError("bdiff: coefficients unavailable in a group/draw: " + ", ".join(missing))
    b = np.array([result["coefs"][n]["coef"] for n in names], dtype=float)
    if not np.isfinite(b).all():
        raise ExtError("bdiff: model() returned non-finite coefficients")
    return b


def _sur_covariances(worker, model, observed, samples, names):
    """suest sandwich for two disjoint, unweighted OLS samples.

    suest uses N/(N-1), rather than regress, robust's group-specific N/(N-k).
    Cross-equation scores are zero because these samples do not overlap.
    """
    from .stata import split_command

    command, _, rest = model.partition(" ")
    p = split_command(rest)
    if command.lower() not in ("reg", "regress") or p["weight"]:
        raise ExtError("bdiff surtest: currently supports unweighted reg/regress only")
    if any(r.get("vce") != "iid" for r in observed):
        raise ExtError("bdiff surtest: estimate model() without robust/cluster, as required by suest")
    E = pd.DataFrame(index=worker.df.index)
    toks = worker.tokens(p["body"])
    dep = worker.term_columns(toks[0], E)[0]
    worker.design(toks[1:], E)
    E["_cons"] = 1.0
    n = sum(int(r["N"]) for r in observed)
    covariances = []
    for result, sample in zip(observed, samples):
        all_names = list(result["coefs"])
        X = E.loc[sample, all_names].to_numpy(dtype=float)
        y = E.loc[sample, dep].to_numpy(dtype=float)
        b = _coefficients(result, all_names)
        influence = (X * (y - X @ b)[:, None]) @ np.linalg.pinv(X.T @ X)
        V = (influence.T @ influence) * n / (n - 1)
        ix = [all_names.index(name) for name in names]
        covariances.append(V[np.ix_(ix, ix)])
    return covariances


def c_bdiff(S, rest):
    from .stata import split_command

    opts = _options(rest)
    frame = S.need_df()
    group = str(opts["group"]).strip()
    if group not in frame:
        raise ExtError(f"bdiff: group variable {group} not found")
    valid_group = frame[group].notna() & frame[group].ne("")
    levels = sorted(pd.unique(frame.loc[valid_group, group]))
    if len(levels) != 2:
        raise ExtError("bdiff: group() must have exactly two nonmissing values")
    model = str(opts["model"]).strip()
    if len(model) >= 2 and model[0] == model[-1] == '"':
        model = model[1:-1].strip()
    if not model or "\n" in model or re.match(r"^(?:bdiff|eststo)\b", model, re.I):
        raise ExtError("bdiff: model() must be a single estimation command")
    reps = _integer(opts.get("reps", 100), "reps()", 1)
    seed = _integer(opts["seed"], "seed()") if "seed" in opts else None
    used = reps
    if os.environ.get("EK_BDIFF_MAXREPS", "").strip():
        used = min(reps, _integer(os.environ["EK_BDIFF_MAXREPS"], "EK_BDIFF_MAXREPS", 1))
    dec = _integer(opts["dec"], "dec()", 0, 16) if "dec" in opts else None
    bdec = dec if dec is not None else _integer(opts.get("bdec", 3), "bdec()", 0, 16)
    pdec = dec if dec is not None else _integer(opts.get("pdec", 3), "pdec()", 0, 16)
    method = "surtest" if "surtest" in opts else "bootstrap" if "bsample" in opts else "permutation"
    rng = np.random.default_rng(seed)
    worker = _runner(S, model)
    base = worker.df
    marker = "__bdiff_group"
    while marker in base:
        marker += "_"
    base[marker] = np.where(valid_group, np.where(frame[group].eq(levels[0]), 0, 1), -1)
    commands = [_group_command(model, marker, g) for g in (0, 1)]
    positions = np.arange(len(base))
    observed, samples = [], []
    for cmd in commands:
        result, sample = _fit(worker, base, positions, cmd)
        observed.append(result)
        samples.append(sample)
    names = list(observed[0]["coefs"])
    if set(names) != set(observed[1]["coefs"]):
        raise ExtError("bdiff: the two groups have different effective coefficients")
    if "first" in opts:
        names = names[:1]
    b0, b1 = (_coefficients(r, names) for r in observed)
    delta = b0 - b1
    n = sum(int(r["N"]) for r in observed)
    counts = None
    if method == "surtest":
        worker.df = base
        worker.positions = positions
        V0, V1 = _sur_covariances(worker, model, observed, samples, names)
        Vdiff = V0 + V1
        se = np.sqrt(np.clip(np.diag(Vdiff), 0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            test = delta / se
        pvalues = stats.chi2.sf(test ** 2, 1)
        used = 0
    else:
        # Ado pools group-valid rows, including rows excluded by the estimator.
        # The first random group has observed group 0's e(N) candidate rows;
        # group 1 is the complement of that regression's estimation sample.
        qualifiers = split_command(model)
        eligible = valid_group.to_numpy() & S.mask(qualifiers["cond"], qualifiers["inrange"]).to_numpy()
        pool = np.flatnonzero(eligible)
        n0 = int(observed[0]["N"])
        panel_command = bool(re.match(r"^xt\w*\s", model, re.I))
        units = None
        if panel_command:
            if not S.panel or not S.panel[0]:
                raise ExtError("bdiff: panel model requires xtset")
            pid = S.panel[0]
            codes, unique_ids = pd.factorize(base.iloc[pool][pid], sort=True)
            if (codes < 0).any():
                raise ExtError("bdiff: panel id contains missing values")
            units = [pool[codes == j] for j in range(len(unique_ids))]
            n0 = base.loc[samples[0], pid].nunique()
        draws = np.empty((used, len(names)))
        for rep in range(used):
            if units is not None:
                # xt models resample whole ids, give duplicate draws new ids,
                # then order units by min(row uniform()), as in the ado.
                chosen = rng.integers(len(units), size=len(units)) if method == "bootstrap" else np.arange(len(units))
                draw_positions = np.concatenate([units[j] for j in chosen])
                draw = base.iloc[draw_positions].reset_index(drop=True).copy()
                ids = np.repeat(np.arange(len(chosen)), [len(units[j]) for j in chosen])
                if method == "bootstrap":
                    draw[pid] = ids
                minima = np.minimum.reduceat(rng.random(len(draw)), np.r_[0, np.flatnonzero(np.diff(ids)) + 1])
                first = np.isin(ids, np.argsort(minima)[:n0])
            elif method == "bootstrap":
                draw_positions = pool[rng.integers(len(pool), size=len(pool))]
                draw = base.iloc[draw_positions].reset_index(drop=True).copy()
                first = np.zeros(len(draw), dtype=bool)
                first[rng.permutation(len(draw))[:n0]] = True
            else:
                draw_positions = positions
                draw = base.copy()
                first = np.zeros(len(draw), dtype=bool)
                first[rng.permutation(pool)[:n0]] = True
            draw[marker] = np.where(first, 0, -1)
            r0, sample0 = _fit(worker, draw, draw_positions, commands[0])
            complement = np.ones(len(draw), dtype=bool) if method == "bootstrap" or units is not None else eligible
            draw[marker] = np.where(complement & ~sample0, 1, -1)
            r1, _ = _fit(worker, draw, draw_positions, commands[1])
            draws[rep] = _coefficients(r0, names) - _coefficients(r1, names)
        counts = np.count_nonzero(draws >= delta, axis=0)
        q = counts / used
        pvalues = np.minimum(q, 1 - q)
        # None distinguishes empirical tail probabilities from Wald tests.
        se = [None] * len(names)
        test = [None] * len(names)
        Vdiff = None

    coefs = {}
    for prefix, result in (("b0", observed[0]), ("b1", observed[1])):
        for name in names:
            coefs[f"{prefix}:{name}"] = {k: result["coefs"][name].get(k) for k in
                                        ("coef", "se", "t", "p", "ci_low", "ci_high")}
    for j, name in enumerate(names):
        coefs[f"diff:{name}"] = {"coef": float(delta[j]), "se": None if se[j] is None else float(se[j]),
                                "t": None if test[j] is None else float(test[j]), "p": float(pvalues[j]),
                                "ci_low": None, "ci_high": None}
    # Keep group VCE blocks, leave unavailable joint covariances as None.
    vcov = [[None] * len(coefs) for _ in coefs]
    for g, result in enumerate(observed):
        V = result.get("vcov", [])
        original_names = result.get("names", [])
        for i, ni in enumerate(names):
            for j, nj in enumerate(names):
                if ni in original_names and nj in original_names:
                    ii, jj = original_names.index(ni), original_names.index(nj)
                    if ii < len(V) and jj < len(V[ii]):
                        vcov[g * len(names) + i][g * len(names) + j] = V[ii][jj]
    if Vdiff is not None:
        for i in range(len(names)):
            for j in range(len(names)):
                vcov[2 * len(names) + i][2 * len(names) + j] = float(Vdiff[i, j])
    label = {"permutation": "Fisher's permutation", "bootstrap": "Bootstrap + permutation", "surtest": "SUR (suest)"}[method]
    lines = [f"{label}: Group ({group} {levels[0]} v.s. {levels[1]}), reps={used}; model({model})"]
    if used < reps and method != "surtest":
        lines.append(f"按 EK_BDIFF_MAXREPS 只做了 {used} 次，原文是 {reps} 次")
    if method != "surtest":
        lines.append("Empirical p = min(q, 1-q), q = count(d* >= b0-b1) / reps; diff SE/CI not estimated.")
    lines += ["| Variables | b0 | b1 | b0-b1 | p-value | Reps |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for j, name in enumerate(names):
        lines.append(f"| {name} | {b0[j]:.{bdec}f} | {b1[j]:.{bdec}f} | {delta[j]:.{bdec}f} | {pvalues[j]:.{pdec}f} | {used} |")
        if "gap" in opts:
            lines.append("| | | | | | |")
    if "detail" in opts:
        for g, result in enumerate(observed):
            lines.append(f"Group {g}: N={result['N']}, vce={result.get('vce')}")
            for name in names:
                b = result["coefs"][name]
                lines.append(f"  {name}: b={b['coef']:.{bdec}f}, se={b.get('se')}, p={b.get('p')}")
    return {"coefs": coefs, "names": list(coefs), "vcov": vcov, "N": n,
            "dep": observed[0].get("dep"), "vce": "suest robust" if method == "surtest" else "empirical " + method,
            "reps_used": used, "reps_requested": reps, "method": method, "seed": seed,
            "group": group, "group_values": [v.item() if isinstance(v, np.generic) else v for v in levels],
            "group_N": [int(r["N"]) for r in observed], "frequencies": None if counts is None else counts.tolist(),
            "extra_lines": lines}


def dispatch(S, ln, c, rest, line, eststo_name):
    try:
        result = c_bdiff(S, rest)
    except ExtError as ex:
        from .stata import StataError
        raise StataError(str(ex)) from ex
    _store(S, result, ln, c, line, eststo_name)

