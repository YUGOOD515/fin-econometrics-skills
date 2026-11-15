"""Compare ek estimates with Stata goldens and classify every difference.

Levels
- ok     : numerically identical (b within 1e-6, se within 1e-5 relative)
- minor  : small convention differences that cannot move a conclusion (b within 1e-3, se / stats within 1%)
- fail   : anything larger, a different N, a coefficient ek does not report, a missing ek estimate
Independently, `conclusion=True` marks a coefficient whose sign or significance stars (10/5/1 %) differ from Stata.
Tests fail on `fail` or on any conclusion change.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from scipy import stats

from cases import case_paths
from stata_gold import EK_EST, GOLDEN_DIR, ekstata

TOL = {"b": (1e-6, 1e-3), "se": (1e-5, 1e-2), "stat": (1e-4, 1e-2)}

# Multi-equation commands whose ek results key every coefficient by Stata's full column name ("eq:var",
# e.g. "ARMA:L.ar", "s:z", "y2:L.y1", "athrho:_cons"). For these a missing coefficient is a fail.
FULLNAME_CMDS = {"arima", "var", "arch", "heckman", "heckprobit"}

# (case, line) -> reason. Differences there are reported as level "known" instead of failing.
KNOWN = {
    ("textbook", 7): "qreg at the median has several optimal LP vertices (same objective to 1e-9); "
                     "Stata's simplex reports another one. SEs match exactly.",
}


# (case, command, regex on the finding's item) -> reason. Matching differences are reported as "known".
KNOWN_ITEMS = [
    ("wang_shuxun", "tobit", r"\[(43|127|314)\.市_id\]",
     "cities whose outcome is censored at 0 in every year: the city dummy has no finite MLE, so the "
     "reported value is wherever the optimizer stops (Stata and ek both report a large negative number)"),
]


@dataclass
class Finding:
    case: str
    line: int
    cmd: str
    item: str
    stata: float | str | None
    ek: float | str | None
    rel: float | None
    level: str                 # ok | minor | fail
    conclusion: bool = False   # sign or stars differ
    note: str = ""


def stars(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def _rel(a: float, b: float, scale: float) -> float:
    return abs(a - b) / max(abs(scale), 1e-12)


def _level(kind: str, rel: float) -> str:
    ok, minor = TOL[kind]
    return "ok" if rel <= ok else "minor" if rel <= minor else "fail"


def stata_p(b: float, se: float | None, scalars: dict) -> float | None:
    if se is None or not se or se != se:
        return None
    t = abs(b / se)
    df = scalars.get("df_r")
    return float(2 * (stats.t.sf(t, df) if df else stats.norm.sf(t)))


def map_name(name: str, depvar: str | None) -> str | None:
    """Stata colfullname -> ek coefficient name; None = not comparable (base/omitted level, ancillary)."""
    m = re.fullmatch(r"g(\d+):t_(\d+)_(\d+)", name)            # csdid ATT(g,t)
    if m:
        return f"ATT({m.group(1)},{m.group(3)})"
    if name.startswith("/"):
        return None                                              # ancillary (/sigma, /var(e.y), /cut1): handled apart
    eq, _, nm = name.rpartition(":")
    if eq and eq not in (depvar, "model", "main", "eq1"):
        return None
    if re.search(r"(^|[#.])(\d*b|\d*o|o)\.", nm) or nm.startswith(("o.", "b.")):
        return None
    return nm


def run_ek(name: str, out_dir: Path) -> list[dict]:
    do_path, data_dir = case_paths(name)
    ekstata.run(do=str(do_path), data_dirs=[str(data_dir)], out_dir=str(out_dir))
    return json.loads((out_dir / "stata_estimates.json").read_text(encoding="utf-8"))


def compare(name: str, golden: dict, ek: list[dict]) -> tuple[list[Finding], list[str]]:
    by_line = defaultdict(list)
    for e in ek:
        by_line[e["line"]].append(e)
    seen = defaultdict(int)
    out: list[Finding] = []
    uncovered: list[str] = []
    for g in golden["estimates"]:
        ln = g["line"]
        k = seen[ln]
        seen[ln] += 1
        if g["rc"]:
            continue
        gcmd = "eventstudyinteract" if g.get("depvar") == "eventstudyinteract" else g["cmd"]
        cands = by_line.get(ln, [])
        if k >= len(cands):
            if gcmd in EK_EST:
                out.append(Finding(name, ln, gcmd, "estimate", "present", "missing", None, "fail",
                                   note="ek produced no estimate for this line"))
            else:
                uncovered.append(f"L{ln} {gcmd}")
            continue
        e = cands[k]
        cmd = e.get("cmd") or gcmd
        sc = g["scalars"]
        F = lambda *a, **kw: out.append(Finding(name, ln, cmd, *a, **kw))  # noqa: E731
        if sc.get("N") is not None and e.get("N") is not None and int(sc["N"]) != int(e["N"]):
            F("N", int(sc["N"]), int(e["N"]), None, "fail")
        dep = g.get("depvar")
        for sname, b in g["b"].items():
            se = g["se"].get(sname)
            if sname.startswith("/") and cmd == "tobit" and "sigma" in e["coefs"]:
                sig = e["coefs"]["sigma"]["coef"]
                ekv = sig ** 2 if sname.startswith("/var(") else sig
                r = _rel(ekv, b, b)
                F(sname, b, ekv, r, _level("stat", r))
                continue
            nm = map_name(sname, dep)
            if cmd in FULLNAME_CMDS and not re.search(r"(^|[#.:])(\d*b|\d*o|o)\.", sname):
                nm = sname   # multi-equation command: ek must report every coefficient under Stata's full name
            elif nm is None and sname in e["coefs"]:
                nm = sname   # opt-in: ek reports this coefficient under Stata's full name (eq:var, /athrho ...)
            if nm is None or b is None or (b == 0 and not se):
                continue
            c = e["coefs"].get(nm)
            if c is None:
                F(nm, b, None, None, "fail", note="coefficient missing in ek")
                continue
            scale = max(abs(b), abs(se or 0))
            rb = _rel(c["coef"], b, scale)
            concl = False
            if nm != "_cons" and se:
                ps, pe = stata_p(b, se, sc), c.get("p")
                sign_flip = (b > 0) != (c["coef"] > 0) and abs(b) > 1e-12
                concl = sign_flip or (pe is not None and stars(ps) != stars(pe))
            note = ""
            if concl:
                note = f"stars stata '{stars(stata_p(b, se, sc))}' ek '{stars(c.get('p'))}'"
            F(f"b[{nm}]", b, c["coef"], rb, _level("b", rb), concl, note)
            if se and c.get("se") is not None:
                rs = _rel(c["se"], se, se)
                F(f"se[{nm}]", se, c["se"], rs, _level("se", rs))
        # scalars, mapped to the same definition
        is_re = e.get("estimator") == "re"
        r2_key = "r2_within" if (cmd in ("xtreg", "ivreghdfe", "xtivreg") and not is_re) else "r2"
        pairs = [("r2", r2_key)]
        if cmd not in ("xtreg", "ivreghdfe", "xtivreg"):
            pairs.append(("r2_a", "adj_r2"))
        for s, ek_key in pairs:
            gv, ev = sc.get(s), e.get(ek_key)
            if gv is None or ev is None:
                continue
            r = _rel(float(ev), gv, gv)
            F(s, gv, ev, r, _level("stat", r))
        if cmd in FULLNAME_CMDS and sc.get("ll") is not None:   # ML commands must report the log likelihood
            ev = e.get("ll")
            if ev is None:
                F("ll", sc["ll"], None, None, "fail", note="ek result has no 'll'")
            else:
                r = _rel(float(ev), sc["ll"], sc["ll"])
                F("ll", sc["ll"], ev, r, _level("stat", r))
        if sc.get("N_clust") is not None and e.get("n_clusters"):
            G = min(e["n_clusters"])
            if int(G) != int(sc["N_clust"]):
                F("N_clust", int(sc["N_clust"]), G, None, "fail")
        iv = e.get("iv") or {}
        for s, ek_key in (("widstat", "kp_rk_Wald_F"), ("cdf", "cragg_donald_F")):
            gv, ev = sc.get(s), iv.get(ek_key)
            if gv is None or ev is None:
                continue
            r = _rel(float(ev), gv, gv)
            F(s, gv, ev, r, _level("stat", r))
    for f in out:
        for case_, cmd_, rx, reason in KNOWN_ITEMS:
            if case_ == name and f.cmd == cmd_ and re.search(rx, f.item) and (f.level == "fail" or f.conclusion):
                f.level, f.conclusion, f.note = "known", False, reason
        why = KNOWN.get((name, f.line))
        if why and (f.level == "fail" or f.conclusion):
            f.level, f.conclusion, f.note = "known", False, why
    return out, uncovered


def load_golden(name: str) -> dict | None:
    p = GOLDEN_DIR / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def summarize(findings: list[Finding]) -> dict:
    lv = defaultdict(int)
    for f in findings:
        lv[f.level] += 1
    return {"checked": len(findings), **lv, "conclusion_changes": sum(f.conclusion for f in findings)}


def to_json(findings: list[Finding]) -> list[dict]:
    return [asdict(f) for f in findings]
