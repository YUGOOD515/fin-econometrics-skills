"""Stata ground truth for the ek regression suite.

`make_golden(case)` runs a case's do-file in real Stata (batch mode) with every estimation line instrumented,
and writes every e(b), se and key e() scalar to tests/golden/<case>.json. The tests then run the same do-file
through `ek stata` and compare. Stata is needed only to (re)generate goldens, never to run the tests.

Instrumentation, per logical line (comments stripped, /// joined, exactly as ek parses the file):
- estimation command  ->  capture noisily <line>   +  _ekgold <rc> <lineno>   (dumps e() to ekgold.tsv)
- other command       ->  capture noisily <line>   +  _ekwarn <rc> <lineno>   (records failures, keeps going)
- control flow ({ } foreach forvalues while if/else program) is copied unchanged.
Records are keyed by the source line number; inside loops the n-th record of a line matches ek's n-th estimate
from that line.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cases import CASES, case_paths  # noqa: E402  (tests/ is on sys.path under pytest and when run as a script)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "skills" / "fin-econometrics" / "scripts"))
from econkit import stata as ekstata  # noqa: E402

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
DEFAULT_STATA = r"C:\Program Files\StataNow19\StataMP-64.exe"

# commands whose e() we record. ek-supported ones are compared; the rest only measure coverage.
EK_EST = {"reg", "regress", "areg", "reghdfe", "xtreg", "ivreghdfe", "ivreg2", "ivregress", "xtivreg", "xtivreg2",
          "probit", "logit", "poisson", "nbreg", "ppmlhdfe", "dprobit", "ivreg"} | ekstata.EXTRA_EST | \
         (set(ekstata.EXT_COMMANDS) - ekstata.EXT_POST)
OTHER_EST = {"heckman", "heckprobit", "teffects", "xtgls", "xtpcse", "arima", "var", "vec", "xttobit", "xtprobit", "ivprobit",
             "biprobit", "sqreg", "xtqreg", "rdrobust", "synth", "didregress", "xtdidregress", "eventdd", "gmm",
             "xtdpd", "xtlogit", "xtpoisson", "xtnbreg", "prais", "glm", "cnsreg", "hetregress", "truncreg",
             "intreg", "zip", "zinb", "streg", "stcox", "mixed", "xtmixed", "sem", "garch", "arch", "xtabond2"}
EST_CMDS = EK_EST | OTHER_EST

_PREFIX = re.compile(r"^(?:(?:quietly|quietl|quiet|quie|qui|qu|noisily|noisil|noisi|nois|noi|capture|captur|captu|"
                     r"capt|cap)\s*:?\s+|eststo\s*\w*\s*:\s*|(?:bysort|bys|by)\s+[^:]+:\s*|xi\s*:\s*)")
_CONTROL = re.compile(r"^(foreach|forvalues|forval|while|if|else|program|end\b|\}|\{)")

EKGOLD_ADO = r"""*! ek regression-suite helper: append e() of the last estimation to ekgold.tsv
program define _ekgold
    version 16
    args rc ln
    tempname fh b V
    file open `fh' using "ekgold.tsv", write append text
    if `rc' {
        file write `fh' "`ln'" _tab "rc" _tab "`rc'" _n
        file close `fh'
        exit
    }
    file write `fh' "`ln'" _tab "begin" _tab "`e(cmd)'" _n
    file write `fh' "`ln'" _tab "depvar" _tab "`e(depvar)'" _n
    file write `fh' "`ln'" _tab "vce" _tab "`e(vce)'" _n
    foreach s in N r2 r2_a r2_within r2_p df_r df_m df_a N_clust N_clust1 N_clust2 F chi2 ll widstat cdf idstat ///
                 arf j rmse N_g sargan hansen rank N_full num_singletons {
        if e(`s') < . file write `fh' "`ln'" _tab "s:`s'" _tab %21.0g (e(`s')) _n
    }
    * eventstudyinteract posts its interaction-weighted estimates as e(b_iw)/e(V_iw) and leaves e(b) of reghdfe
    local bn b
    local vn V
    capture confirm matrix e(b_iw)
    if !_rc {
        local bn b_iw
        local vn V_iw
        file write `fh' "`ln'" _tab "depvar" _tab "eventstudyinteract" _n
    }
    capture matrix `b' = e(`bn')
    if !_rc {
        capture matrix `V' = e(`vn')
        local hasV = !_rc
        local names : colfullnames `b'
        local j 0
        foreach nm of local names {
            local ++j
            file write `fh' "`ln'" _tab "b:`nm'" _tab %21.0g (`b'[1,`j']) _n
            if `hasV' file write `fh' "`ln'" _tab "se:`nm'" _tab %21.0g (sqrt(`V'[`j',`j'])) _n
        }
    }
    file write `fh' "`ln'" _tab "end" _tab "" _n
    file close `fh'
end
"""

EKWARN_ADO = r"""*! ek regression-suite helper: record a non-estimation command that failed in Stata
program define _ekwarn
    version 16
    args rc ln
    if !`rc' exit
    tempname fh
    file open `fh' using "ekgold.tsv", write append text
    file write `fh' "`ln'" _tab "warn" _tab "`rc'" _n
    file close `fh'
end
"""


def command_of(line: str) -> str:
    s = line.strip()
    while True:
        m = _PREFIX.match(s)
        if not m:
            break
        s = s[m.end():].strip()
    m = re.match(r"^([A-Za-z_]\w*)", s)
    return m.group(1).lower() if m else ""


def instrument(text: str) -> str:
    out = []
    for ln, line in ekstata.strip_comments(text):
        s = line.strip()
        if s.lower().startswith("#delimit"):
            raise ValueError("#delimit is not supported by the instrumenter")
        if _CONTROL.match(s) or s.endswith("{") or s.lower() in ("exit", "exit, clear"):
            out.append(s)
            continue
        cmd = command_of(s)
        if cmd in EST_CMDS:
            out.append(f"capture noisily {s}")
            out.append(f"_ekgold `=_rc' {ln}")
        else:
            out.append(f"capture noisily {s}")
            out.append(f"_ekwarn `=_rc' {ln}")
    return "\n".join(["set more off", "set linesize 200"] + out) + "\n"


def parse_tsv(path: Path) -> tuple[list[dict], list[dict]]:
    recs, warns, cur = [], [], None
    if not path.exists():
        return recs, warns
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split("\t")
        if len(parts) < 3:
            continue
        ln, key, val = int(parts[0]), parts[1], parts[2].strip()
        if key == "rc":
            recs.append({"line": ln, "rc": int(val)})
        elif key == "warn":
            warns.append({"line": ln, "rc": int(val)})
        elif key == "begin":
            cur = {"line": ln, "rc": 0, "cmd": val, "scalars": {}, "b": {}, "se": {}}
        elif key == "end":
            recs.append(cur)
            cur = None
        elif cur is not None:
            if key in ("depvar", "vce"):
                cur[key] = val
            else:
                kind, name = key.split(":", 1)
                num = None if val in (".", "") else float(val)
                {"s": cur["scalars"], "b": cur["b"], "se": cur["se"]}[kind][name] = num
    return recs, warns


def stata_exe() -> str | None:
    exe = os.environ.get("EK_STATA", DEFAULT_STATA)
    return exe if Path(exe).exists() else None


def make_golden(name: str, timeout: int = 3600) -> Path:
    exe = stata_exe()
    if not exe:
        raise RuntimeError("Stata not found: set EK_STATA to StataMP-64.exe / stata-mp")
    do_path, data_dir = case_paths(name)
    text = ekstata.read_text(str(do_path))
    work = Path(tempfile.mkdtemp(prefix=f"ekgold_{name}_"))
    dtas = []
    for f in data_dir.iterdir():
        if f.is_file() and f.suffix.lower() in (".dta", ".csv", ".xlsx", ".xls", ".txt"):
            shutil.copy2(f, work / f.name)
            dtas += [f] if f.suffix.lower() == ".dta" else []
    # packages often rename the data after the do-file was written (`use data` but the file is 数据.dta);
    # ek falls back to the only .dta in the folder, so give Stata the same file under the expected name
    for m in re.finditer(r"^\s*use\s+\"?([^\",]+?)\"?\s*(?:,|$)", text, flags=re.M):
        target = Path(m.group(1).strip())
        target = target if target.suffix else target.with_suffix(".dta")
        if not (work / target.name).exists() and len(dtas) == 1:
            shutil.copy2(dtas[0], work / target.name)
    # ek searches data folders by file name, so `use "复现材料/sub/数据.dta"` finds the copied file; give Stata
    # the same view by stripping directories from data paths whose file name exists in the work dir
    def _flatten(m):
        p = m.group(2)
        base = re.split(r"[\\/]", p)[-1]
        cand = base if Path(base).suffix else base + ".dta"
        return m.group(1) + (f'"{base}"' if (work / cand).exists() else m.group(0)[len(m.group(1)):])
    text = re.sub(r"(\b(?:use|using)\s+)\"([^\"]*[\\/][^\"]*)\"", _flatten, text)
    # `cd` would leave the work dir (data copies and the _ekgold/_ekwarn helpers live there); ek ignores it too
    text = re.sub(r"^([ \t]*)cd\b.*$", r"\1* cd removed by the golden runner", text, flags=re.M)
    # some packages assume the data is already in memory (no use/import at all); ek then loads the only .dta
    if len(dtas) == 1 and not re.search(r"^\s*(?:(?:qui\w*|cap\w*)\s+)?(?:use|import|sysuse|webuse|insheet)\b",
                                        text, flags=re.M):
        preload = f'use "{dtas[0].name}", clear\n'   # added after instrumenting so line numbers stay put
    else:
        preload = ""
    (work / "_ekgold.ado").write_text(EKGOLD_ADO, encoding="utf-8")
    (work / "_ekwarn.ado").write_text(EKWARN_ADO, encoding="utf-8")
    (work / "ekgold_run.do").write_text(preload + instrument(text), encoding="utf-8")
    subprocess.run([exe, "/e", "do", "ekgold_run.do"], cwd=work, timeout=timeout, check=False)
    recs, warns = parse_tsv(work / "ekgold.tsv")
    log = (work / "ekgold_run.log").read_text(encoding="utf-8", errors="replace") if (work / "ekgold_run.log").exists() else ""
    ver = re.search(r"Stata(?:Now)?/?\w*\s+(\d+(?:\.\d+)?)", log)
    golden = {
        "case": name,
        "do_file": str(do_path.name),
        "do_sha256": hashlib.sha256(do_path.read_bytes()).hexdigest(),
        "stata": Path(exe).name + (f" {ver.group(1)}" if ver else ""),
        "generated": _dt.date.today().isoformat(),
        "n_estimates": len(recs),
        "failed_non_estimation_lines": warns,
        "estimates": recs,
    }
    GOLDEN_DIR.mkdir(exist_ok=True)
    out = GOLDEN_DIR / f"{name}.json"
    out.write_text(json.dumps(golden, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: {len(recs)} estimates, {len(warns)} failed non-estimation lines -> {out}  (work dir {work})")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regenerate Stata goldens: python tests/stata_gold.py [case ...]")
    ap.add_argument("cases", nargs="*", help="case names (default: all available)")
    a = ap.parse_args()
    for c in a.cases or list(CASES):
        try:
            case_paths(c)
        except FileNotFoundError as ex:
            print(f"skip {c}: {ex}")
            continue
        make_golden(c)
