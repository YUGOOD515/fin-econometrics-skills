"""Run every case that has a golden and write tests/PARITY.md (+ tests/_work/parity_findings.json).

    python tests/parity_report.py [case ...]
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import CASES, case_paths  # noqa: E402
from parity import compare, load_golden, run_ek, summarize, to_json  # noqa: E402

HERE = Path(__file__).resolve().parent


def main(names):
    rows, allf, unc = [], [], {}
    for n in names:
        g = load_golden(n)
        try:
            case_paths(n)
        except FileNotFoundError:
            g = None
        if g is None:
            continue
        f, u = compare(n, g, run_ek(n, Path(tempfile.mkdtemp(prefix=f"ekpar_{n}_"))))
        allf += f
        unc[n] = u
        s = summarize(f)
        rows.append((n, len(g["estimates"]), sum(1 for r in g["estimates"] if r["rc"]), len(u), s))
        print(n, s, flush=True)
    L = ["# ek vs Stata parity", "",
         "| case | Stata estimates | failed in Stata | not covered by ek | numbers checked | ok | minor | fail | conclusion changes |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, ne, nf, nu, s in rows:
        L.append(f"| {n} | {ne} | {nf} | {nu} | {s['checked']} | {s.get('ok', 0)} | {s.get('minor', 0)} | "
                 f"{s.get('fail', 0)} | {s['conclusion_changes']} |")
    bad = [x for x in allf if x.level == "fail" or x.conclusion]
    L += ["", "## Fails and conclusion changes", ""]
    L += [f"- {x.case} L{x.line} `{x.cmd}` {x.item}: Stata {x.stata} / ek {x.ek}"
          f"{'' if x.rel is None else f' (rel {x.rel:.2e})'} — {x.level}{' · CONCLUSION' if x.conclusion else ''} {x.note}"
          for x in bad] or ["none"]
    L += ["", "## Stata estimations ek does not cover", ""]
    L += [f"- {n}: {', '.join(u)}" for n, u in unc.items() if u] or ["none"]
    (HERE / "PARITY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "_work").mkdir(exist_ok=True)
    (HERE / "_work" / "parity_findings.json").write_text(json.dumps(to_json(allf), ensure_ascii=False, indent=0),
                                                       encoding="utf-8")
    print("wrote", HERE / "PARITY.md")


if __name__ == "__main__":
    main(sys.argv[1:] or list(CASES))
