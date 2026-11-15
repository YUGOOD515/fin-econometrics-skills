"""ek stata vs real Stata, coefficient by coefficient (classification rules in tests/parity.py).

Goldens (tests/golden/<case>.json) come from `python tests/stata_gold.py <case>` on a machine with Stata, so the
tests themselves need no Stata. Paper cases need the authors' packages (EK_PAPERS_DIR) and are skipped otherwise.
"""
from __future__ import annotations

import pytest

from cases import CASES, case_paths
from parity import compare, load_golden, run_ek, summarize


def _params():
    return [pytest.param(n, marks=[pytest.mark.papers] if k == "papers" else [], id=n) for n, (k, _, _) in CASES.items()]


@pytest.mark.parametrize("name", _params())
def test_stata_parity(name, tmp_path):
    golden = load_golden(name)
    if golden is None:
        pytest.skip(f"no golden for {name}: run python tests/stata_gold.py {name}")
    try:
        case_paths(name)
    except FileNotFoundError as ex:
        pytest.skip(str(ex))
    findings, uncovered = compare(name, golden, run_ek(name, tmp_path / "ek"))
    s = summarize(findings)
    print(f"\n{name}: {s}; Stata-only commands not covered by ek: {len(uncovered)}")
    for f in findings:
        if f.level == "minor":
            print(f"  minor L{f.line} {f.cmd} {f.item}: stata {f.stata} ek {f.ek} (rel {f.rel:.2e})")
    bad = [f for f in findings if f.level == "fail" or f.conclusion]
    assert not bad, f"{len(bad)} differences vs Stata:\n" + "\n".join(
        f"L{f.line} {f.cmd} {f.item}: stata {f.stata} ek {f.ek} rel={f.rel} {f.level} {f.note}" for f in bad[:60])
