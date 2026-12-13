# Results v0.4 (with-skill vs. without-skill)

Setup: one sub-agent per case and arm, same model, same delivery contract
(`analysis.json` + `report.html` + `friction_log.md`). The without-skill arm had Python,
statsmodels/linearmodels and the same data, but not the skill. Graded with `grade.py`
(after the v0.4 grader fixes) and by a blind LLM judge on anonymized runs (0-10).

The three replication cases (easy_lixiaoping, medium_litao, hard_overtime) could not run:
the authors' data packages are not in the repo. `medium_grilic_rep` (new) is a synthetic
replication case on public data whose "paper" prints a KP chi2 as "first-stage F".

## Round 1 (skill v0.3)

| case | grade with | grade without | judge with | judge without |
|---|---|---|---|---|
| easy_nerlove | 21/24 | 21/24 | 9 | 8.5 |
| medium_icecream | 21/24 | 24/24 | 8.5 | 8 |
| hard_grilic | 23/24 | 22/24 | 9 | 6 |
| medium_grilic_rep | 35/35 | 33/35 | 9 | 8.5 |
| total | 100/107 | 100/107 | 35.5 | 31 |

The judge preferred the skill arm on all four cases. Largest gap: hard_grilic, where the
no-skill arm added age as a control and reported an OLS s = 0.051 with a weak rationale.
Judge notes on the skill arm: normal-based p-values under HAC with T=29; AR p-value and
AR confidence set came from different tests.

## Round 2 (v0.4-wip, with-skill only)

easy_nerlove 24/24, hard_grilic 24/24, medium_grilic_rep 35/35 (the new `ek check` hint
named the chi2/F mislabel), medium_icecream 21/24 (key effect reported as a semi-elasticity).

## Round 3 (v0.4-wip2, medium_icecream only)

24/24 with the updated `final_cov_ok` (22/24 before: the run used HC3 on the dynamic model,
which is defensible once L.temp removes the serial correlation).

## Main changes in v0.4
- OLS/WLS/FGLS use t-based inference; diagnose baseline honors `--cov`.
- IV: KP rk Wald chi2, AR chi2/F p-values, Stock-Yogo flag and a borderline weak-IV rule;
  `ek check` hints when a paper's weak-ID number matches another statistic (x or / L2).
- `key_effect` field in analysis.json (marginal effect in original units).
- transform: mean/median/std/min/max/quantile and combined operators (LD., D.L.).
- profile flags suspicious zeros and sentinel codes; robust White test.
- report: coef display names, CI bands on bar and line charts.
- `ek fit` saves `vcov`; `ek stata` warns that vce(hc2/hc3) is computed as HC1.
- grader: key_effect fallback, Plotly.react counted; hard_grilic golden values corrected
  (OLS with iq 0.0928; "F 27.1" is KP chi2, KP F = 13.40).

## Open issues
- `ek stata` vce(hc2/hc3) still computed as HC1 (warns); no `ek margins` grid;
  no r() macros in lincom; ivreg2 gmm2s approximated by 2SLS; AR set only for the
  endogenous variable; GMM output lists sargan next to hansen_j.
- Replication cases need the authors' packages to run.
- One run per case and arm: differences of 1-3 points are within noise.
