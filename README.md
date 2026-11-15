# fin-econometrics-skills

A portable **Agent Skill** for applied (financial) econometrics and **replication of empirical
papers**. It works in any harness that loads `SKILL.md` folders: Claude Code, Codex, Cursor,
WorkBuddy and others.

Two modes:
- **Replicate a paper** — paper (+ data, + optional do-file) → extract the design and table numbers →
  run the do-file (or a do-file written from the paper) **without Stata** → `ek check` against the
  paper's numbers → explain deviations → judge identification and whether the conclusions hold →
  Chinese replication report.
- **Independent analysis** — data → profile → baseline OLS → diagnose → treat → choose model →
  conclusions → HTML data story.

## Engine (`scripts/ek.py`, every command prints JSON)
- `ek stata` — a Stata do-file interpreter in Python that follows Stata's conventions (dof,
  small-sample scaling, singleton dropping, reghdfe FE-nesting dof, ivreg2 weak-ID statistics).
  Data steps: `use/merge/append/save/preserve/restore, gen/egen/replace/drop/keep, by/bys, macros,
  foreach/forvalues, winsor2, encode/destring, tab gen()`, factor variables and `L./F./D.` operators.
  Estimators: `reg areg reghdfe xtreg(fe/re) ivreghdfe ivreg2 ivregress xtivreg probit logit poisson
  nbreg ppmlhdfe newey qreg tobit ologit oprobit mlogit clogit xtlogit(fe) psmatch2 sgmediation2`,
  plus `test testparm lincom nlcom predict est store/eststo`.
  **v0.3**: dynamic panel GMM `xtabond xtdpdsys xtabond2` (Windmeijer SE, AR tests, Sargan/Hansen,
  difference-in-Hansen), heterogeneity-robust DID `csdid eventstudyinteract did_multiplegt(_dyn)`,
  wild cluster bootstrap `boottest`, omitted-variable sensitivity `sensemakr`, multiway-clustered IV
  (validated: `evals/RESULTS-v0.3.md`, 48/48 checks). IV output includes first-stage F,
  Sanderson-Windmeijer F, Cragg-Donald, Kleibergen-Paap LM/Wald F, Anderson-Rubin, Hansen J.
  **v0.4**: IV k-class family (`liml`, `fuller(#)`, `kclass(#)`, `ivregress gmm`) with ivreg2's
  robust/cluster sandwich; `hc2/hc3`; `qreg` with fitted sparsity; `tobit` with analytic Hessian;
  `bdiff` (Fisher permutation test of coefficient differences). Auto-loaded `econkit/stata_ext_*.py`
  modules add time series `arima var arch`, sample selection `heckman heckprobit`, panel GLS
  `xtgls xtpcse prais`, and data steps `collapse expand ipolate fillin tsfill pstest`. Also
  `rename (a b) (c d)`, Unicode (Chinese) variable names, `scalar()`, `r()` results, Stata float
  storage for `gen/egen/replace`, factor-variable base levels chosen on the estimation sample,
  Stata's collinearity-drop order, and uncentred R² under `noconstant`.
- `ek check` — compares estimates with the paper's printed numbers (keeps the paper's rounding and
  stars) and returns a verdict: replicated / largely / partially / not replicated, plus
  sign-and-significance agreement.
- `ek stata --vce-scan` — re-runs each estimation under several SE conventions (iid / robust /
  cluster levels / small) to find the paper's and to test the claim under the right one.
- `ek ivcheck` — instrument-construction diagnostics (time invariance, variation level, rank-1
  shift-share, variance left after FE, leave-one-out peer means); IV output adds Stock-Yogo flags
  and Anderson-Rubin confidence sets.
- `ek profile/transform/diagnose/fit/compare/hausman/report/fetch` — the independent-analysis
  pipeline: OLS, robust/HAC/cluster SE, WLS/FGLS, Prais-Winsten/Cochrane-Orcutt, 2SLS/LIML/GMM,
  panel FE/RE/TWFE with Hausman, logit/probit with marginal effects, ADF/KPSS/Engle-Granger, RESET,
  VIF, Cook's D; FRED/World Bank/web-table fetchers; single-file HTML report (zh/en labels).

## Validation
- **Against Stata, number by number** (`tests/`, see `tests/PARITY.md`): 16 cases — 9 synthetic or
  textbook datasets and 7 published papers' do-files with the authors' data, about 19,000 numbers
  (coefficients, SEs, N, R², test statistics). Goldens come from a local StataNow 19
  (`tests/stata_gold.py <case>`); every case has 0 failures and 0 sign/significance changes.
  `pytest -q` runs the public cases; set `EK_PAPERS_DIR` to the folder with the replication
  packages and add `-m papers` for the paper cases (packages are not redistributed).
- **Against the papers' printed tables** (`tests/paper_targets/`): 10 papers from 中国工业经济,
  世界经济 and 财贸经济; every checked coefficient matches the published sign and significance stars
  (two tables of one 财贸经济 package cannot be run from the package as shipped).
- **Blind evals** (`evals/`): given paper + data, with or without code, both Sonnet 5.5 and
  DeepSeek V4.1 Flash replicated every target table and correctly judged that the conclusions were
  only partly supported (see `evals/RESULTS-v0.2.md`).

Not yet supported: `rdrobust`, `synth`, `ddml`, and `did_multiplegt` with `controls()`.

## Install
```bash
git clone <repo> && cd fin-econometrics-skills
pip install -r skills/fin-econometrics/requirements.txt
./install.sh            # copies the skill to ~/.claude/skills and ~/.agents/skills (Codex)
```
For other harnesses, copy `skills/fin-econometrics/` into the folder where that harness looks for skills.

## Evals
`evals/cases/` holds blind tasks at three difficulty levels for each mode.

| case | mode | difficulty | core issue |
|---|---|---|---|
| easy_nerlove | analysis | easy | heteroskedasticity, returns to scale |
| medium_icecream | analysis | medium | serial correlation in a short time series |
| hard_grilic | analysis | hard | ability bias / endogeneity → IV |
| easy_lixiaoping | replication | easy | paper + data + do-file: reghdfe & ivreg2 tables, weak/odd IVs |
| medium_litao | replication | medium | paper + data, no code: staggered DID, clustering levels, singletons |
| hard_overtime | replication | hard | paper + data, no code: areg + xtivreg fe, weak IV, IV ≫ OLS |

`python evals/grade.py evals/cases/<case> <run_dir>` scores a run. `python3 evals/v03/bench.py`
re-checks the v0.3 estimators against published / reference-package numbers. Replication cases need the
papers' public data packages (not redistributed here; see each case's `expected.json` → `source`).
