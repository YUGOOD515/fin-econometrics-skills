* Batch 3 / task C: feasible GLS for panels and AR(1) regression on synthetic data (tests/data/gen_synthetic.py)
import delimited gls.csv, clear
xtset id year
xtgls y x1 x2
xtgls y x1 x2, panels(heteroskedastic)
xtgls y x1 x2, panels(heteroskedastic) corr(ar1)
xtgls y x1 x2, panels(correlated) corr(psar1)
xtgls y x1 x2, panels(heteroskedastic) corr(ar1) igls
xtpcse y x1 x2
xtpcse y x1 x2, corr(ar1)
xtpcse y x1 x2, het corr(psar1)
import delimited ts.csv, clear
tsset t
prais yp x
prais yp x, corc
prais yp x, vce(robust)
