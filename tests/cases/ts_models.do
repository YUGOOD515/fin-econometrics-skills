* Batch 3 / task A: univariate ARIMA, VAR and ARCH/GARCH on synthetic series (tests/data/gen_synthetic.py)
import delimited ts.csv, clear
tsset t
arima y, ar(1) ma(1)
arima y x, ar(1) ma(1)
arima y x, ar(1) vce(robust)
arima lvl, arima(1,1,0)
arima D.lvl, ar(1 2)
var y1 y2, lags(1/2)
var y1 y2, lags(1) exog(x)
arch r x, arch(1) garch(1)
arch r, arch(1)
arch r x, arch(1) garch(1) vce(robust)
