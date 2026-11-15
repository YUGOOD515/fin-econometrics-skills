* Panel / HDFE / IV / dynamic panel on the Arellano-Bond employment panel
import delimited abdata.csv, clear
xtset id year
gen ind = mod(id, 9)
gen ind2 = mod(id + (year > 1980), 9)
xtreg n w k ys, fe
xtreg n w k ys, fe vce(cluster id)
xtreg n w k ys, re
xtreg n w k ys, re vce(robust)
areg n w k ys i.year, absorb(id) vce(cluster id)
reghdfe n w k ys, absorb(id year) vce(cluster id)
reghdfe n w k ys, absorb(id year) vce(robust)
reghdfe n w k ys, absorb(id year) vce(cluster id year)
reghdfe n w k ys, absorb(id year ind#year) vce(cluster id)
reghdfe n w k ys, absorb(year id id#ind2) vce(cluster ind2#year)
reghdfe n w k ys, absorb(year id id#ind2) vce(cluster id)
reghdfe n L.n L2.n w k, absorb(id year) vce(cluster id)
ivreghdfe n k ys (w = L.w L2.w), absorb(id year) cluster(id)
ivreghdfe n k ys (w = L.w), absorb(id year) cluster(id year)
xtabond n l(0/1).w l(0/2).(k ys) yr1980-yr1984 year, lags(2) noconstant
xtabond n l(0/1).w l(0/2).(k ys) yr1980-yr1984 year, lags(2) twostep vce(robust)
