* Batch 4 / data commands: collapse, expand, ipolate, fillin, tsfill checked through regressions on the result
import delimited gls.csv, clear
xtset id year
gen yg = y if mod(year, 3) != 0
by id: ipolate yg year, gen(yi)
reg yi x1 x2
drop if year == 2005 & id <= 3
fillin id year
reg y x1 x2 _fillin
drop if _fillin
drop _fillin
xtset id year
tsfill
gen miss = missing(y)
reg miss i.id
drop if miss
gen w = 1 + mod(id, 3)
expand w
reg y x1 x2
expand 2 if id == 1, gen(dup)
reg y x1 x2 dup
collapse (mean) y x1 (sum) x2 (count) n = y, by(id)
reg y x1 x2 n
