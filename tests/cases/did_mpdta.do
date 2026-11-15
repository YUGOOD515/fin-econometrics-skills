* Staggered DID on the Callaway-Sant'Anna minimum-wage panel
import delimited mpdta.csv, clear
xtset countyreal year
gen post = year >= first_treat & first_treat > 0
reghdfe lemp post, absorb(countyreal year) vce(cluster countyreal)
csdid lemp, ivar(countyreal) time(year) gvar(first_treat)
gen rel = year - first_treat if first_treat > 0
gen never = first_treat == 0
forvalues k = 4(-1)2 {
    gen F`k' = rel == -`k'
}
forvalues k = 0/3 {
    gen L`k' = rel == `k'
}
reghdfe lemp F4 F3 F2 L0 L1 L2 L3, absorb(countyreal year) vce(cluster countyreal)
eventstudyinteract lemp F4 F3 F2 L0 L1 L2 L3, cohort(first_treat) control_cohort(never) absorb(i.countyreal i.year) vce(cluster countyreal)
