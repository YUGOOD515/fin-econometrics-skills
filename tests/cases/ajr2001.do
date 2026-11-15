* Acemoglu, Johnson & Robinson (2001, AER) Table 4 + IV variants. Data: maketable4.dta (AJR replication files)
use maketable4, clear
keep if baseco==1
reg logpgp95 avexpr
reg logpgp95 avexpr, robust
reg avexpr logem4
ivreg2 logpgp95 (avexpr=logem4)
ivreg2 logpgp95 lat_abst (avexpr=logem4)
ivreg2 logpgp95 (avexpr=logem4), robust small
ivreg2 logpgp95 (avexpr=logem4 lat_abst), robust
ivregress 2sls logpgp95 (avexpr=logem4) if rich4!=1
ivregress liml logpgp95 africa asia (avexpr=logem4), vce(robust)
ivregress gmm logpgp95 africa asia (avexpr=logem4 lat_abst)
