* Cross-section / time-series estimators on Chen Qiang textbook data (grilic, nerlove, icecream)
import delimited grilic.csv, clear
reg lnw s expr tenure smsa rns
reg lnw s expr tenure smsa rns, robust
reg lnw s expr tenure smsa rns iq, vce(cluster age)
reg lnw s c.expr##c.expr i.rns##i.smsa
qreg lnw s expr tenure smsa rns
qreg lnw s expr tenure smsa rns, q(0.25)
ivregress 2sls lnw s expr tenure rns smsa (iq=med kww mrt age)
ivreg2 lnw s expr tenure rns smsa (iq=med kww mrt age), robust
ivregress liml lnw s expr tenure rns smsa (iq=med kww)
gen hi = lnw > 5.7
probit hi s expr tenure smsa rns
logit hi s expr tenure smsa rns, robust
poisson s expr tenure smsa rns iq
tobit lnw s expr tenure, ll(5)
import delimited nerlove.csv, clear
reg lntc lnq lnpl lnpk lnpf
reg lntc lnq lnpl lnpk lnpf, vce(hc3)
import delimited icecream.csv, clear
tsset time
reg consumption temp price income
newey consumption temp price income, lag(3)
reg consumption L.consumption temp price income
reg D.consumption D.temp D.price
