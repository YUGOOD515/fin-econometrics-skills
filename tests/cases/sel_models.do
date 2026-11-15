* Batch 3 / task B: Heckman sample-selection models on synthetic data (tests/data/gen_synthetic.py)
import delimited sel.csv, clear
heckman w educ age, select(s = educ age z married)
heckman w educ age, select(s = educ age z married) twostep
heckman w educ age, select(educ age z married)
heckman w educ age, select(s = educ age z married) vce(robust)
heckman w educ age, select(s = educ age z married) vce(cluster cid)
gen hi = w > 2.6 if s == 1
heckprobit hi educ age, select(s = educ age z married)
