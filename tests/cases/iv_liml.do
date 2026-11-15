* Batch 4 / LIML and k-class VCEs: ivreg2 vs ivregress, iid / robust / cluster (synthetic, tests/data/gen_synthetic.py)
import delimited iv.csv, clear
ivreg2 y w (x1 x2 = z1 z2 z3), liml
ivreg2 y w (x1 x2 = z1 z2 z3), liml robust
ivreg2 y w (x1 x2 = z1 z2 z3), liml cluster(g)
ivreg2 y w (x1 x2 = z1 z2 z3), liml cluster(g) small
ivreg2 y w (x1 x2 = z1 z2 z3), fuller(1) cluster(g)
ivreg2 y w (x1 x2 = z1 z2 z3), kclass(0.5) robust
ivregress liml y w (x1 x2 = z1 z2 z3), vce(cluster g)
ivregress liml y w (x1 x2 = z1 z2 z3), vce(robust)
ivreg2 y w (x1 x2 = z1 z2 z3), cluster(g)
