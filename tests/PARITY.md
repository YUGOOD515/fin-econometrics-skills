# ek vs Stata parity

| case | Stata estimates | failed in Stata | not covered by ek | numbers checked | ok | minor | fail | conclusion changes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ajr2001 | 10 | 0 | 0 | 76 | 70 | 6 | 0 | 0 |
| textbook | 19 | 0 | 0 | 241 | 193 | 45 | 3 | 0 |

## Fails and conclusion changes

- textbook L7 `qreg` b[smsa]: Stata 0.14238066486328904 / ek 0.131775 (rel 7.45e-02) — fail 
- textbook L7 `qreg` b[rns]: Stata -0.06081270251583748 / ek -0.0616778 (rel 1.42e-02) — fail 
- textbook L7 `qreg` b[_cons]: Stata 3.933869851468369 / ek 3.94448 (rel 2.70e-03) — fail 

## Stata estimations ek does not cover

none
