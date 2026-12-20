# Black-76 Caps, Floors and Swaptions Pricer

A single reproducible Python script (`black76_pricer.py`) that bootstraps a USD discount curve from FRED par yields, prices a 5Y quarterly ATM cap/floor with Black-76, prices a 1Yx5Y payer/receiver swaption, strips flat cap vols into caplet vols, computes Greeks, and compares Black (lognormal) with Bachelier (normal) pricing. All figures below come from one run (`results.json`, curve date 2026-09-24).

## How to run
Python 3 with: matplotlib, numpy, scipy.
```
pip install matplotlib numpy scipy
python3 black76_pricer.py
```
Run from this folder. Cached data files are included, so no network is needed unless noted.

## Results (from the included run)
- Curve: par yields 4.51% (1Y), 5.03% (5Y), 5.18% (10Y); 5Y cc zero 4.98%. 5Y ATM strike = 5.029%.
- 5Y ATM cap = floor = 372.0 bp of notional (30% vol). Cap-floor-swap parity error 1.2e-16 at ATM and 1.6e-16 at ATM+100bp (target 1e-10).
- 1Yx5Y swaption (semiannual, forward swap rate 5.194%, annuity 4.164, 25% vol): ATM payer = receiver = 215.1 bp; parity error 0.0 at both ATM and +100bp strike. ATM-equivalent normal vol 129.5 bp.
- Vol strip: flat 24/28/31/32/31.5% (1-5Y) gives caplet vols 24.0/29.6/34.2/33.9/30.1%, then 24.8/24.7/22.8/20.9/22.9% for 6-10Y. The stripped curve is more humped than the flat one (expected); round-trip repricing error 7e-16. Method: bucket-by-bucket bootstrap, piecewise-constant caplet vol per year, all caplets in a bucket share one vol, solved by Brent so that cap(M) at its own ATM strike reprices exactly.
- Greeks, 5Y ATM cap: sum of caplet deltas = 2.35 bp of notional per 1bp move in all forwards; vega 11.79 bp per vol point (finite-difference check 11.79); DV01 by re-bootstrapping the bumped par curve = +2.21 bp per 1bp (strike and vol held fixed). Floor DV01 -1.90, payer swap DV01 +4.11.
- Strike sensitivity (cap/floor, bp): ATM-100bp 580.7/164.5; ATM 372.0/372.0; ATM+100bp 242.7/658.9. Vol sensitivity of cap: 10% 137.0, 30% 372.0, 50% 603.0 (near-linear, ATM).
- Black vs Bachelier: with normal vols matched to Black 30% at ATM per caplet (134-161 bp), the 5Y cap price curves differ by at most 53 bp across strikes 0.2% to K+3%. On a 2Y caplet, a flat normal vol implies Black vols of 83% (K=0.5%), 62% (K=1%), 47% (K=2%) vs 30% at ATM: normal-model skew appears as steep lognormal skew at low strikes.
- Low/negative rates (Bachelier flat 80bp vol assumed, parallel curve shift): the Black flat vol needed to match rises from 15.8% (5Y par 5.03%) to 52.1% (1.53%) to 206% (0.53%); Black cannot be computed once forwards or strikes are <= 0 (5Y par -0.47%), while Bachelier prices normally (241.6 bp ATM).

Full details: [NOTES.md](NOTES.md).

## Limitations
- Vols are made up; stripped vols show the method, not market values. The dates in the FRED file were used as pulled.
- Single-curve (no OIS/SOFR vs projection split); CMT par yields are not SOFR swap rates, so this curve is a Treasury proxy.
- Piecewise-constant stripping can give a non-smooth term structure; no smoothing or arbitrage checks.
- The normal model here is not a full SABR/shifted-lognormal treatment; the low-rate scenarios use a parallel shift and an assumed 80bp normal vol. One scenario (par 0.53%, K=0.25%) had no Black solution within a 2000% vol bracket and is reported as null.
- Cap delta is w.r.t. forwards (analytic), not a key-rate hedge ladder; DV01 holds vol fixed (no sticky-strike vs sticky-delta choice).
- No day-count conventions (uniform 0.25 accrual), no settlement lags, no discounting of premium timing beyond payment date.
