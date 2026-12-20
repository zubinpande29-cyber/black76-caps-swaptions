"""Black-76 caps/floors/swaptions pricer + Bachelier comparison. Run: python3 black76_pricer.py
Curve: FRED DGS par yields (data/*.csv, downloaded via curl). Vols: ILLUSTRATIVE assumptions."""
import numpy as np, pandas as pd, os, json
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = {}
TEN = {"DGS1":1,"DGS2":2,"DGS3":3,"DGS5":5,"DGS7":7,"DGS10":10,"DGS20":20,"DGS30":30}

def load_par():
    d = {}
    for k in TEN:
        df = pd.read_csv(f"{HERE}/data/{k}.csv"); df.columns = ["date","y"]
        df["y"] = pd.to_numeric(df["y"], errors="coerce"); d[k] = df.dropna().set_index("date")["y"]
    common = pd.concat(d, axis=1).dropna().index[-1]
    return common, np.array([d[k][common]/100 for k in TEN]), np.array(list(TEN.values()), float)

class Curve:
    """Semiannual par yields -> bootstrapped DFs (linear par-yield interp, 0.5Y par := 1Y par); log-DF linear interp."""
    def __init__(self, par, mats, shift=0.0):
        self.par = par + shift
        grid = np.arange(0.5, 30.01, 0.5)
        c = np.interp(grid, mats, self.par)      # flat extrapolation below 1Y
        D = np.zeros(len(grid)); ann = 0.0
        for i, ci in enumerate(c):
            D[i] = (1 - ci/2*ann)/(1 + ci/2); ann += D[i]
        self.t = np.r_[0, grid]; self.lD = np.log(np.r_[1, D])
    def df(self, t): return np.exp(np.interp(t, self.t, self.lD))
    def fwd(self, t0, t1): return (self.df(t0)/self.df(t1) - 1)/(t1 - t0)

TAU = 0.25
def cap_grid(M): j = np.arange(1, int(4*M)); return j*TAU, (j+1)*TAU   # fixing, payment (skip j=0)
def black(F, K, s, T, tau, D, w):        # w=+1 call/caplet, -1 put/floorlet
    if F <= 0 or K <= 0: return np.nan
    sd = s*np.sqrt(T); d1 = (np.log(F/K)+.5*sd**2)/sd; d2 = d1-sd
    return tau*D*w*(F*norm.cdf(w*d1) - K*norm.cdf(w*d2))
def bach(F, K, s, T, tau, D, w):
    sd = s*np.sqrt(T); d = (F-K)/sd
    return tau*D*(w*(F-K)*norm.cdf(w*d) + sd*norm.pdf(d))
def cap_price(cv, M, K, vol, w=1, model=black):
    tf, tp = cap_grid(M); F = cv.fwd(tf, tp); D = cv.df(tp)
    v = np.broadcast_to(vol, F.shape)
    return sum(model(F[i], K, v[i], tf[i], TAU, D[i], w) for i in range(len(F)))
def atm_cap_strike(cv, M):
    tf, tp = cap_grid(M); return (cv.df(tf[0]) - cv.df(tp[-1]))/(TAU*cv.df(tp).sum())
def swap_val(cv, M, K):   # payer fixed-K swap over cap schedule (float leg PV = D(T0)-D(TN))
    tf, tp = cap_grid(M); return cv.df(tf[0]) - cv.df(tp[-1]) - K*TAU*cv.df(tp).sum()

date, par, mats = load_par(); cv = Curve(par, mats)
OUT["curve_date"] = date; OUT["par_yields_pct"] = dict(zip(TEN, (par*100).round(2)))
OUT["zero5y_cc_pct"] = float(-np.log(cv.df(5))/5*100)

# ---- 1. 5Y quarterly ATM cap/floor, flat illustrative lognormal vol 30% ----
M, VOL = 5, 0.30; K = atm_cap_strike(cv, M)
cap = cap_price(cv, M, K, VOL, 1); flr = cap_price(cv, M, K, VOL, -1)
par_err = cap - flr - (-swap_val(cv, M, K)*-1)   # cap-floor = payer swap value
OUT.update(K_atm=K, cap5=cap, floor5=flr, cap_minus_floor=cap-flr, swap_val_at_ATM=swap_val(cv,M,K), parity_err_ATM=abs(cap-flr-swap_val(cv,M,K)))
K2 = K+0.01; OUT["parity_err_K+100bp"] = abs(cap_price(cv,M,K2,VOL,1)-cap_price(cv,M,K2,VOL,-1)-swap_val(cv,M,K2))
OUT["cap5_bp_of_notional"] = cap*1e4

# ---- 2. Cap vol stripping. Flat cap vols (ILLUSTRATIVE, humped), cap M ATM strike K_M ----
Ms = np.arange(1, 11)
flat = np.array([.24,.28,.31,.32,.315,.30,.29,.28,.27,.265])
stripped = []; rows = []
for m, fv in zip(Ms, flat):
    Km = atm_cap_strike(cv, m); target = cap_price(cv, m, Km, fv)
    tf, tp = cap_grid(m); F = cv.fwd(tf, tp); D = cv.df(tp)
    lo = 4*(m-1); prior = np.array([stripped[min(int(x/1.0), len(stripped)-1)] if False else 0 for x in tf])
    v = np.zeros(len(tf)); 
    for b, sv in enumerate(stripped): v[(tf >= b) & (tf < b+1)] = sv
    mask = tf >= m-1
    def f(s):
        vv = v.copy(); vv[mask] = s
        return sum(black(F[i], Km, vv[i], tf[i], TAU, D[i], 1) for i in range(len(F))) - target
    s = brentq(f, 1e-4, 3.0); stripped.append(s); rows.append((m, Km, fv, s))
strip = pd.DataFrame(rows, columns=["cap_M","ATM_K","flat_vol","stripped_caplet_vol"])
strip.to_csv(f"{HERE}/cap_vol_strip.csv", index=False)
OUT["strip_table"] = strip.round(5).to_dict("list")
# round trip: reprice each flat cap from stripped vols at same K
rt = []
for m in Ms:
    Km = atm_cap_strike(cv, m); tf,_ = cap_grid(m)
    vv = np.array(stripped)[np.minimum(tf.astype(int), 9)]
    rt.append(abs(cap_price(cv,m,Km,vv) - cap_price(cv,m,Km,flat[m-1])))
OUT["strip_roundtrip_max_err"] = max(rt)

# ---- 3. Greeks on the 5Y ATM cap (flat 30%) ----
tf, tp = cap_grid(M); F = cv.fwd(tf, tp); D = cv.df(tp)
d1 = (np.log(F/K)+.5*VOL**2*tf)/(VOL*np.sqrt(tf))
delta_fwd = TAU*D*norm.cdf(d1)                                   # dPrice/dF_i per caplet
vega = TAU*D*F*norm.pdf(d1)*np.sqrt(tf)                          # per 1.00 vol
OUT["cap5_delta_sum_per_1bp_parallel_fwd"] = float(delta_fwd.sum()*1e-4*1e4)   # bp of notional per 1bp all-F bump
OUT["cap5_vega_per_1volpt_bp_notional"] = float(vega.sum()*0.01*1e4)
# FD checks: vega
h = 1e-4; OUT["cap5_vega_fd_check"] = float((cap_price(cv,M,K,VOL+h)-cap_price(cv,M,K,VOL-h))/(2*h)*0.01*1e4)
# DV01 by par-curve bump (re-bootstrap), strike & vol held fixed
up = Curve(par, mats, 1e-4); dn = Curve(par, mats, -1e-4)
OUT["cap5_DV01_bp_notional_per_1bp"] = float((cap_price(up,M,K,VOL)-cap_price(dn,M,K,VOL))/2*1e4)
OUT["floor5_DV01_bp_notional_per_1bp"] = float((cap_price(up,M,K,VOL,-1)-cap_price(dn,M,K,VOL,-1))/2*1e4)
OUT["payer_swap_DV01_bp_notional_per_1bp"] = float((swap_val(up,M,K)-swap_val(dn,M,K))/2*1e4)

# ---- 4. Sensitivity to strike and vol (5Y cap) ----
sens_k = {f"K_atm{dk:+d}bp": (cap_price(cv,M,K+dk*1e-4,VOL)*1e4, cap_price(cv,M,K+dk*1e-4,VOL,-1)*1e4) for dk in (-200,-100,-50,0,50,100,200)}
sens_v = {f"vol{int(v*100)}%": cap_price(cv,M,K,v)*1e4 for v in (.10,.20,.30,.40,.50)}
OUT["sens_strike_cap_floor_bp"] = {k:[round(x,2) for x in v] for k,v in sens_k.items()}
OUT["sens_vol_cap_bp"] = {k:round(v,2) for k,v in sens_v.items()}

# ---- 5. Swaption 1Yx5Y, semiannual fixed, payer/receiver, Black on forward swap rate ----
def swaption(cv, Texp, Ten, K, vol, model=black):
    pay = Texp + 0.5*np.arange(1, int(Ten*2)+1); A = 0.5*cv.df(pay).sum()
    S = (cv.df(Texp) - cv.df(pay[-1]))/A
    if model is black:
        sd = vol*np.sqrt(Texp); d1=(np.log(S/K)+.5*sd**2)/sd; d2=d1-sd
        p = A*(S*norm.cdf(d1)-K*norm.cdf(d2)); r = A*(K*norm.cdf(-d2)-S*norm.cdf(-d1))
    else:
        sd = vol*np.sqrt(Texp); d=(S-K)/sd
        p = A*((S-K)*norm.cdf(d)+sd*norm.pdf(d)); r = A*((K-S)*norm.cdf(-d)+sd*norm.pdf(d))
    return p, r, S, A
p, r, S, A = swaption(cv, 1, 5, 0, 0.25) if False else (None,)*4
Sfwd = swaption(cv,1,5,0.05,0.25)[2]
p, r, S, A = swaption(cv, 1, 5, Sfwd, 0.25)
OUT.update(swpt_fwd_swap_rate=S, swpt_annuity=A, swpt_payer_ATM_bp=p*1e4, swpt_receiver_ATM_bp=r*1e4,
           swpt_parity_err_ATM=abs(p-r-A*(S-Sfwd)))
p2, r2, _, _ = swaption(cv, 1, 5, Sfwd+0.01, 0.25)
OUT["swpt_parity_err_K+100bp"] = abs(p2-r2-A*(S-(Sfwd+0.01)))
OUT["swpt_payer_K+100_bp"]=p2*1e4; OUT["swpt_receiver_K+100_bp"]=r2*1e4
# swaption vega, delta wrt S, DV01
sd_ = 0.25*1; d1s=(np.log(1)+.5*sd_**2)/sd_
OUT["swpt_delta_payer_ATM"]=float(norm.cdf(d1s)); OUT["swpt_vega_1volpt_bp"]=float(A*S*norm.pdf(d1s)*1*0.01*1e4)
pu = swaption(Curve(par,mats,1e-4),1,5,Sfwd,0.25)[0]; pd_ = swaption(Curve(par,mats,-1e-4),1,5,Sfwd,0.25)[0]
OUT["swpt_payer_DV01_bp_per_1bp"]=float((pu-pd_)/2*1e4)
# normal vol equivalent: match ATM
sN = brentq(lambda s: swaption(cv,1,5,Sfwd,s,bach)[0]-p, 1e-5, 0.05); OUT["swpt_ATM_normal_vol_bp"]=sN*1e4

# ---- 6. Black vs Bachelier ----
def implied_black(price, F, K, T, tau, D, w=1):
    if np.isnan(F) or F <= 0 or K <= 0: return np.nan
    intr = tau*D*max(w*(F-K), 0)
    if price <= intr + 1e-15: return np.nan
    try: return brentq(lambda s: black(F,K,s,T,tau,D,w)-price, 1e-4, 20)
    except ValueError: return np.nan
# 6a: one caplet fixing 2Y; normal vol matched to Black 30% at ATM; compare across strikes
T1, T2 = 2.0, 2.25; F1 = cv.fwd(T1,T2); D1 = cv.df(T2)
sN1 = brentq(lambda s: bach(F1,F1,s,T1,TAU,D1,1)-black(F1,F1,.30,T1,TAU,D1,1),1e-5,.05)
OUT.update(caplet2y_F=F1, caplet2y_normalvol_bp=sN1*1e4)
ks = np.linspace(0.002, F1+0.03, 60)
pb = np.array([black(F1,k,.30,T1,TAU,D1,1) for k in ks]); pn = np.array([bach(F1,k,sN1,T1,TAU,D1,1) for k in ks])
iv = np.array([implied_black(pn[i],F1,ks[i],T1,TAU,D1) for i in range(len(ks))])
for kk in (0.005, 0.01, 0.02):
    i = np.argmin(abs(ks-kk)); OUT[f"caplet2y_K{kk*100:.1f}%_black_vs_normal_bp"]=[float(pb[i]*1e4), float(pn[i]*1e4), float(iv[i])]
# 5Y cap price vs strike, both models (normal vol matched at ATM per caplet)
kk5 = np.linspace(0.002, K+0.03, 40)
def cap_norm(cv, M, Kx, sN_by_caplet):
    tf,tp=cap_grid(M); Fq=cv.fwd(tf,tp); Dq=cv.df(tp)
    return sum(bach(Fq[i],Kx,sN_by_caplet[i],tf[i],TAU,Dq[i],1) for i in range(len(Fq)))
sNs = np.array([brentq(lambda s: bach(F[i],F[i],s,tf[i],TAU,D[i],1)-black(F[i],F[i],VOL,tf[i],TAU,D[i],1),1e-6,.1) for i in range(len(F))])
cb = np.array([cap_price(cv,M,k,VOL) for k in kk5]); cn = np.array([cap_norm(cv,M,k,sNs) for k in kk5])
OUT["cap5_normalvol_range_bp"]=[float(sNs.min()*1e4), float(sNs.max()*1e4)]
OUT["cap5_maxabs_diff_black_vs_normal_bp"]=float(abs(cb-cn).max()*1e4)
# 6b: low/negative-rate scenarios: parallel shifts; normal vol fixed 80bp (assumed); Black vol needed
scen = []
for sh in (0.0, -0.035, -0.045, -0.055):
    c = Curve(par, mats, sh); Kc = atm_cap_strike(c, M); Fm = c.fwd(*cap_grid(M)).mean()
    for kdesc, Kx in (("ATM", Kc), ("K=0.25%", 0.0025)):
        pn_ = cap_norm(c, M, Kx, np.full(len(cap_grid(M)[0]), 0.0080))
        tfc,tpc = cap_grid(M); Fc=c.fwd(tfc,tpc); Dc=c.df(tpc)
        # single flat Black vol matching the normal-model cap price
        try: ivb = brentq(lambda s: cap_price(c,M,Kx,s)-pn_, 1e-3, 20) if Kx>0 and Fc.min()>0 else np.nan
        except ValueError: ivb = np.nan
        scen.append(dict(par5y_pct=round((par[3]+sh)*100,2), min_fwd_pct=round(Fc.min()*100,3), strike=kdesc, K_pct=round(Kx*100,3),
                         bachelier_price_bp=round(pn_*1e4,2), black_implied_flat_vol=None if np.isnan(ivb) else round(ivb,3)))
OUT["scenarios_normalvol80bp"]=scen
pd.DataFrame(scen).to_csv(f"{HERE}/low_rate_scenarios.csv", index=False)

# ---- Charts ----
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig, ax = plt.subplots(1,2,figsize=(11,4))
ax[0].step(np.r_[0,Ms], np.r_[stripped[0],stripped], where="post", color="#1f77b4", lw=2, label="Stripped caplet vol (piecewise-const/yr)")
ax[0].plot(Ms, flat, "o--", color="#d62728", label="Flat cap vol (illustrative input)")
ax[0].set_xlabel("Cap maturity / caplet fixing bucket (Y)"); ax[0].set_ylabel("Lognormal vol"); ax[0].set_title("Cap vol strip (illustrative flat vols)"); ax[0].legend(frameon=False)
ax[1].plot(Ms, strip.ATM_K*100, "o-", color="#2ca02c"); ax[1].set_xlabel("Cap maturity (Y)"); ax[1].set_ylabel("ATM strike (%)"); ax[1].set_title(f"ATM cap strikes, curve {date}")
plt.tight_layout(); plt.savefig(f"{HERE}/chart_caplet_vol_strip.png", dpi=140); plt.close()
fig, ax = plt.subplots(1,2,figsize=(11,4))
ax[0].plot(kk5*100, cb*1e4, color="#1f77b4", lw=2, label="Black (30% lognormal)"); ax[0].plot(kk5*100, cn*1e4, "--", color="#d62728", lw=2, label="Bachelier (ATM-matched normal vols)")
ax[0].axvline(K*100, color="grey", lw=.8); ax[0].set_xlabel("Strike (%)"); ax[0].set_ylabel("5Y cap price (bp of notional)"); ax[0].set_title("5Y cap: price vs strike"); ax[0].legend(frameon=False)
ax[1].plot(ks*100, iv*100, color="#d62728", lw=2); ax[1].axhline(30, color="#1f77b4", lw=1, ls=":"); ax[1].set_xlabel("Strike (%)"); ax[1].set_ylabel("Black implied vol of Bachelier price (%)")
ax[1].set_title("2Y caplet: lognormal vol implied by flat normal vol"); 
plt.tight_layout(); plt.savefig(f"{HERE}/chart_price_vs_strike_black_vs_bachelier.png", dpi=140); plt.close()

json.dump(OUT, open(f"{HERE}/results.json","w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
