#!/usr/bin/env python3
"""
W2-P5-4 analysis script
Dataset: Korea National Youth Rights Survey (아동청소년인권실태조사_총괄.parquet; 7 consecutive waves 2018–2024; N ~ 60,000)
  1. Multi-Start Bernoulli LCA (K = 2..5) across 7 UNCRC Multi-Context Rights & Adversity Indicators
  2. Covariate-Adjusted Sleep Duration Dose-Response Curve (<=5h to >=9h) across Depressive Mood, Suicidal Ideation, & Happiness
  3. 5-Fold Cross-Fitted HistGradientBoosting DR-AIPW Causal Returns + Oster delta / Cinelli-Hazlett RV / E-Value
  4. Seven-Year Pandemic Trajectory (2018–2024) & Survey-Weighted Oaxaca-Blinder Decompositions (Gender, School Level, SES)
"""
import os, sys, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

BASE = "."
HIST = "."
sys.path.insert(0, HIST)
from causal_bulletproof_utils import cross_fitted_dml_aipw, cinelli_hazlett_and_oster

PDIR = os.environ.get("PROJECT_DIR", ".")
RDIR = os.path.join(PDIR, "02_results")
os.makedirs(RDIR, exist_ok=True)

PARQ = os.environ.get("DATA_PARQUET", "data/youth_rights_survey.parquet")
t = pq.read_table(PARQ)
cols = t.schema.names
yr = pd.to_numeric(t["연도"].to_pandas(), errors="coerce").astype("Int64")

m1824 = yr.isin(range(2018, 2025)).values
idx = np.where(m1824)[0]

def get_coalesced(filt, max_valid=8.5):
    s = pd.Series(np.nan, index=range(len(idx)), dtype="float64")
    matched = [c for c in cols if filt(c)]
    for c in matched:
        v = pd.to_numeric(t[c].to_pandas().iloc[idx].reset_index(drop=True), errors="coerce")
        if max_valid is not None:
            v = v.where(v < max_valid, np.nan)
        s = s.fillna(v)
    return s, matched

yr_s = yr.iloc[idx].astype(int).reset_index(drop=True)
wt, _    = get_coalesced(lambda c: "표준화_가중치" in c or c in ["가중치", "WT"], max_valid=None)
wt = wt.fillna(1.0)
sex, _   = get_coalesced(lambda c: c in ["성별", "성별1", "성별_1"], max_valid=3.0)
sch, _   = get_coalesced(lambda c: c in ["학교급", "학교급2", "학교급_2", "DDM2_학교급", "학교유형2"], max_valid=4.0)
ses, _   = get_coalesced(lambda c: c in ["경제적수준", "DDM7_경제적수준"], max_valid=4.0)

hap, _   = get_coalesced(lambda c: c in ["문1)_현재_행복정도", "1현재행복정도", "문1724_현재_얼마나_행복합니까", "1724현재_얼마나_행복합니까", "문24_행복한_정도", "문31_행복한_정도"], max_valid=5.0)
sui, _   = get_coalesced(lambda c: ("죽고" in c) and ("이유" not in c), max_valid=4.0)
dep, _   = get_coalesced(lambda c: ("슬프거나_우울" in c), max_valid=5.0)
anx, _   = get_coalesced(lambda c: ("불안한_적" in c) and ("이유" in c), max_valid=5.0)
slp, _   = get_coalesced(lambda c: ("수면시간" in c) and ("평균" in c) and ("범주" not in c), max_valid=16.0)
std, _   = get_coalesced(lambda c: ("공부" in c) and ("평일" in c) and ("차별" not in c) and ("결정" not in c) and ("이유" not in c), max_valid=8.0)

p_ab, _  = get_coalesced(lambda c: ("1)" in c) and ("부모" in c) and ("신체적_벌" in c or "신체적_체벌" in c) and ("학교선생님으로부터" not in c) and ("3)" not in c), max_valid=6.0)
p_em, _  = get_coalesced(lambda c: ("2)" in c) and ("부모" in c) and ("정서적인_공격" in c or "모욕적인_말" in c) and ("학교선생님으로부터" not in c) and ("4)" not in c), max_valid=6.0)
bul_v, _ = get_coalesced(lambda c: ("심한_욕설이나_모욕" in c) and ("인터넷" not in c) and ("사이버" not in c) and ("가해" not in c), max_valid=6.0)
bul_o, _ = get_coalesced(lambda c: ("따돌림" in c) and ("인터넷" not in c) and ("사이버" not in c) and ("가해" not in c), max_valid=6.0)
cyb_v, _ = get_coalesced(lambda c: ("1)" in c) and ("인터넷" in c or "사이버" in c) and ("욕설" in c), max_valid=6.0)
p_rs, _  = get_coalesced(lambda c: ("집안의_중요한_문제" in c) and ("존중" in c), max_valid=5.0)
t_rs, _  = get_coalesced(lambda c: ("선생님은_학생들을_존중" in c), max_valid=5.0)
disc, _  = get_coalesced(lambda c: ("2)" in c) and ("공부를_못한" in c) and ("차별" in c) and ("차별한" not in c), max_valid=6.0)

df = pd.DataFrame({
    "yr": yr_s, "wt": wt, "sex": sex, "sch": sch, "ses": ses,
    "hap": hap, "sui": sui, "dep": dep, "anx": anx, "slp": slp, "std": std,
    "p_ab": p_ab, "p_em": p_em, "bul_v": bul_v, "bul_o": bul_o, "cyb_v": cyb_v,
    "p_rs": p_rs, "t_rs": t_rs, "disc": disc,
})

# Audit wave coverage
print("=== WAVE COVERAGE AUDIT (2018–2024) ===")
for yv, g in df.groupby("yr"):
    print(f"  {yv} (n={len(g):4d}): sch={g['sch'].notna().sum():4d} slp={g['slp'].notna().sum():4d} dep={g['dep'].notna().sum():4d} sui={g['sui'].notna().sum():4d} hap={g['hap'].notna().sum():4d} p_ab={g['p_ab'].notna().sum():4d} p_em={g['p_em'].notna().sum():4d} bul={g['bul_v'].notna().sum():4d} cyb={g['cyb_v'].notna().sum():4d} disc={g['disc'].notna().sum():4d}")

# Core complete cases across all 7 waves (2018-2024)
req = ["sex", "sch", "ses", "hap", "dep", "slp", "std", "p_ab", "p_em", "bul_v", "cyb_v", "p_rs", "t_rs", "disc"]
d = df.dropna(subset=req).reset_index(drop=True)
N = len(d)
d["w_norm"] = d["wt"] / d["wt"].mean()

# Engineered binary & analytic indicators 
d["female"]     = (d["sex"] == 2.0).astype(float)
d["elem"]       = (d["sch"] == 1.0).astype(float)
d["mid"]        = (d["sch"] == 2.0).astype(float)
d["high"]       = (d["sch"] == 3.0).astype(float)
d["low_ses"]    = (d["ses"] == 3.0).astype(float)
d["mid_ses"]    = (d["ses"] == 2.0).astype(float)
d["high_ses"]   = (d["ses"] == 1.0).astype(float)

# Outcomes
d["dep_bin"]    = (d["dep"] >= 3.0).astype(float)      # Frequent depressive mood (3=often, 4=very much)
d["anx_bin"]    = (d["anx"] >= 3.0).astype(float)
d["sui_bin"]    = np.where(d["sui"].notna(), (d["sui"] >= 2.0).astype(float), np.nan) # Middle/High past-year suicidal ideation

# 7 Ecological Rights & Adversity Indicators for LCA + DR-AIPW
d["sleep_dep"]  = (d["slp"] < 7.0).astype(float)       # Short sleep (<7h/night)
d["heavy_std"]  = (d["std"] >= 4.0).astype(float)      # Heavy extracurricular study (tier >=4)
d["par_phys"]   = (d["p_ab"] >= 2.0).astype(float)     # Past-year parental physical punishment
d["par_emot"]   = (d["p_em"] >= 2.0).astype(float)     # Past-year parental emotional/verbal abuse
d["peer_bully"] = ((d["bul_v"] >= 2.0) | (d["bul_o"].fillna(1.0) >= 2.0)).astype(float)
d["cyber_vict"] = (d["cyb_v"] >= 2.0).astype(float)    # Past-year online verbal abuse
d["acad_disc"]  = (d["disc"] >= 2.0).astype(float)     # Past-year academic-performance discrimination
d["low_rights"] = ((d["p_rs"] <= 2.0) | (d["t_rs"] <= 2.0)).astype(float) # Low parent or teacher rights respect
d["par_respect"]= (d["p_rs"] >= 3.0).astype(float)     # High parental autonomy/voice respect (protective)
d["tch_respect"]= (d["t_rs"] >= 3.0).astype(float)     # High teacher respect (protective)

for yv in range(2019, 2025):
    d[f"y_{yv}"] = (d["yr"] == yv).astype(float)

def wmean(v, w):
    m = v.notna() & w.notna()
    return float(np.average(v[m], weights=w[m]))

# Subsample with suicidal ideation (Middle & High school adolescents)
d_mh = d[d["sui_bin"].notna()].reset_index(drop=True)
N_mh = len(d_mh)
print(f"\n=== COMPLETE POOLED SAMPLE (2018–2024): N_all = {N:,} | N_adolescents_MH (suicide) = {N_mh:,} ===")

sample_sum = {
    "n_all": int(N),
    "n_mh_suicide": int(N_mh),
    "years": "2018–2024 (7 consecutive annual waves)",
    "female_pct": wmean(d["female"], d["wt"]) * 100.0,
    "elem_pct": wmean(d["elem"], d["wt"]) * 100.0,
    "mid_pct": wmean(d["mid"], d["wt"]) * 100.0,
    "high_pct": wmean(d["high"], d["wt"]) * 100.0,
    "low_ses_pct": wmean(d["low_ses"], d["wt"]) * 100.0,
    "sleep_mean_all": wmean(d["slp"], d["wt"]),
    "sleep_elem": wmean(d.loc[d["elem"]==1, "slp"], d.loc[d["elem"]==1, "wt"]),
    "sleep_mid": wmean(d.loc[d["mid"]==1, "slp"], d.loc[d["mid"]==1, "wt"]),
    "sleep_high": wmean(d.loc[d["high"]==1, "slp"], d.loc[d["high"]==1, "wt"]),
    "dep_bin_pct": wmean(d["dep_bin"], d["wt"]) * 100.0,
    "sui_bin_pct": wmean(d_mh["sui_bin"], d_mh["wt"]) * 100.0,
    "hap_mean": wmean(d["hap"], d["wt"]),
    "par_emot_pct": wmean(d["par_emot"], d["wt"]) * 100.0,
    "par_phys_pct": wmean(d["par_phys"], d["wt"]) * 100.0,
    "peer_bully_pct": wmean(d["peer_bully"], d["wt"]) * 100.0,
    "cyber_vict_pct": wmean(d["cyber_vict"], d["wt"]) * 100.0,
    "acad_disc_pct": wmean(d["acad_disc"], d["wt"]) * 100.0,
}
print(f"  Sleep: Elem={sample_sum['sleep_elem']:.2f}h | Mid={sample_sum['sleep_mid']:.2f}h | High={sample_sum['sleep_high']:.2f}h")
print(f"  Prevalence: Dep={sample_sum['dep_bin_pct']:.1f}% | Suicide(MH)={sample_sum['sui_bin_pct']:.1f}% | ParEmot={sample_sum['par_emot_pct']:.1f}% | PeerBully={sample_sum['peer_bully_pct']:.1f}% | AcadDisc={sample_sum['acad_disc_pct']:.1f}%")

# ============================================================================
# 1. MULTI-START BERNOULLI LCA (K = 2..5) ACROSS 7 ECOLOGICAL ADVERSITY INDICATORS
# ============================================================================
lca_cols = ["sleep_dep", "par_phys", "par_emot", "peer_bully", "cyber_vict", "acad_disc", "low_rights"]
X_lca = d[lca_cols].values.astype(np.float64)

def fit_lca(X, K, n_starts=10, max_iter=150, tol=1e-5, seed=42):
    rng = np.random.default_rng(seed)
    n_obs, J = X.shape
    best = None
    for _ in range(n_starts):
        pi = rng.dirichlet(np.ones(K) * 2.0)
        theta = rng.uniform(0.10, 0.80, size=(K, J))
        prev_ll = -np.inf
        for _ in range(max_iter):
            th = np.clip(theta, 1e-5, 1.0 - 1e-5)
            log_p = X @ np.log(th).T + (1.0 - X) @ np.log(1.0 - th).T + np.log(np.clip(pi, 1e-8, 1.0))
            m = log_p.max(axis=1, keepdims=True)
            lse = m + np.log(np.exp(log_p - m).sum(axis=1, keepdims=True))
            ll = float(lse.sum())
            resp = np.exp(log_p - lse)
            Nk = resp.sum(axis=0) + 1e-8
            pi = Nk / n_obs
            theta = (resp.T @ X) / Nk[:, None]
            if abs(ll - prev_ll) < tol:
                break
            prev_ll = ll
        n_par = (K - 1) + K * J
        bic = -2.0 * ll + n_par * np.log(n_obs)
        aic = -2.0 * ll + 2.0 * n_par
        ent = 1.0 - float(-(resp * np.log(np.clip(resp, 1e-12, 1.0))).sum() / (n_obs * np.log(K)))
        if best is None or ll > best["ll"]:
            best = {"K": K, "ll": ll, "bic": bic, "aic": aic, "entropy": ent, "n_par": n_par, "pi": pi, "theta": theta, "resp": resp}
    return best

lca_fit = []
best4 = None
print("\n=== 1. MULTI-START BERNOULLI LCA (K = 2..5) ===")
for K in [2, 3, 4, 5]:
    res = fit_lca(X_lca, K, n_starts=10, seed=200 + K)
    lca_fit.append({k: res[k] for k in ["K", "ll", "bic", "aic", "entropy", "n_par"]})
    print(f"  K={K}: LL={res['ll']:,.1f} | BIC={res['bic']:,.1f} | AIC={res['aic']:,.1f} | Entropy={res['entropy']:.3f}")
    if K == 4:
        best4 = res

cls_raw = best4["resp"].argmax(axis=1)
order = np.argsort([d.loc[cls_raw == k, "dep_bin"].mean() for k in range(4)]) # lowest distress -> highest distress
lca4_profiles = []
for new_k, old_k in enumerate(order):
    w_k = best4["resp"][:, old_k] * d["wt"].values
    m_s = d["sui_bin"].notna().values
    w_ks = w_k[m_s]
    share = float(w_k.sum() / d["wt"].sum() * 100.0)
    probs = [float(best4["theta"][old_k, j]) for j in range(len(lca_cols))]
    prof = {
        "idx": new_k,
        "share_pct": share,
        "item_probs": probs,
        "dep_bin_pct": float(np.average(d["dep_bin"].values, weights=w_k) * 100.0),
        "sui_bin_pct": float(np.average(d.loc[m_s, "sui_bin"].values, weights=w_ks) * 100.0),
        "mean_hap": float(np.average(d["hap"].values, weights=w_k)),
        "mean_sleep": float(np.average(d["slp"].values, weights=w_k)),
        "female_pct": float(np.average(d["female"].values, weights=w_k) * 100.0),
        "high_pct": float(np.average(d["high"].values, weights=w_k) * 100.0),
    }
    lca4_profiles.append(prof)
    print(f"  Class {new_k+1} ({share:4.1f}%): Slp<7={probs[0]*100:4.1f} PPhys={probs[1]*100:4.1f} PEmot={probs[2]*100:4.1f} Bully={probs[3]*100:4.1f} Cyber={probs[4]*100:4.1f} Disc={probs[5]*100:4.1f} LowRgt={probs[6]*100:4.1f} | Dep={prof['dep_bin_pct']:4.1f}% Sui={prof['sui_bin_pct']:4.1f}% Hap={prof['mean_hap']:.2f}")

# ============================================================================
# 2. SLEEP DURATION DOSE-RESPONSE (<=5h, 5-6h, 6-7h, 7-8h, 8-9h, >=9h)
# ============================================================================
print("\n=== 2. SLEEP DURATION DOSE-RESPONSE CURVE (REF: 8-9h) ===")
bins = [0.0, 5.5, 6.5, 7.5, 8.5, 9.5, 20.0]
lbls = ["<=5.5h", "5.5–6.5h", "6.5–7.5h", "7.5–8.5h", "8.5–9.5h", ">=9.5h"]
d["slp_bin"] = pd.cut(d["slp"], bins=bins, labels=lbls, right=False).astype(str)
d_mh["slp_bin"] = pd.cut(d_mh["slp"], bins=bins, labels=lbls, right=False).astype(str)

cov_slp = ["female", "mid", "high", "mid_ses", "low_ses", "heavy_std", "par_phys", "par_emot", "peer_bully", "cyber_vict", "acad_disc", "par_respect", "tch_respect"] + [f"y_{y}" for y in range(2019, 2025)]
ref_bin = "8.5–9.5h"
X_s = d[cov_slp].copy()
for lb in lbls:
    if lb != ref_bin:
        X_s[f"s_{lb}"] = (d["slp_bin"] == lb).astype(float)
m_slp_dep = sm.WLS(d["dep_bin"], sm.add_constant(X_s), weights=d["w_norm"]).fit(cov_type="HC3")
m_slp_hap = sm.WLS(d["hap"], sm.add_constant(X_s), weights=d["w_norm"]).fit(cov_type="HC3")

cov_slp_mh = [c for c in cov_slp if c != "mid"]
X_sm = d_mh[cov_slp_mh].copy()
for lb in lbls:
    if lb != ref_bin:
        X_sm[f"s_{lb}"] = (d_mh["slp_bin"] == lb).astype(float)
m_slp_sui = sm.WLS(d_mh["sui_bin"], sm.add_constant(X_sm), weights=d_mh["w_norm"]).fit(cov_type="HC3")

sleep_dose = {}
for lb in lbls:
    sub = d[d["slp_bin"] == lb]
    subm = d_mh[d_mh["slp_bin"] == lb]
    sleep_dose[lb] = {
        "n_all": int(len(sub)), "n_mh": int(len(subm)),
        "raw_dep_pct": wmean(sub["dep_bin"], sub["wt"]) * 100.0,
        "raw_sui_pct": wmean(subm["sui_bin"], subm["wt"]) * 100.0 if len(subm) > 0 else np.nan,
        "raw_hap": wmean(sub["hap"], sub["wt"]),
        "adj_dep_pp": 0.0 if lb == ref_bin else float(m_slp_dep.params[f"s_{lb}"] * 100.0),
        "adj_dep_se": 0.0 if lb == ref_bin else float(m_slp_dep.bse[f"s_{lb}"] * 100.0),
        "adj_sui_pp": 0.0 if lb == ref_bin else float(m_slp_sui.params[f"s_{lb}"] * 100.0),
        "adj_sui_se": 0.0 if lb == ref_bin else float(m_slp_sui.bse[f"s_{lb}"] * 100.0),
        "adj_hap":    0.0 if lb == ref_bin else float(m_slp_hap.params[f"s_{lb}"]),
        "adj_hap_se": 0.0 if lb == ref_bin else float(m_slp_hap.bse[f"s_{lb}"]),
    }
    sd = sleep_dose[lb]
    print(f"  {lb:9s} (n={sd['n_all']:5d}): Dep={sd['raw_dep_pct']:4.1f}% (adj {sd['adj_dep_pp']:+5.1f}pp) | Sui(MH)={sd['raw_sui_pct']:4.1f}% (adj {sd['adj_sui_pp']:+5.1f}pp) | Hap={sd['raw_hap']:.2f} ({sd['adj_hap']:+.3f})")

# ============================================================================
# 3. 5-FOLD CROSS-FITTED DR-AIPW CAUSAL MECHANISMS + OSTER / RV / E-VALUE
# ============================================================================
print("\n=== 3. 5-FOLD CROSS-FITTED DR-AIPW CAUSAL MECHANISMS ===")
base_all = ["female", "mid", "high", "mid_ses", "low_ses", "heavy_std"] + [f"y_{y}" for y in range(2019, 2025)]
base_mh  = ["female", "high", "mid_ses", "low_ses", "heavy_std"] + [f"y_{y}" for y in range(2019, 2025)]
all_exp = ["par_emot", "par_phys", "peer_bully", "cyber_vict", "acad_disc", "sleep_dep", "par_respect", "tch_respect"]

causal_specs = [
    ("par_emot_sui",  d_mh, "par_emot",    "sui_bin", base_mh  + [e for e in all_exp if e != "par_emot"],    "Parental Emotional Abuse -> Suicidal Ideation"),
    ("par_emot_dep",  d,    "par_emot",    "dep_bin", base_all + [e for e in all_exp if e != "par_emot"],    "Parental Emotional Abuse -> Depressive Mood"),
    ("par_phys_sui",  d_mh, "par_phys",    "sui_bin", base_mh  + [e for e in all_exp if e != "par_phys"],    "Parental Physical Punishment -> Suicidal Ideation"),
    ("bully_sui",     d_mh, "peer_bully",  "sui_bin", base_mh  + [e for e in all_exp if e != "peer_bully"],  "Peer Bullying -> Suicidal Ideation"),
    ("cyber_sui",     d_mh, "cyber_vict",  "sui_bin", base_mh  + [e for e in all_exp if e != "cyber_vict"],  "Cyberbullying -> Suicidal Ideation"),
    ("disc_sui",      d_mh, "acad_disc",   "sui_bin", base_mh  + [e for e in all_exp if e != "acad_disc"],   "Academic Discrimination -> Suicidal Ideation"),
    ("sleep_sui",     d_mh, "sleep_dep",   "sui_bin", base_mh  + [e for e in all_exp if e != "sleep_dep"],   "Sleep Deprivation (<7h) -> Suicidal Ideation"),
    ("sleep_dep",     d,    "sleep_dep",   "dep_bin", base_all + [e for e in all_exp if e != "sleep_dep"],   "Sleep Deprivation (<7h) -> Depressive Mood"),
    ("par_resp_sui",  d_mh, "par_respect", "sui_bin", base_mh  + [e for e in all_exp if e != "par_respect"], "Parental Voice Respect -> Suicidal Ideation"),
    ("tch_resp_sui",  d_mh, "tch_respect", "sui_bin", base_mh  + [e for e in all_exp if e != "tch_respect"], "Teacher Respect -> Suicidal Ideation"),
    ("par_resp_hap",  d,    "par_respect", "hap",     base_all + [e for e in all_exp if e != "par_respect"], "Parental Voice Respect -> Subjective Happiness"),
    ("tch_resp_hap",  d,    "tch_respect", "hap",     base_all + [e for e in all_exp if e != "tch_respect"], "Teacher Respect -> Subjective Happiness"),
]

causal_aipw = {}
for cid, df_sub, tr, oc, ccols, lbl in causal_specs:
    res = cross_fitted_dml_aipw(df_sub[ccols], df_sub[tr], df_sub[oc], sample_weight=df_sub["w_norm"], n_splits=5, seed=42)
    m_sh = sm.WLS(df_sub[oc], sm.add_constant(df_sub[[tr]]), weights=df_sub["w_norm"]).fit()
    m_lg = sm.WLS(df_sub[oc], sm.add_constant(df_sub[[tr] + ccols]), weights=df_sub["w_norm"]).fit(cov_type="HC3")
    y_sd = float(df_sub[oc].std())
    sens = cinelli_hazlett_and_oster(
        float(m_sh.params[tr]), float(m_sh.rsquared),
        float(m_lg.params[tr]), float(m_lg.rsquared),
        float(m_lg.bse[tr]), int(m_lg.df_resid), sd_y=y_sd
    )
    smd = float(res["dml_ate"] / y_sd)
    causal_aipw[cid] = {
        "label": lbl, "n": int(len(df_sub)), "y_sd": y_sd,
        "ate": float(res["dml_ate"]), "se": float(res["dml_se"]),
        "ci_lo": float(res["dml_ci_lo"]), "ci_hi": float(res["dml_ci_hi"]),
        "p": float(res["dml_p"]), "smd": smd,
        "oster_delta": float(sens["oster_delta"]),
        "rv_q1_pct": float(sens["rv_q1_pct"]),
        "rv_q1_a05_pct": float(sens["rv_q1_a05_pct"]),
        "e_val": float(sens["e_value"]),
        "e_val_ci": float(sens["e_value_ci"]),
    }
    c = causal_aipw[cid]
    print(f"  {lbl:50s} | ATE={c['ate']:+.3f} (SMD={c['smd']:+.2f}) | Oster={c['oster_delta']:6.2f} | RV={c['rv_q1_pct']:4.1f}% | E={c['e_val']:.2f}")

# ============================================================================
# 4. 7-YEAR PANDEMIC TRAJECTORY (2018-2024) & OAXACA-BLINDER DECOMPOSITIONS
# ============================================================================
print("\n=== 4. 7-YEAR PANDEMIC TRAJECTORY (2018–2024) ===")
annual = {}
for yv in range(2018, 2025):
    g = d[d["yr"] == yv]
    gm = d_mh[d_mh["yr"] == yv]
    gm_f = gm[gm["female"] == 1]; gm_m = gm[gm["female"] == 0]
    annual[str(yv)] = {
        "n_all": int(len(g)), "n_mh": int(len(gm)),
        "sleep_mean": wmean(g["slp"], g["wt"]),
        "dep_pct": wmean(g["dep_bin"], g["wt"]) * 100.0,
        "sui_pct": wmean(gm["sui_bin"], gm["wt"]) * 100.0,
        "sui_girls_pct": wmean(gm_f["sui_bin"], gm_f["wt"]) * 100.0,
        "sui_boys_pct": wmean(gm_m["sui_bin"], gm_m["wt"]) * 100.0,
        "hap_mean": wmean(g["hap"], g["wt"]),
        "par_emot_pct": wmean(g["par_emot"], g["wt"]) * 100.0,
    }
    a = annual[str(yv)]
    print(f"  {yv}: Sleep={a['sleep_mean']:.2f}h | Dep={a['dep_pct']:4.1f}% | Sui={a['sui_pct']:4.1f}% (Girls {a['sui_girls_pct']:4.1f}% vs Boys {a['sui_boys_pct']:4.1f}%) | Hap={a['hap_mean']:.2f}")

print("\n=== 5. OAXACA-BLINDER DECOMPOSITIONS ===")
def oaxaca_pooled(df_in, group_col, y_col, x_cols, w_col="w_norm"):
    g1 = df_in[df_in[group_col] == 1]
    g0 = df_in[df_in[group_col] == 0]
    m_p = sm.WLS(df_in[y_col], sm.add_constant(df_in[x_cols + [group_col]]), weights=df_in[w_col]).fit()
    b_p = m_p.params[x_cols]
    y1 = float(np.average(g1[y_col], weights=g1[w_col]))
    y0 = float(np.average(g0[y_col], weights=g0[w_col]))
    raw = y1 - y0
    by_var = {xc: float((np.average(g1[xc], weights=g1[w_col]) - np.average(g0[xc], weights=g0[w_col])) * b_p[xc]) for xc in x_cols}
    expl = float(sum(by_var.values()))
    return {
        "y1": y1, "y0": y0, "raw_gap": raw, "explained": expl, "unexplained": float(raw - expl),
        "explained_pct": float(expl / raw * 100.0) if abs(raw) > 1e-9 else 0.0,
        "unexplained_pct": float((raw - expl) / raw * 100.0) if abs(raw) > 1e-9 else 0.0,
        "by_var": by_var,
    }

ox_sex_sui = oaxaca_pooled(d_mh, "female", "sui_bin", ["high", "mid_ses", "low_ses", "slp", "heavy_std", "par_emot", "par_phys", "peer_bully", "cyber_vict", "acad_disc", "par_respect", "tch_respect"])
ox_sex_dep = oaxaca_pooled(d, "female", "dep_bin", ["mid", "high", "mid_ses", "low_ses", "slp", "heavy_std", "par_emot", "par_phys", "peer_bully", "cyber_vict", "acad_disc", "par_respect", "tch_respect"])
sub_ses = d_mh[(d_mh["low_ses"] == 1) | (d_mh["high_ses"] == 1)].copy()
ox_ses_sui = oaxaca_pooled(sub_ses, "low_ses", "sui_bin", ["female", "high", "slp", "heavy_std", "par_emot", "par_phys", "peer_bully", "cyber_vict", "acad_disc", "par_respect", "tch_respect"])
sub_hs = d[(d["high"] == 1) | (d["elem"] == 1)].copy()
ox_hs_dep = oaxaca_pooled(sub_hs, "high", "dep_bin", ["female", "mid_ses", "low_ses", "slp", "heavy_std", "par_emot", "par_phys", "peer_bully", "cyber_vict", "acad_disc", "par_respect", "tch_respect"])

oaxaca = {"sex_sui": ox_sex_sui, "sex_dep": ox_sex_dep, "ses_sui": ox_ses_sui, "hs_elem_dep": ox_hs_dep}
for k, v in oaxaca.items():
    print(f"  {k:12s}: y1={v['y1']*100:4.1f}% vs y0={v['y0']*100:4.1f}% | raw={v['raw_gap']*100:+5.1f}pp | expl={v['explained']*100:+5.1f}pp ({v['explained_pct']:5.1f}%) | unexpl={v['unexplained']*100:+5.1f}pp")

OUT = {
    "sample": sample_sum,
    "lca_fit": lca_fit,
    "lca4_profiles": lca4_profiles,
    "sleep_dose": sleep_dose,
    "causal_aipw": causal_aipw,
    "annual_2018_2024": annual,
    "oaxaca": oaxaca,
}
out_p = os.path.join(RDIR, "w2_p5_04_master_results.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
print("\n[SAVED]", out_p)
