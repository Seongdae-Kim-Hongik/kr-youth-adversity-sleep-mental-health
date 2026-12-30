#!/usr/bin/env python3
"""
W2-P5-4 analysis script
Dataset: Korea National Youth Rights Survey (아동청소년인권실태조사_총괄.parquet; 7 consecutive waves 2018–2024; N ~ 62,000)
  1. Multi-Start Bernoulli LCA (K = 2..5) across 7 UNCRC Multi-Context Ecological Rights & Adversity Indicators
  2. Covariate-Adjusted Sleep Duration Dose-Response Curve (<=5h to >=9h) across Depressive Mood, Suicidal Ideation & Happiness
  3. 5-Fold Cross-Fitted HistGradientBoosting DR-AIPW Causal Returns + Oster delta / Cinelli-Hazlett RV / E-Value
  4. Seven-Year Pandemic Trajectory (2018–2024) & Survey-Weighted Oaxaca-Blinder Decompositions (Gender, School Transition, SES)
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

# Restrict to 7 continuous waves with harmonized continuous sleep hours (2018–2024)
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

p_ab, _  = get_coalesced(lambda c: ("부모" in c) and ("신체적_벌" in c or "신체적_체벌" in c) and ("선생님으로부터" not in c), max_valid=6.0)
p_em, _  = get_coalesced(lambda c: ("부모" in c) and ("정서적인_공격_부모님" in c or "모욕적인_말(욕설)" in c) and ("선생님으로부터" not in c) and ("신체적_벌_부모" not in c), max_valid=6.0)
bul_v, _ = get_coalesced(lambda c: ("심한_욕설이나_모욕" in c) and ("인터넷" not in c) and ("사이버" not in c) and ("가해" not in c), max_valid=6.0)
bul_o, _ = get_coalesced(lambda c: ("따돌림" in c) and ("인터넷" not in c) and ("사이버" not in c) and ("가해" not in c), max_valid=6.0)
p_rs, _  = get_coalesced(lambda c: ("집안의_중요한_문제" in c) and ("존중" in c), max_valid=5.0)
t_rs, _  = get_coalesced(lambda c: ("선생님은_학생들을_존중" in c), max_valid=5.0)
disc, _  = get_coalesced(lambda c: ("공부를_못한다는" in c) and ("차별" in c) and ("차별한" not in c) and ("이유로_차별" in c), max_valid=6.0)

df = pd.DataFrame({
    "yr": yr_s, "wt": wt, "sex": sex, "sch": sch, "ses": ses,
    "hap": hap, "sui": sui, "dep": dep, "anx": anx, "slp": slp, "std": std,
    "p_ab": p_ab, "p_em": p_em, "bul_v": bul_v, "bul_o": bul_o,
    "p_rs": p_rs, "t_rs": t_rs, "disc": disc,
})

# Forensic wave coverage check!
print("=== WAVE COVERAGE AUDIT (2018–2024) ===")
for yv, g in df.groupby("yr"):
    print(f"  {yv} (n={len(g):4d}): sch={g['sch'].notna().sum():4d} slp={g['slp'].notna().sum():4d} dep={g['dep'].notna().sum():4d} sui={g['sui'].notna().sum():4d} hap={g['hap'].notna().sum():4d} p_ab={g['p_ab'].notna().sum():4d} p_em={g['p_em'].notna().sum():4d} bul={g['bul_v'].notna().sum():4d} disc={g['disc'].notna().sum():4d}")

# Check exact columns that had missing years (e.g. 2023 disc or 2020 p_ab/p_em)
for name, colname in [("p_ab", "p_ab"), ("p_em", "p_em"), ("disc", "disc"), ("bul_v", "bul_v"), ("sch", "sch")]:
    miss_yrs = [int(yv) for yv, g in df.groupby("yr") if g[colname].notna().sum() < 1000]
    if miss_yrs:
        print(f"  [WARN] {name} missing in years: {miss_yrs}")
        for my in miss_yrs:
            mm = (yr == my).values
            cands = [c for c in cols if t[c].to_pandas()[mm].notna().sum() > 3000 and any(k in c for k in ["부모", "체벌", "욕설", "공부", "차별", "따돌림", "학교"])]
            print(f"    {my} candidates ({len(cands)}): {cands[:8]}")
EOF