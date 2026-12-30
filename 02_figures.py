#!/usr/bin/env python3
"""
Generate 4 publication-grade 300-DPI Figures for W2-P5-4:
  Fig 1: Four-Class UNCRC Multi-Context Ecological Adversity LCA Profile Plot (2018–2024; N = 56,702)
         
  Fig 2: (A) Covariate-Adjusted Sleep Duration Dose-Response Curve (<=5.5h to >=9.5h) &
         (B) 5-Fold Cross-Fitted DR-AIPW Causal Hierarchy (Risks vs UNCRC Protective Shields)
  Fig 3: Seven-Year Adolescent Mental-Health & Sleep Surveillance (2018–2024: Pre-COVID, COVID, Post-COVID)
  Fig 4: Oaxaca-Blinder Decompositions of High-School Depression Surge (+20.1 pp) & Low-SES Suicidality Gap (+21.2 pp)
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# paths are set through environment variables
PDIR = os.environ.get("PROJECT_DIR", ".")
R = json.load(open(os.path.join(PDIR, "02_results/w2_p5_04_master_results.json"), encoding="utf-8"))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(PDIR, "03_figures"))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#008080"
CRIMSON = "#B22222"
AMBER = "#D97706"
SLATE = "#475569"
PURPLE = "#6D28D9"

# ============================================================================
# FIGURE 1: Four-Class UNCRC Multi-Context Ecological Adversity LCA (N=56,702)
# ============================================================================
fig, ax = plt.subplots(figsize=(12.6, 5.7))
item_lbls = ["Short Sleep\n(<7 h/night)", "Parental Physical\nPunishment", "Parental Emotional\nAbuse",
             "School Peer\nBullying", "Online\nCyberbullying", "Academic\nDiscrimination",
             "Low Rights\nRespect"]
xl = np.arange(7)
ax.axvspan(-0.45, 2.45, color="#EFF6FF", alpha=0.52, zorder=0)
ax.axvspan(2.55, 6.45, color="#FEF2F2", alpha=0.48, zorder=0)
ax.axvline(2.5, color="#94A3B8", ls="--", lw=1.1)

LP = R["lca4_profiles"]
styles = [
    (TEAL,    "-o",  f"Class 1: Low adversity ({LP[0]['share_pct']:.1f}% | Dep {LP[0]['dep_bin_pct']:.1f}%, Sui {LP[0]['sui_bin_pct']:.1f}%, Hap {LP[0]['mean_hap']:.2f})"),
    (NAVY,    "--s", f"Class 2: Short sleep ({LP[1]['share_pct']:.1f}% | Dep {LP[1]['dep_bin_pct']:.1f}%, Sui {LP[1]['sui_bin_pct']:.1f}%, Hap {LP[1]['mean_hap']:.2f})"),
    (AMBER,   "-.D", f"Class 3: Home adversity ({LP[2]['share_pct']:.1f}% | Dep {LP[2]['dep_bin_pct']:.1f}%, Sui {LP[2]['sui_bin_pct']:.1f}%, Hap {LP[2]['mean_hap']:.2f})"),
    (CRIMSON, ":^",  f"Class 4: Home, school and online adversity ({LP[3]['share_pct']:.1f}% | Dep {LP[3]['dep_bin_pct']:.1f}%, Sui {LP[3]['sui_bin_pct']:.1f}%, Hap {LP[3]['mean_hap']:.2f})"),
]
for prof, (col, fmt, lbl) in zip(LP, styles):
    ax.plot(xl, np.array(prof["item_probs"]) * 100.0, fmt, color=col, lw=2.4, ms=6.8, label=lbl, zorder=3)

ax.text(1.0, 105.0, "Sleep & Family Context", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=NAVY)
ax.text(4.5, 105.0, "Peer, Cyber, & School Context", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=CRIMSON)
ax.set_xticks(xl); ax.set_xticklabels(item_lbls, fontsize=8.6)
ax.set_xlim(-0.45, 6.45)
ax.set_ylim(-3, 117)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("Adversity Endorsement Probability (%)")
ax.set_title("Four adversity profiles among 56,702 Korean students, 2018–2024", pad=14)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
ax.grid(axis="y", alpha=0.22, ls=":")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "Fig1_LCA_4Class_UNCRC_Youth_Adversity.png"))
plt.close()

# ============================================================================
# FIGURE 2: (A) Sleep Duration Dose-Response & (B) 5-Fold DR-AIPW Hierarchy
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [0.98, 1.20]})

bins = ["<=5.5h", "5.5–6.5h", "6.5–7.5h", "7.5–8.5h", "8.5–9.5h", ">=9.5h"]
xs = np.arange(len(bins))
SD = R["sleep_dose"]
dep_b = [SD[b]["adj_dep_pp"] for b in bins]
dep_s = [SD[b]["adj_dep_se"] for b in bins]
sui_b = [SD[b]["adj_sui_pp"] for b in bins]
sui_s = [SD[b]["adj_sui_se"] for b in bins]

ax1.errorbar(xs, dep_b, yerr=[1.96*s for s in dep_s], fmt="-o", color=NAVY, lw=2.3, ms=6.2, capsize=3.2, label="Frequent Depressive Mood (pp, All Youth)")
ax1.errorbar(xs, sui_b, yerr=[1.96*s for s in sui_s], fmt="--s", color=CRIMSON, lw=2.2, ms=6.0, capsize=3.2, label="Past-Year Suicidal Ideation (pp, Mid/High)")
for i in [0, 1, 2, 3]:
    ax1.text(xs[i], dep_b[i] + 1.96*dep_s[i] + 0.55, f"+{dep_b[i]:.1f}", ha="center", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
    ax1.text(xs[i], sui_b[i] - 1.96*sui_s[i] - 0.65, f"+{sui_b[i]:.1f}", ha="center", va="top", fontsize=7.8, color=CRIMSON, fontweight="bold")
ax1.axhline(0.0, color="#64748B", ls=":", lw=1.0)
ax1.set_xticks(xs); ax1.set_xticklabels(["<5.5h"] + bins[1:-1] + ["≥9.5h"], fontsize=8.4)
ax1.set_xlabel("Average Nightly Sleep Duration (Ref: 8.5–9.5h)")
ax1.set_ylim(-3.8, 19.8)
ax1.set_ylabel("Adjusted Excess Risk vs. 8.5–9.5h (pp, 95% CI)")
ax1.set_title("A. Nightly sleep duration", pad=10, fontsize=9.8)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)
ax1.grid(alpha=0.22, ls=":")

# Panel B: 5-Fold DR-AIPW Causal Hierarchy on Suicidal Ideation (N=38,792)
CA = R["causal_aipw"]
c_specs = [
    ("disc_sui",     "Academic discrimination",      CRIMSON),
    ("cyber_sui",    "Online verbal abuse",         AMBER),
    ("sleep_sui",    "Short sleep (<7 h)",      NAVY),
    ("tch_resp_sui", "Teachers respect students",     TEAL),
    ("par_resp_sui", "Parents respect child's view", TEAL),
]
yb = np.arange(len(c_specs))[::-1]
for yi, (cid, lbl, col) in zip(yb, c_specs):
    c = CA[cid]
    ate_pp = c["ate"] * 100.0; se_pp = c["se"] * 100.0
    ax2.errorbar(ate_pp, yi, xerr=1.96*se_pp, fmt="o", color=col, capsize=3.0, ms=6.2, lw=1.9)
    ax2.text(1.02, yi, f"{ate_pp:+5.1f} pp | RV {c['rv_q1_pct']:.1f}% | E={c['e_val']:.2f}",
             transform=ax2.get_yaxis_transform(), va="center", ha="left", fontsize=7.9, color="#1E293B")
ax2.axvline(0.0, color="#334155", ls="--", lw=1.0)
ax2.axhline(1.5, color="#CBD5E1", ls=":", lw=1.0)
ax2.set_yticks(yb); ax2.set_yticklabels([s[1] for s in c_specs], fontsize=8.3)
ax2.set_xlim(-17.5, 19.5)
ax2.set_xlabel("Adjusted difference in suicidal ideation (pp, 95% CI)")
ax2.set_title("B. Mutually adjusted differences", pad=10, fontsize=9.8)
ax2.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.4)
fig.subplots_adjust(right=0.79)
plt.savefig(os.path.join(FIG_DIR, "Fig2_Sleep_DoseResponse_and_DRAIPW_Hierarchy.png"))
plt.close()

# ============================================================================
# FIGURE 3: Seven-Year Pandemic Trajectory (2018-2024)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1))
yrs = [str(y) for y in range(2018, 2025)]
xy = np.arange(len(yrs))
AN = R["annual_2018_2024"]

sg = [AN[y]["sui_girls_pct"] for y in yrs]
sb = [AN[y]["sui_boys_pct"] for y in yrs]
dp = [AN[y]["dep_pct"] for y in yrs]

ax1.axvspan(1.5, 3.5, color="#FEF3C7", alpha=0.60, zorder=0, label="COVID-19 period (2020–2021)")
ax1.plot(xy, sg, "-o", color=CRIMSON, lw=2.3, ms=6.0, label="Girls Suicidal Ideation (%, Mid/High)")
ax1.plot(xy, dp, "--s", color=NAVY, lw=2.2, ms=5.8, label="Overall Depressive Mood (%, All Youth)")
ax1.plot(xy, sb, "-.^", color=TEAL, lw=2.2, ms=6.0, label="Boys Suicidal Ideation (%, Mid/High)")
for i in range(len(yrs)):
    ax1.text(xy[i], sg[i] + 1.4, f"{sg[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color=CRIMSON, fontweight="bold")
    ax1.text(xy[i], sb[i] - 1.8, f"{sb[i]:.1f}", ha="center", va="top", fontsize=7.6, color=TEAL, fontweight="bold")
ax1.text(6, dp[6] + 1.3, f"{dp[6]:.1f}", ha="center", va="bottom", fontsize=7.6, color=NAVY, fontweight="bold")
ax1.text(2, dp[2] + 1.2, f"{dp[2]:.1f}", ha="center", va="bottom", fontsize=7.6, color=NAVY, fontweight="bold")
ax1.set_xticks(xy); ax1.set_xticklabels(yrs, fontsize=8.6)
ax1.set_ylim(12, 62)
ax1.set_ylabel("Survey-Weighted Prevalence (%)")
ax1.set_title("A. Annual prevalence, 2018–2024", pad=10, fontsize=9.8)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.7)
ax1.grid(axis="y", alpha=0.22, ls=":")

# Panel B: School-Level Sleep Cliff & Post-Pandemic Emotional Abuse
bars_s = [R["sample"]["sleep_elem"], R["sample"]["sleep_mid"], R["sample"]["sleep_high"]]
b_lbls = ["Elementary\n(Grades 4–6)", "Middle School\n(Grades 7–9)", "High School\n(Grades 10–12)"]
b_cols = [TEAL, NAVY, CRIMSON]
xb = np.arange(3)
ax2.bar(xb, bars_s, width=0.52, color=b_cols, alpha=0.90)
for xi0, v in zip(xb, bars_s):
    ax2.text(xi0, v + 0.16, f"{v:.2f} hrs", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1E293B")
ax2.axhline(8.0, color=AMBER, ls="--", lw=1.4, label="8 hours (commonly advised minimum for adolescents)")
ax2.set_xticks(xb); ax2.set_xticklabels(b_lbls, fontsize=8.8)
ax2.set_ylim(0, 10.6)
ax2.set_ylabel("Survey-Weighted Mean Nightly Sleep (Hours)")
ax2.set_title("B. Mean nightly sleep by school level", pad=10, fontsize=9.8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)
ax2.grid(axis="y", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.4)
plt.savefig(os.path.join(FIG_DIR, "Fig3_7Year_Trajectory_and_Sleep_Cliff.png"))
plt.close()

# ============================================================================
# FIGURE 4: Oaxaca-Blinder Decompositions (High School & Low-SES Gaps)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

ox_hs = R["oaxaca"]["hs_elem_dep"]
bv_hs = ox_hs["by_var"]
comps1 = [
    ("Total High vs. Elem Gap", ox_hs["raw_gap"]*100, NAVY),
    ("Explained part (51.2%)", ox_hs["explained"]*100, TEAL),
    ("  Nightly sleep duration", bv_hs["slp"]*100, "#0D9488"),
    ("  Academic Discrimination", bv_hs["acad_disc"]*100, "#0D9488"),
    ("  Household SES Gradient", (bv_hs["mid_ses"]+bv_hs["low_ses"])*100, "#0D9488"),
    ("  Peer and online victimisation", (bv_hs["peer_bully"]+bv_hs["cyber_vict"])*100, AMBER),
    ("Unexplained part", ox_hs["unexplained"]*100, CRIMSON),
]
y1 = np.arange(len(comps1))[::-1]
for yi, (lbl, val, col) in zip(y1, comps1):
    ax1.barh(yi, val, height=0.60, color=col, alpha=0.90)
    dx = 0.55 if val >= 0 else -0.55
    ha = "left" if val >= 0 else "right"
    ax1.text(val + dx, yi, f"{val:+.1f} pp", va="center", ha=ha, fontsize=8.1, fontweight="bold", color="#1E293B")
ax1.axvline(0.0, color="#334155", lw=1.0)
ax1.set_yticks(y1); ax1.set_yticklabels([c[0] for c in comps1], fontsize=8.5)
ax1.set_xlim(-6.2, 26.5)
ax1.set_xlabel("Contribution to High School vs. Elementary Depression Gap (pp)")
ax1.set_title("A. High vs. elementary school, depressive mood", pad=10, fontsize=9.6)
ax1.grid(axis="x", alpha=0.22, ls=":")

ox_ses = R["oaxaca"]["ses_sui"]
bv_ses = ox_ses["by_var"]
comps2 = [
    ("Total Low vs. High SES Gap", ox_ses["raw_gap"]*100, NAVY),
    ("Explained part (41.0%)", ox_ses["explained"]*100, TEAL),
    ("  Academic Discrimination", bv_ses["acad_disc"]*100, "#0D9488"),
    ("  Parental verbal or physical abuse", (bv_ses["par_emot"]+bv_ses["par_phys"])*100, "#0D9488"),
    ("  Lower respect", (bv_ses["par_respect"]+bv_ses["tch_respect"])*100, "#0D9488"),
    ("  Peer & Cyber Bullying", (bv_ses["peer_bully"]+bv_ses["cyber_vict"])*100, "#0D9488"),
    ("  Shorter Sleep & Demographics", (bv_ses["slp"]+bv_ses["female"]+bv_ses["high"]+bv_ses["heavy_std"])*100, "#0D9488"),
    ("Unexplained part", ox_ses["unexplained"]*100, CRIMSON),
]
y2 = np.arange(len(comps2))[::-1]
for yi, (lbl, val, col) in zip(y2, comps2):
    ax2.barh(yi, val, height=0.60, color=col, alpha=0.90)
    dx = 0.55 if val >= 0 else -0.55
    ha = "left" if val >= 0 else "right"
    ax2.text(val + dx, yi, f"{val:+.1f} pp", va="center", ha=ha, fontsize=8.1, fontweight="bold", color="#1E293B")
ax2.axvline(0.0, color="#334155", lw=1.0)
ax2.set_yticks(y2); ax2.set_yticklabels([c[0] for c in comps2], fontsize=8.4)
ax2.set_xlim(-1.5, 27.5)
ax2.set_xlabel("Contribution to Low-SES vs. High-SES Suicidality Gap (pp)")
ax2.set_title("B. Low vs. high SES, suicidal ideation", pad=10, fontsize=9.6)
ax2.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig4_OaxacaBlinder_School_and_SES_Gaps.png"))
plt.close()
print("[OK] Generated all 4 300-DPI Figures in", FIG_DIR)
