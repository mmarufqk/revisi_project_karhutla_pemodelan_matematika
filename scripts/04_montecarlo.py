"""
04_montecarlo.py
================
Refit regresi pada seluruh data valid (1997-2025 atau 1998-2025 jika lag1),
lalu Monte Carlo residual bootstrap untuk prediksi 2026.

Strategi X_2026:
- lag0 -> rata-rata historis (tahun 2026 belum diketahui)
- lag1 -> nilai aktual 2025 (sudah diketahui)

Output:
  output/04_hasil_montecarlo.csv
  output/04_residual_summary.csv
  output/04_plot_risiko.png
  output/04_plot_distribusi.png
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Seed untuk reproducibility
np.random.seed(42)
M = 10_000

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE, "data_processed")
OUT  = os.path.join(BASE, "output")

df = pd.read_csv(os.path.join(PROC, "panel.csv"))
terpilih = pd.read_csv(os.path.join(OUT, "02_spearman_terpilih.csv"))
eval_df = pd.read_csv(os.path.join(OUT, "03_evaluasi_model.csv"))

LABEL_PROV = {
    "kalbar": "Kalimantan Barat", "kalteng": "Kalimantan Tengah",
    "kalsel": "Kalimantan Selatan", "kaltim": "Kalimantan Timur",
    "kalut": "Kalimantan Utara",
}
URUT = ["kalbar", "kalteng", "kalsel", "kaltim", "kalut"]

hasil = []
residual_summary = []

for kode in URUT:
    prov = LABEL_PROV[kode]
    g = df[df["kode"] == kode].sort_values("tahun").reset_index(drop=True)

    lag_p = int(terpilih[(terpilih["kode"] == kode) & (terpilih["variabel"] == "rain_total_mm")]["lag"].iloc[0])
    lag_t = int(terpilih[(terpilih["kode"] == kode) & (terpilih["variabel"] == "tmax_mean")]["lag"].iloc[0])
    col_p = f"rain_total_mm_lag{lag_p}"
    col_t = f"tmax_mean_lag{lag_t}"

    # Data refit: drop NaN (kalau ada lag1 di 2015)
    d = g[["tahun", "luas_karhutla_ha", col_p, col_t]].dropna().copy()
    d["Y_log"] = np.log(d["luas_karhutla_ha"] + 1.0)

    X = sm.add_constant(d[[col_p, col_t]].astype(float))
    model = sm.OLS(d["Y_log"], X).fit()
    residuals = model.resid.values

    
    # X_2026
    if lag_p == 0:
        x_p_2026 = float(d[col_p].mean())
        sumber_p = "mean_historis"
    else:
        x_p_2026 = float(
            g.loc[g["tahun"] == 2025, "rain_total_mm"].iloc[0]
        )
        sumber_p = "aktual_2025"

    if lag_t == 0:
        x_t_2026 = float(d[col_t].mean())
        sumber_t = "mean_historis"
    else:
        x_t_2026 = float(
            g.loc[g["tahun"] == 2025, "tmax_mean"].iloc[0]
        )
        sumber_t = "aktual_2025"

    # Point forecast deterministik (skala asli)
    y_star_2026 = (float(model.params["const"])
                   + float(model.params[col_p]) * x_p_2026
                   + float(model.params[col_t]) * x_t_2026)
    y_point_2026 = max(0.0, np.exp(y_star_2026) - 1.0)

    # Monte Carlo residual bootstrap
    e_samples = np.random.choice(residuals, size=M, replace=True)
    y_star_sim = y_star_2026 + e_samples
    y_sim = np.maximum(0.0, np.exp(y_star_sim) - 1.0)

    median_sim = float(np.median(y_sim))
    mean_sim = float(np.mean(y_sim))
    pi_10 = float(np.percentile(y_sim, 10))
    pi_90 = float(np.percentile(y_sim, 90))

    # Threshold = mean training 1997-2020 (dari script 03)
    threshold = float(eval_df[eval_df["kode"] == kode]["baseline_ha"].iloc[0])
    prob_gt = float(np.mean(y_sim > threshold))

    hasil.append({
        "kode": kode, "provinsi": prov,
        "lag_hujan": lag_p, "lag_suhu": lag_t,
        "n_refit": int(len(d)),
        "X_hujan_2026": x_p_2026, "sumber_hujan": sumber_p,
        "X_suhu_2026": x_t_2026, "sumber_suhu": sumber_t,
        "pred_deterministik_ha": y_point_2026,
        "median_MC_ha": median_sim,
        "mean_MC_ha": mean_sim,
        "PI80_lower_ha": pi_10,
        "PI80_upper_ha": pi_90,
        "threshold_ha": threshold,
        "prob_melewati_threshold": prob_gt,
        "r_squared_refit": float(model.rsquared),
    })

    residual_summary.append({
        "kode": kode, "provinsi": prov,
        "n_residual": len(residuals),
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals, ddof=1)),
        "min_residual": float(np.min(residuals)),
        "max_residual": float(np.max(residuals)),
    })

    # Simpan simulasi untuk histogram
    np.save(os.path.join(OUT, f"04_sim_{kode}.npy"), y_sim)

df_hasil = pd.DataFrame(hasil)
df_res = pd.DataFrame(residual_summary)
df_hasil.to_csv(os.path.join(OUT, "04_hasil_montecarlo.csv"), index=False)
df_res.to_csv(os.path.join(OUT, "04_residual_summary.csv"), index=False)

print("=== HASIL MONTE CARLO 2026 (M = %d) ===" % M)
show = df_hasil[["kode", "lag_hujan", "lag_suhu", "pred_deterministik_ha",
                 "median_MC_ha", "PI80_lower_ha", "PI80_upper_ha",
                 "threshold_ha", "prob_melewati_threshold"]].copy()
for c in ["pred_deterministik_ha", "median_MC_ha", "PI80_lower_ha",
          "PI80_upper_ha", "threshold_ha"]:
    show[c] = show[c].round(1)
show["prob_melewati_threshold"] = (show["prob_melewati_threshold"] * 100).round(1)
print(show.to_string(index=False))

print("\n=== RINGKASAN RESIDUAL ===")
print(df_res.round(3).to_string(index=False))

# ---------- Plot probabilitas risiko ----------
fig, ax = plt.subplots(figsize=(9, 5))
warna = {"kalbar": "#1f77b4", "kalteng": "#d62728", "kalsel": "#2ca02c",
         "kaltim": "#ff7f0e", "kalut": "#9467bd"}
labels = [LABEL_PROV[k] for k in URUT]
probs = [df_hasil[df_hasil["kode"] == k]["prob_melewati_threshold"].iloc[0] * 100 for k in URUT]
colors = [warna[k] for k in URUT]
bars = ax.bar(labels, probs, color=colors, edgecolor="black")
for b, p in zip(bars, probs):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
            f"{p:.1f}%", ha="center", fontsize=10, fontweight="bold")
ax.set_ylim(0, max(probs) * 1.15)
ax.set_ylabel("Probabilitas (%)")
ax.set_title("Probabilitas Luas Karhutla 2026 Melewati Ambang Risiko\n(threshold = rata-rata training 1997-2020)")
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_plot_risiko.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------- Plot distribusi simulasi per provinsi ----------
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=False)
for i, kode in enumerate(URUT):
    sim = np.load(os.path.join(OUT, f"04_sim_{kode}.npy"))
    ax = axes[i]
    ax.hist(sim, bins=60, color=warna[kode], alpha=0.75, edgecolor="black", linewidth=0.3)
    thr = df_hasil[df_hasil["kode"] == kode]["threshold_ha"].iloc[0]
    ax.axvline(thr, color="black", linestyle="--", linewidth=1.5, label=f"threshold={thr:,.0f}")
    ax.set_title(LABEL_PROV[kode], fontsize=10)
    ax.set_xlabel("Luas (ha)")
    ax.legend(fontsize=7)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Frekuensi simulasi")
plt.suptitle("Distribusi Simulasi Monte Carlo Luas Karhutla 2026", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_plot_distribusi.png"), dpi=300, bbox_inches="tight")
plt.close()

print("\n[SAVED] output/04_hasil_montecarlo.csv")
print("[SAVED] output/04_residual_summary.csv")
print("[SAVED] output/04_plot_risiko.png")
print("[SAVED] output/04_plot_distribusi.png")