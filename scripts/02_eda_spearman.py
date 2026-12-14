"""
02_eda_spearman.py
==================
EDA + korelasi Spearman + cek korelasi antar variabel iklim + plot tren luas karhutla.
Train: 1997-2020 | Test: 2021-2025 | Refit penuh: 1997-2025.

Output:
  output/02_deskriptif.csv
  output/02_korelasi_iklim.csv
  output/02_spearman_full.csv       -> semua kombinasi (var x lag) per provinsi
  output/02_spearman_terpilih.csv   -> lag terbaik per provinsi per variabel (refit penuh)
  output/02_spearman_train.csv
  output/02_spearman_terpilih_train.csv
  output/02_tren_luas_karhutla.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE, "data_processed")
OUT  = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(PROC, "panel.csv"))
df = df.sort_values(["kode", "tahun"]).reset_index(drop=True)

VARIABEL = {
    "rain_total_mm": "Curah Hujan Tahunan (mm)",
    "tmax_mean":     "Suhu Maksimum Tahunan (C)",
}
LAGS = [0, 1]
LABEL_PROV = {
    "kalbar": "Kalimantan Barat",
    "kalteng": "Kalimantan Tengah",
    "kalsel": "Kalimantan Selatan",
    "kaltim": "Kalimantan Timur",
    "kalut": "Kalimantan Utara",
}

# ---------- 1. Deskriptif ----------
desc = (df.groupby("kode")[["luas_karhutla_ha", "rain_total_mm", "tmax_mean", "t2m_mean", "rh_mean"]]
          .agg(["mean", "std", "min", "max"]).round(2))
desc.to_csv(os.path.join(OUT, "02_deskriptif.csv"))
print("=== DESKRIPTIF ===")
print(desc.to_string())

# ---------- 1b. Korelasi antar 4 variabel iklim (cek redundansi) ----------
iklim_cols = ["rain_total_mm", "tmax_mean", "t2m_mean", "rh_mean"]
corr_iklim = df[iklim_cols].corr(method="pearson").round(4)
corr_iklim.to_csv(os.path.join(OUT, "02_korelasi_iklim.csv"))
print("\n=== KORELASI PEARSON ANTAR VARIABEL IKLIM (1997-2025) ===")
print(corr_iklim.to_string())


# ---------- 2. Spearman ----------
def hitung_spearman(data):
    rows = []

    for kode, g in data.groupby("kode"):
        g = g.sort_values("tahun")

        for var, label in VARIABEL.items():
            for lag in LAGS:
                x = g[f"{var}_lag{lag}"]
                y = g["luas_karhutla_ha"]

                mask = x.notna() & y.notna()
                n = int(mask.sum())

                if n >= 3:
                    rho, pval = spearmanr(x[mask], y[mask])
                else:
                    rho, pval = np.nan, np.nan

                rows.append({
                    "kode": kode,
                    "provinsi": LABEL_PROV[kode],
                    "variabel": var,
                    "label": label,
                    "lag": lag,
                    "n": n,
                    "rho_spearman": rho,
                    "p_value": pval,
                })

    sp = pd.DataFrame(rows)
    sp["abs_rho"] = sp["rho_spearman"].abs()

    return sp


# Spearman menggunakan seluruh data (1997–2025)
sp_full = hitung_spearman(df)

# Spearman hanya menggunakan data training (1997–2020)
df_train = df[df["tahun"] <= 2020].copy()
sp_train = hitung_spearman(df_train)

# Simpan seluruh kombinasi variabel dan lag
sp_full.to_csv(
    os.path.join(OUT, "02_spearman_full.csv"),
    index=False
)

sp_train.to_csv(
    os.path.join(OUT, "02_spearman_train.csv"),
    index=False
)


# ---------- 3. Pilih lag terbaik per provinsi per variabel ----------
def pilih_lag(sp):
    # Seluruh provinsi dan variabel memakai lag 0 (tahun berjalan)
    terpilih = sp[sp["lag"] == 0].copy()

    return terpilih[
        ["kode", "provinsi", "variabel", "lag", "n",
         "rho_spearman", "p_value"]
    ]


# Lag terpilih berdasarkan seluruh data
terpilih_full = pilih_lag(sp_full)

# Lag terpilih berdasarkan data training saja
terpilih_train = pilih_lag(sp_train)

terpilih_full.to_csv(
    os.path.join(OUT, "02_spearman_terpilih.csv"),
    index=False
)

terpilih_train.to_csv(
    os.path.join(OUT, "02_spearman_terpilih_train.csv"),
    index=False
)

print("\n=== SPEARMAN (seluruh data) ===")
print(sp_full[
    ["kode", "variabel", "lag", "n", "rho_spearman", "p_value"]
].round(4).to_string(index=False))

print("\n=== LAG TERPILIH (seluruh data) ===")
print(terpilih_full.round(4).to_string(index=False))

print("\n=== LAG TERPILIH (data training 1997–2020) ===")
print(terpilih_train.round(4).to_string(index=False))


# ---------- 4. Plot tren ----------
warna = {
    "kalbar":  "#1f77b4",
    "kalteng": "#d62728",
    "kalsel":  "#2ca02c",
    "kaltim":  "#ff7f0e",
    "kalut":   "#9467bd",
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for kode, g in df.groupby("kode"):
    g = g.sort_values("tahun")
    axes[0].plot(g["tahun"], g["luas_karhutla_ha"], marker="o",
                 label=LABEL_PROV[kode], color=warna[kode], linewidth=1.8)
    axes[1].plot(g["tahun"], g["luas_karhutla_ha"], marker="o",
                 label=LABEL_PROV[kode], color=warna[kode], linewidth=1.8)

axes[0].set_title("Tren Luas Karhutla Tahunan (skala linear)")
axes[0].set_xlabel("Tahun"); axes[0].set_ylabel("Luas Karhutla (ha)")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].set_yscale("log")
axes[1].set_title("Tren Luas Karhutla Tahunan (skala log)")
axes[1].set_xlabel("Tahun"); axes[1].set_ylabel("Luas Karhutla (ha, log)")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend(fontsize=8)

plt.tight_layout()
plot_path = os.path.join(OUT, "02_tren_luas_karhutla.png")
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\n[SAVED] {plot_path}")