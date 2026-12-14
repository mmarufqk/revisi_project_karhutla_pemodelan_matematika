"""
03_regresi.py
=============
Regresi Linear Berganda dengan transformasi logaritmik pada Y.
Train: 1997-2020. Test: 2021-2025.
Prediktor: curah hujan & suhu maksimum, lag dipilih dari 02_spearman_terpilih_train.csv.

Output:
  output/03_koefisien_regresi.csv
  output/03_evaluasi_model.csv
  output/03_prediksi_testing.csv
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE, "data_processed")
OUT  = os.path.join(BASE, "output")

df = pd.read_csv(os.path.join(PROC, "panel.csv"))
terpilih = pd.read_csv(os.path.join(OUT, "02_spearman_terpilih_train.csv"))

LABEL_PROV = {
    "kalbar": "Kalimantan Barat", "kalteng": "Kalimantan Tengah",
    "kalsel": "Kalimantan Selatan", "kaltim": "Kalimantan Timur",
    "kalut": "Kalimantan Utara",
}

# Metrik evaluasi (skala asli, hektare)
def mae(y, yhat):   return float(np.mean(np.abs(y - yhat)))
def rmse(y, yhat):  return float(np.sqrt(np.mean((y - yhat) ** 2)))
def smape(y, yhat):
    # rumus di laporan: 100% * mean( |Y - Yhat| / (|Y| + |Yhat|) )
    denom = np.abs(y) + np.abs(yhat)
    denom = np.where(denom == 0, np.nan, denom)
    return float(np.nanmean(np.abs(y - yhat) / (denom / 2)) * 100)

rows_koef = []
rows_eval = []
rows_pred = []

for kode, g in df.groupby("kode"):
    g = g.sort_values("tahun").reset_index(drop=True)
    prov = LABEL_PROV[kode]

    # Ambil lag terpilih
    t_p = terpilih[(terpilih["kode"] == kode) & (terpilih["variabel"] == "rain_total_mm")].iloc[0]
    t_t = terpilih[(terpilih["kode"] == kode) & (terpilih["variabel"] == "tmax_mean")].iloc[0]
    lag_p, lag_t = int(t_p["lag"]), int(t_t["lag"])

    col_p = f"rain_total_mm_lag{lag_p}"
    col_t = f"tmax_mean_lag{lag_t}"

    # Siapkan data: drop NaN (kalau ada lag1 di 2015)
    cols = ["tahun", "luas_karhutla_ha", col_p, col_t]
    d = g[cols].dropna().copy()

    train = d[d["tahun"] <= 2020].copy()
    test  = d[d["tahun"] >= 2021].copy()

    # Log-transform Y
    train["Y_log"] = np.log(train["luas_karhutla_ha"] + 1.0)
    test["Y_log"]  = np.log(test["luas_karhutla_ha"] + 1.0)

    X_train = sm.add_constant(train[[col_p, col_t]].astype(float))
    X_test  = sm.add_constant(test[[col_p, col_t]].astype(float), has_constant="add")

    model = sm.OLS(train["Y_log"], X_train).fit()

    # Prediksi di skala log, balik ke skala asli
    pred_log = model.predict(X_test)
    pred_ha  = np.maximum(0.0, np.exp(pred_log.values) - 1.0)
    y_true   = test["luas_karhutla_ha"].values

    # Baseline: rata-rata training (skala asli)
    baseline_ha = float(train["luas_karhutla_ha"].mean())
    pred_base   = np.full_like(y_true, baseline_ha, dtype=float)

    # Simpan koefisien
    conf = model.conf_int()
    for i, name in enumerate(model.params.index):
        rows_koef.append({
            "kode": kode, "provinsi": prov,
            "lag_hujan": lag_p, "lag_suhu": lag_t,
            "prediktor": name,
            "koefisien": float(model.params[name]),
            "std_err": float(model.bse[name]),
            "t_value": float(model.tvalues[name]),
            "p_value": float(model.pvalues[name]),
            "ci_lower": float(conf.loc[name, 0]),
            "ci_upper": float(conf.loc[name, 1]),
            "r_squared": float(model.rsquared),
            "adj_r_squared": float(model.rsquared_adj),
            "n_train": int(len(train)),
        })

    # Simpan evaluasi (model vs baseline)
    rows_eval.append({
        "kode": kode, "provinsi": prov,
        "lag_hujan": lag_p, "lag_suhu": lag_t,
        "n_train": int(len(train)), "n_test": int(len(test)),
        "MAE_model": mae(y_true, pred_ha), "MAE_baseline": mae(y_true, pred_base),
        "RMSE_model": rmse(y_true, pred_ha), "RMSE_baseline": rmse(y_true, pred_base),
        "sMAPE_model": smape(y_true, pred_ha), "sMAPE_baseline": smape(y_true, pred_base),
        "baseline_ha": baseline_ha,
    })

    # Simpan prediksi titik per tahun test
    for i, th in enumerate(test["tahun"].values):
        rows_pred.append({
            "kode": kode, "provinsi": prov, "tahun": int(th),
            "aktual_ha": float(y_true[i]),
            "prediksi_model_ha": float(pred_ha[i]),
            "prediksi_baseline_ha": float(pred_base[i]),
        })

df_koef = pd.DataFrame(rows_koef)
df_eval = pd.DataFrame(rows_eval)
df_pred = pd.DataFrame(rows_pred)

df_koef.to_csv(os.path.join(OUT, "03_koefisien_regresi.csv"), index=False)
df_eval.to_csv(os.path.join(OUT, "03_evaluasi_model.csv"), index=False)
df_pred.to_csv(os.path.join(OUT, "03_prediksi_testing.csv"), index=False)

print("=== KOEFISIEN REGRESI (per provinsi) ===")
show = df_koef.pivot(index=["kode", "lag_hujan", "lag_suhu", "r_squared", "adj_r_squared"],
                     columns="prediktor", values="koefisien")
print(show.round(4).to_string())

print("\n=== P-VALUE KOEFISIEN ===")
show_p = df_koef.pivot(index=["kode", "lag_hujan", "lag_suhu"],
                       columns="prediktor", values="p_value")
print(show_p.round(4).to_string())

print("\n=== EVALUASI MODEL vs BASELINE (test 2021-2025) ===")
print(df_eval.round(2).to_string(index=False))

print("\n=== PREDIKSI TITIK DI DATA TEST ===")
print(df_pred.round(2).to_string(index=False))