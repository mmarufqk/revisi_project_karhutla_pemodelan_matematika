"""
01_preprocess.py
================
Load luas karhutla provinsi dari luas-karhutla-provinsi.xlsx (1997-2025)
+ 5 csv NASA POWER (1997-2025), agregasi ke tahunan, gabung jadi panel
145 baris (5 provinsi x 29 tahun).
Output: data_processed/panel.csv
"""

import os
import calendar
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data_raw")
PROC = os.path.join(BASE, "data_processed")
os.makedirs(PROC, exist_ok=True)

PROVINSI = {
    "kalbar":  {"nama": "Kalimantan Barat",   "csv": "nasa_power_kalbar_9725.csv"},
    "kalteng": {"nama": "Kalimantan Tengah",  "csv": "nasa_power_kalteng_9725.csv"},
    "kalsel":  {"nama": "Kalimantan Selatan", "csv": "nasa_power_kalsel_9725.csv"},
    "kaltim":  {"nama": "Kalimantan Timur",   "csv": "nasa_power_kaltim_9725.csv"},
    "kalut":   {"nama": "Kalimantan Utara",   "csv": "nasa_power_kalut_9725.csv"},
}

TAHUN = list(range(1997, 2026))
FILE_PROVINSI_XLSX = "luas-karhutla-provinsi.xlsx"


def parse_angka(x):
    """Parser angka robust: handle float, '313,00', '1.612,00', NaN, dll."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().replace(" ", "").replace("\u00a0", "")
    if s == "" or s.lower() in {"-", "na", "n/a", "none"}:
        return np.nan
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)


def get_kolom_tahun(df, tahun, path):
    if tahun in df.columns:
        return tahun
    if str(tahun) in df.columns:
        return str(tahun)
    raise KeyError(f"Kolom tahun {tahun} tidak ada di {path}. Kolom ada: {list(df.columns)}")


def baca_sipongi_provinsi(path):
    """Return dict {nama_provinsi: {tahun: luas_ha}} dari luas-karhutla-provinsi.xlsx."""
    df = pd.read_excel(path, sheet_name="data")
    if "Provinsi" not in df.columns:
        raise KeyError(f"Kolom 'Provinsi' tidak ada di {path}. Kolom: {list(df.columns)}")
    out = {}
    for kode, meta in PROVINSI.items():
        nama = meta["nama"]
        mask = df["Provinsi"].astype(str).str.strip().str.lower() == nama.lower()
        if not mask.any():
            raise ValueError(f"Provinsi '{nama}' tidak ditemukan di {path}")
        row = df[mask].iloc[0]
        prov_map = {}
        for th in TAHUN:
            col = get_kolom_tahun(df, th, path)
            prov_map[th] = parse_angka(row[col])
        out[kode] = prov_map
    return out


def baca_nasa_power(path):
    """Baca CSV NASA POWER -> long format: PARAMETER, YEAR, bulan (1-12), nilai."""
    with open(path) as f:
        lines = f.readlines()
    header_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith("PARAMETER,YEAR"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Header 'PARAMETER,YEAR' tidak ditemukan di {path}")
    df = pd.read_csv(path, skiprows=header_idx)
    bulan_map = {"JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,
                 "JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12}
    df_long = df.melt(id_vars=["PARAMETER", "YEAR"],
                      value_vars=list(bulan_map.keys()),
                      var_name="bulan_str", value_name="nilai")
    df_long["bulan"] = df_long["bulan_str"].map(bulan_map)
    df_long["nilai"] = pd.to_numeric(df_long["nilai"], errors="coerce")
    df_long.loc[df_long["nilai"] == -999, "nilai"] = np.nan
    return df_long[["PARAMETER", "YEAR", "bulan", "nilai"]]


def agregasi_tahunan(df_long, tahun):
    """Hitung agregat tahunan dari data bulanan."""
    out = {}
    for param in ["PRECTOTCORR", "T2M_MAX", "T2M", "RH2M"]:
        sub = df_long[(df_long["PARAMETER"] == param) & (df_long["YEAR"] == tahun)]
        sub = sub.set_index("bulan")["nilai"].sort_index()
        if sub.empty or sub.isna().all():
            out[param] = np.nan
            continue
        if param == "PRECTOTCORR":
            total_mm = 0.0
            daily_vals = []
            for m in range(1, 13):
                v = sub.get(m, np.nan)
                days = calendar.monthrange(tahun, m)[1]
                if pd.notna(v):
                    total_mm += v * days
                    daily_vals.extend([v] * days)
            out["rain_total_mm"] = total_mm
            out["rain_daily_mean"] = float(np.mean(daily_vals)) if daily_vals else np.nan
        elif param == "T2M_MAX":
            out["tmax_mean"] = float(sub.mean())
        elif param == "T2M":
            out["t2m_mean"] = float(sub.mean())
        elif param == "RH2M":
            out["rh_mean"] = float(sub.mean())
    return {
        "rain_total_mm": out.get("rain_total_mm", np.nan),
        "rain_daily_mean": out.get("rain_daily_mean", np.nan),
        "tmax_mean": out.get("tmax_mean", np.nan),
        "t2m_mean": out.get("t2m_mean", np.nan),
        "rh_mean": out.get("rh_mean", np.nan),
    }


def main():
    xlsx_path = os.path.join(RAW, FILE_PROVINSI_XLSX)
    y_semua = baca_sipongi_provinsi(xlsx_path)

    rows = []
    for kode, meta in PROVINSI.items():
        print(f"[LOAD] {meta['nama']}")
        y = y_semua[kode]
        xlong = baca_nasa_power(os.path.join(RAW, meta["csv"]))
        for th in TAHUN:
            cl = agregasi_tahunan(xlong, th)
            rows.append({
                "provinsi": meta["nama"],
                "kode": kode,
                "tahun": th,
                "luas_karhutla_ha": y.get(th, np.nan),
                **cl,
            })
        print(f"       Y = {[round(y.get(t, np.nan), 2) for t in TAHUN]}")
    df = pd.DataFrame(rows).sort_values(["kode", "tahun"]).reset_index(drop=True)

    # Buat kolom lag0 dan lag1 untuk prediktor utama
    for var in ["rain_total_mm", "rain_daily_mean", "tmax_mean"]:
        for lag in [0, 1]:
            df[f"{var}_lag{lag}"] = df.groupby("kode")[var].shift(lag)

    out_path = os.path.join(PROC, "panel.csv")
    df.to_csv(out_path, index=False)
    print(f"\n[SAVED] {out_path}")
    print(f"[SHAPE] {df.shape}")
    print("\n[JUMLAH NaN PER KOLOM]")
    print(df.isna().sum().to_string())
    print("\n[DESKRIPTIF PER PROVINSI]")
    desc = df.groupby("kode")[["luas_karhutla_ha", "rain_total_mm", "tmax_mean"]].agg(["mean", "std", "min", "max"]).round(2)
    print(desc.to_string())


if __name__ == "__main__":
    main()